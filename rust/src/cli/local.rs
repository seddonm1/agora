//! Private bounded worker protocol and all-child supervisor.
use super::{LocalRoleSpec, catalog::ModelId, output};
use agora_server::core::server::custody::TrainerStart;
use agora_server::{
    core::{
        ObserverConfig, Participation, PipelineOptions, PipelineRole, Progress, RunPlan,
        TrainOptions, TrainingConfig, TrainingSafetyOptions,
        server::runtime::{Gate, LocalWorker, Startup, compute_local_cohort_digest},
    },
    models::spec::Digest,
    net::{
        Invite,
        protocol::{AveragingMode, GroupId, PeerId, RunId},
    },
};
use anyhow::{Context, Result, bail, ensure};
use iroh::EndpointAddr;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    env,
    io::{self, Write},
    process::Stdio,
};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWriteExt},
    process::{Child, ChildStdin, Command},
    sync::{mpsc, oneshot},
    task::JoinSet,
    time::{Instant, timeout_at},
};
use tokio_util::sync::CancellationToken;

const LIMIT: usize = 1 << 20;

#[derive(Serialize, Deserialize)]
enum ParentMsg {
    Init {
        model: ModelId,
        cfg: Box<TrainingConfig>,
        custody: Option<TrainerStart>,
        safety: Box<TrainingSafetyOptions>,
        index: usize,
        count: usize,
    },
    InitMixed {
        model: ModelId,
        role: LocalRoleSpec,
        cfg: Box<TrainingConfig>,
        custody: Option<TrainerStart>,
        safety: Box<TrainingSafetyOptions>,
        plan: Box<RunPlan>,
        microbatches: u16,
        max_inflight: u16,
        max_leases: u16,
        max_activation_bytes: u64,
        timeout_ms: u64,
        lease_ttl_ms: u64,
        fallback_replica_bytes: u64,
        /// `None` means this worker creates the local group and returns its private invite.
        join_ticket: Option<String>,
        min_stage_peers: usize,
        index: usize,
    },
    Bootstrap(Vec<EndpointAddr>),
    Gate(Gate),
    StartMixed,
    AckAttempt,
    StopMixed,
}

#[derive(Serialize, Deserialize)]
enum WorkerMsg {
    Bound(EndpointAddr, u64),
    MixedInvite(String),
    Ready {
        ids: Vec<PeerId>,
        stage_count: u16,
        cohort_digest: Digest,
    },
    Primed {
        tokens: u64,
        by_stage: Vec<u64>,
    },
    Progress(Box<Progress>),
    Failed(String),
    Done,
}

fn frame<T: Serialize>(message: &T) -> Result<Vec<u8>> {
    let body = postcard::to_allocvec(message)?;
    ensure!(body.len() <= LIMIT, "private frame too large");
    let mut buf = (body.len() as u32).to_le_bytes().to_vec();
    buf.extend(body);
    Ok(buf)
}

async fn read<T: DeserializeOwned>(input: &mut (impl AsyncRead + Unpin)) -> Result<T> {
    let n = input.read_u32_le().await? as usize;
    ensure!((1..=LIMIT).contains(&n), "invalid private frame length");
    let mut body = vec![0; n];
    input.read_exact(&mut body).await?;
    let (value, trailing) = postcard::take_from_bytes(&body)?;
    ensure!(trailing.is_empty(), "trailing private frame");
    Ok(value)
}

fn send(msg: WorkerMsg) -> Result<()> {
    let data = frame(&msg)?;
    let mut out = io::stdout().lock();
    out.write_all(&data)?;
    out.flush()?;
    Ok(())
}

pub(super) async fn worker() -> Result<()> {
    let mut input = tokio::io::stdin();
    let first_msg: ParentMsg = read(&mut input).await?;
    let (model, cfg, custody, safety, index, count) = match first_msg {
        ParentMsg::Init {
            model,
            cfg,
            custody,
            safety,
            index,
            count,
        } => (model, cfg, custody, *safety, index, count),
        ParentMsg::InitMixed {
            model,
            role,
            cfg,
            custody,
            safety,
            plan,
            microbatches,
            max_inflight,
            max_leases,
            max_activation_bytes,
            timeout_ms,
            lease_ttl_ms,
            fallback_replica_bytes,
            join_ticket,
            min_stage_peers,
            index,
        } => {
            return run_mixed_worker(
                input,
                model,
                role,
                *cfg,
                custody,
                *safety,
                *plan,
                microbatches,
                max_inflight,
                max_leases,
                max_activation_bytes,
                timeout_ms,
                lease_ttl_ms,
                fallback_replica_bytes,
                join_ticket,
                min_stage_peers,
                index,
            )
            .await;
        }
        _ => bail!("missing private Init"),
    };
    ensure!(
        (2..=256).contains(&count)
            && index < count
            && !cfg.internet
            && cfg.relay.is_none()
            && cfg.serve_relay.is_none()
            && matches!(cfg.participation, Participation::Create(n,_) if n == count),
        "invalid worker initialization"
    );
    model.validate(&cfg)?;
    #[cfg(feature = "test-hooks")]
    if index == 0 {
        match env::var("AGORA_LOCAL_FAULT").as_deref() {
            Ok("exit") => bail!("injected worker exit"),
            Ok("stall") => std::future::pending::<()>().await,
            Ok("bad-frame") => {
                io::stdout().write_all(&u32::MAX.to_le_bytes())?;
                io::stdout().flush()?;
                std::future::pending::<()>().await;
            }
            _ => {}
        }
    }
    let start = Instant::now();
    let plan = model.build_plan(&cfg)?;
    let transport = cfg.bind_local_trainer(&plan, index, custody).await?;
    send(WorkerMsg::Bound(
        transport.address(),
        start.elapsed().as_millis() as u64,
    ))?;
    let (roster_tx, roster) = oneshot::channel();
    let (gate_tx, gate) = mpsc::channel(2);
    let (ready, mut events) = mpsc::channel(2);
    let worker = LocalWorker {
        transport,
        index,
        roster,
        gate,
        ready,
    };
    let commands = async {
        let ParentMsg::Bootstrap(addrs) = read(&mut input).await? else {
            bail!("missing Bootstrap")
        };
        ensure!(
            addrs.len() == count && roster_tx.send(addrs).is_ok(),
            "invalid roster"
        );
        loop {
            match read(&mut input).await? {
                ParentMsg::Gate(value) => gate_tx.send(value).await?,
                _ => bail!("unexpected parent message"),
            }
        }
    };
    let responses = async {
        while let Some(msg) = events.recv().await {
            send(match msg {
                Startup::Ready {
                    ids,
                    stage_count,
                    cohort_digest,
                } => WorkerMsg::Ready {
                    ids,
                    stage_count,
                    cohort_digest,
                },
                Startup::Primed { tokens, by_stage } => WorkerMsg::Primed { tokens, by_stage },
            })?;
        }
        std::future::pending::<Result<()>>().await
    };
    #[cfg(feature = "test-hooks")]
    if index == 0 && env::var("AGORA_LOCAL_FAULT").as_deref() == Ok("skew") {
        tokio::time::sleep(std::time::Duration::from_secs(31)).await;
    }
    let training = model.run_local_with_safety(*cfg, worker, safety, |event| {
        #[cfg(feature = "test-hooks")]
        let event = if env::var("AGORA_LOCAL_FAULT").as_deref() == Ok("no-evidence") {
            match event {
                Progress::RoundCompleted { .. } => return,
                Progress::Report {
                    peer,
                    step,
                    version,
                    train_loss,
                    validation_loss,
                    tokens_per_second,
                    attempts,
                    applied,
                    final_report,
                    ..
                } => Progress::Report {
                    peer,
                    step,
                    version,
                    train_loss,
                    validation_loss,
                    tokens_per_second,
                    attempts,
                    applied,
                    final_report,
                    exchanges: 0,
                    sent: 0,
                    raw: 0,
                },
                other => other,
            }
        } else {
            event
        };
        if !matches!(event, Progress::Invite { .. })
            && send(WorkerMsg::Progress(Box::new(event))).is_err()
        {
            panic!("worker output closed");
        }
    });
    tokio::select! {
        result = training => {
            if let Err(err) = result {
                send(WorkerMsg::Failed(format!("{err:#}")))?;
                return Err(err);
            }
            send(WorkerMsg::Done)
        }
        result = commands => result,
        result = responses => result,
    }
}

type WorkerIdentity = (RunId, Digest, Vec<[u8; 32]>);
type ExchangeKey = (RunId, u16, u64, GroupId);

struct CanonicalAgreement {
    roster: Vec<PeerId>,
    modes: Vec<AveragingMode>,
    participants: HashSet<PeerId>,
}

struct Worker {
    child: Child,
    input: ChildStdin,
    addr: Option<EndpointAddr>,
    identity: Option<WorkerIdentity>,
    ready: bool,
    primed: bool,
    verified_exchanges: HashSet<ExchangeKey>,
    reported_exchanges: usize,
    reported: bool,
    saved: bool,
    done: bool,
}

impl Worker {
    async fn write(&mut self, msg: &ParentMsg) -> Result<()> {
        self.input.write_all(&frame(msg)?).await?;
        Ok(())
    }
}

pub(super) async fn launch(
    model: ModelId,
    count: usize,
    cfg: TrainingConfig,
    safety: TrainingSafetyOptions,
    stop: CancellationToken,
) -> Result<()> {
    ensure!(
        !cfg.internet && cfg.relay.is_none() && cfg.serve_relay.is_none(),
        "local supervisor cannot enable internet or relay settings"
    );
    let deadline = Instant::now() + cfg.startup_timeout;
    let mut workers = Vec::with_capacity(count);
    let mut readers = JoinSet::new();
    let (tx, mut rx) = mpsc::channel(2 * count);
    let mut phase = "bind";
    // Keep a parent-side identity for checking each worker's independently compiled layouts.
    let mut expected_identity: Option<WorkerIdentity> = None;

    let result = async {
        let plan = model.build_plan(&cfg)?;
        let starts = cfg.run_setup(None)?.provision(&plan, &cfg.out)?;
        for i in 0..count {
            let mut child = Command::new(env::current_exe()?)
                .args(["train", "--worker"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true)
                .spawn()?;
            let input = child.stdin.take().unwrap();
            let mut out = child.stdout.take().unwrap();
            let mut err = child.stderr.take().unwrap();
            workers.push(Worker {
                child,
                input,
                addr: None,
                identity: None,
                ready: false,
                primed: false,
                verified_exchanges: HashSet::new(),
                reported_exchanges: 0,
                reported: false,
                saved: false,
                done: false,
            });
            let tx = tx.clone();
            readers.spawn(async move {
                loop {
                    let msg = read::<WorkerMsg>(&mut out).await;
                    let done = matches!(msg, Ok(WorkerMsg::Done) | Err(_));
                    if tx.send((i, msg)).await.is_err() || done {
                        break;
                    }
                }
            });
            readers.spawn(async move {
                let _ = tokio::io::copy(&mut err, &mut tokio::io::stderr()).await;
            });
            timeout_at(
                deadline,
                workers[i].write(&ParentMsg::Init {
                    model,
                    cfg: Box::new(cfg.clone()),
                    custody:starts.get(i).cloned(),
                    safety: Box::new(safety.clone()),
                    index: i,
                    count,
                }),
            )
            .await??;
        }
        drop(tx);
        let mut ids = BTreeSet::new();
        let mut agreements: HashMap<ExchangeKey, CanonicalAgreement> = HashMap::new();
        while !workers.iter().all(|w| w.done) {
            let next = tokio::select! {
                biased;
                _ = stop.cancelled() => bail!("local supervisor interrupted by signal"),
                msg = async {
                    if phase == "training" {
                        Ok(rx.recv().await)
                    } else {
                        timeout_at(deadline, rx.recv())
                            .await
                            .context("absolute startup deadline expired")
                    }
                } => msg?,
            };
            let (i, event) = next.context("all worker pipes closed")?;
            let w = &mut workers[i];
            match event.with_context(|| format!("worker {i} failed during {phase}"))? {
                WorkerMsg::Bound(addr, ms) => {
                    ensure!(
                        phase == "bind" && w.addr.is_none() && ids.insert(*addr.id.as_bytes()),
                        "worker {i} duplicate binding"
                    );
                    println!("worker={i} bind_ms={ms}");
                    w.addr = Some(addr);
                }
                WorkerMsg::Ready {
                    ids: live,
                    stage_count,
                    cohort_digest,
                } => {
                    let (run, pipeline_digest, layouts) = w
                        .identity
                        .as_ref()
                        .context("worker Ready before Started")?;
                    let expected_digest =
                        compute_local_cohort_digest(*run, *pipeline_digest, layouts, &ids)?;
                    ensure!(
                        phase == "discovery"
                            && !w.ready
                            && usize::from(stage_count) == layouts.len()
                            && live == ids.iter().copied().collect::<Vec<_>>()
                            && cohort_digest == expected_digest,
                        "worker {i} cohort mismatch"
                    );
                    w.ready = true;
                }
                WorkerMsg::Primed { tokens, by_stage } => {
                    let expected_tokens = (cfg.batch * cfg.context) as u64;
                    let stage_count = w.identity.as_ref().map(|(_, _, l)| l.len()).unwrap_or(0);
                    ensure!(
                        phase == "prime"
                            && !w.primed
                            && tokens == expected_tokens
                            && by_stage.len() == stage_count
                            && by_stage.iter().all(|&t| t == expected_tokens),
                        "worker {i} invalid first step"
                    );
                    w.primed = true;
                }
                WorkerMsg::Progress(event) => {
                    let event = *event;
                    let id = *w
                        .addr
                        .as_ref()
                        .context("missing worker binding")?
                        .id
                        .as_bytes();
                    match &event {
                        Progress::Invite { .. } => {
                            bail!("worker attempted to emit a private invite")
                        }
                        Progress::Started {
                            run,
                            pipeline_digest,
                            layout,
                            layouts,
                            stages,
                            name,
                            peers,
                            trainers_by_stage,
                            ..
                        } => {
                            let expected = expected_identity
                                .as_ref()
                                .context("missing parent expected identity")?;
                            ensure!(
                                phase == "discovery"
                                    && w.identity.is_none()
                                    && *peers == count
                                    && usize::from(*stages) == layouts.len()
                                    && !layouts.is_empty()
                                    && layouts[0] == *layout
                                    && trainers_by_stage.len() == layouts.len()
                                    && trainers_by_stage.iter().all(|&n| n == count)
                                    && *name == blake3::Hash::from_bytes(id).to_string(),
                                "worker {i} startup mismatch"
                            );
                            let tuple = (*run, *pipeline_digest, layouts.clone());
                            ensure!(
                                tuple == *expected,
                                "worker {i} reported identity disagrees with parent plan"
                            );
                            w.identity = Some(tuple);
                        }
                        Progress::RoundCompleted {
                            peer,
                            stage,
                            mode,
                            round,
                            group: Some(g),
                            roster,
                            roster_modes,
                            updated_elems,
                            remote_elems,
                            stats,
                            ..
                        } if *remote_elems > 0 => {
                            let (run, _, layouts) = w
                                .identity
                                .as_ref()
                                .context("round completed before Started")?;
                            // Strict canonical roster, mode, phase, and coverage verification (P0.14).
                            let sorted_unique =
                                roster.windows(2).all(|pair| pair[0] < pair[1]);
                            ensure!(
                                phase == "training"
                                    && *peer == id
                                    && *mode == AveragingMode::Normal
                                    && usize::from(*stage) < layouts.len()
                                    && *updated_elems > 0
                                    && stats.payload_bytes > 0
                                    && sorted_unique
                                    && roster.len() >= 2
                                    && roster.len() == roster_modes.len()
                                    && roster.contains(&id)
                                    && roster.iter().all(|p| ids.contains(p))
                                    && roster_modes.iter().all(|m| *m == AveragingMode::Normal),
                                "invalid local exchange on stage {stage}"
                            );
                            let key = (*run, *stage, *round, *g);
                            let entry = agreements.entry(key).or_insert_with(|| CanonicalAgreement {
                                roster: roster.clone(),
                                modes: roster_modes.clone(),
                                participants: HashSet::new(),
                            });
                            ensure!(
                                entry.roster == *roster && entry.modes == *roster_modes,
                                "conflicting local agreement roster on stage {stage} round {round}"
                            );
                            entry.participants.insert(id);
                            w.verified_exchanges.insert(key);
                        }
                        Progress::Report {
                            exchanges,
                            final_report: true,
                            ..
                        } => {
                            ensure!(
                                phase == "training" && !w.reported,
                                "duplicate or early final report"
                            );
                            w.reported = true;
                            w.reported_exchanges = *exchanges;
                        }
                        Progress::Saved(path, _) => {
                            ensure!(
                                phase == "training" && w.reported && !w.saved && path.is_file(),
                                "worker {i} invalid saved report"
                            );
                            w.saved = true;
                        }
                        _ => {}
                    }
                    output::report(event);
                }
                WorkerMsg::Failed(err) => bail!("worker {i} failed during {phase}: {err}"),
                WorkerMsg::MixedInvite(_) => bail!("unexpected MixedInvite in all-Full local run"),
                WorkerMsg::Done => {
                    ensure!(phase == "training" && w.saved, "worker {i} incomplete");
                    w.done = true;
                    w.input.shutdown().await?;
                }
            }
            let msg = match phase {
                "bind" if ids.len() == count => {
                    // Independently compile expected identity once all workers have bound (P0.14).
                    expected_identity = Some(model.expected_identity(&cfg)?);
                    phase = "discovery";
                    Some(ParentMsg::Bootstrap(
                        workers.iter().map(|w| w.addr.clone().unwrap()).collect(),
                    ))
                }
                "discovery" if workers.iter().all(|w| w.ready) => {
                    phase = "prime";
                    Some(ParentMsg::Gate(Gate::Prime))
                }
                "prime" if workers.iter().all(|w| w.primed) => {
                    phase = "training";
                    Some(ParentMsg::Gate(Gate::Go))
                }
                _ => None,
            };
            if let Some(msg) = msg {
                for w in &mut workers {
                    timeout_at(deadline, w.write(&msg)).await??;
                }
            }
        }
        let (run_id, _, layouts) = expected_identity.context("missing parent identity")?;
        let stage_count = layouts.len() as u16;
        for (i, w) in workers.iter_mut().enumerate() {
            let status = w.child.wait().await?;
            ensure!(status.success(), "worker {i} exited with {status}");
            let id = w.addr.as_ref().unwrap().id;
            ensure!(
                w.reported_exchanges > 0 && w.reported_exchanges == w.verified_exchanges.len(),
                "degraded local run: worker {i} exchange count mismatch (reported={}, verified={})",
                w.reported_exchanges,
                w.verified_exchanges.len()
            );
            for stage in 0..stage_count {
                let stage_ok = agreements.iter().any(|((r, s, _, _), ag)| {
                    *r == run_id
                        && *s == stage
                        && ag.participants.len() >= 2
                        && ag.participants.contains(id.as_bytes())
                });
                ensure!(
                    stage_ok,
                    "degraded local run: worker {i} has no verified shared exchange on stage {stage}"
                );
            }
        }
        Ok::<_, anyhow::Error>(())
    }
    .await;
    if result.is_err() {
        for w in &mut workers {
            let _ = w.child.start_kill();
        }
        for w in &mut workers {
            let _ = w.child.wait().await;
        }
        rx.close();
    }
    while let Some(r) = readers.join_next().await {
        r?;
    }
    result.with_context(|| format!("local {phase}"))
}

#[allow(clippy::too_many_arguments)]
async fn run_mixed_worker(
    mut input: tokio::io::Stdin,
    model: ModelId,
    role: LocalRoleSpec,
    mut cfg: TrainingConfig,
    custody: Option<TrainerStart>,
    safety: TrainingSafetyOptions,
    plan: RunPlan,
    microbatches: u16,
    max_inflight: u16,
    max_leases: u16,
    max_activation_bytes: u64,
    timeout_ms: u64,
    lease_ttl_ms: u64,
    fallback_replica_bytes: u64,
    join_ticket: Option<String>,
    min_stage_peers: usize,
    _index: usize,
) -> Result<()> {
    ensure!(
        !cfg.internet && cfg.relay.is_none() && cfg.serve_relay.is_none(),
        "mixed local worker cannot use internet/relay settings"
    );
    let is_seed = join_ticket.is_none();
    let participation = match join_ticket {
        Some(t) => Participation::Join(Invite::parse(&t)?),
        None => Participation::Create(1, Box::new(cfg.run_setup(None)?)),
    };
    cfg.participation = participation.clone();
    // Full workers use index zero inside the owner. Give each process its own private path.
    let parent = std::path::absolute(&cfg.out)?;
    let root = parent.parent().context("missing local output parent")?;
    std::fs::create_dir_all(root)?;
    let dir = root
        .canonicalize()?
        .join(parent.file_name().context("missing output name")?)
        .with_added_extension(format!("trainer-{_index}"));
    let custody = custody.or(Some(TrainerStart::Init(dir)));
    let stop = CancellationToken::new();
    let attempt_gate = matches!(role, LocalRoleSpec::Stage(0))
        .then(|| std::sync::Arc::new(tokio::sync::Semaphore::new(2)));
    let start_gate = matches!(
        role,
        LocalRoleSpec::Full | LocalRoleSpec::Fallback | LocalRoleSpec::Stage(0)
    )
    .then(|| std::sync::Arc::new(tokio::sync::Notify::new()));
    let stop_reader = stop.clone();
    let gate_reader = attempt_gate.clone();
    let start_reader = start_gate.clone();
    let reader = tokio::spawn(async move {
        loop {
            match read::<ParentMsg>(&mut input).await {
                Ok(ParentMsg::StartMixed) => {
                    if let Some(g) = start_reader.as_ref() {
                        g.notify_one();
                    }
                }
                Ok(ParentMsg::AckAttempt) => {
                    if let Some(g) = gate_reader.as_ref() {
                        g.add_permits(1);
                    }
                }
                Ok(ParentMsg::StopMixed) | Err(_) => {
                    stop_reader.cancel();
                    break;
                }
                Ok(_) => {}
            }
        }
    });

    let report = |event: Progress| match event {
        Progress::Invite { ticket, .. } => {
            // Only the seed worker returns a private local invite to the supervisor; joining
            // workers never emit MixedInvite.
            if is_seed {
                let _ = send(WorkerMsg::MixedInvite(ticket));
            }
        }
        other => {
            let _ = send(WorkerMsg::Progress(Box::new(other)));
        }
    };

    let run_res = match role {
        LocalRoleSpec::Observer => {
            let obs_cfg = ObserverConfig {
                plan,
                model_dir: cfg.model_dir,
                weights: cfg.weights,
                out: cfg.out,
                participation,
                internet: false,
                relay: None,
                serve_relay: None,
                sentinel: cfg.sentinel,
                threads: cfg.threads,
                bandwidth_mbps: cfg.bandwidth_mbps,
                startup_timeout: cfg.startup_timeout,
                bootstrap_from_observer: None,
                snapshot_interval: std::time::Duration::from_secs(2),
                save_interval: None,
                serve_checkpoints: true,
            };
            model.observe(obs_cfg, stop.clone(), report).await
        }
        LocalRoleSpec::Full => {
            model
                .run_mixed_full_with_safety(
                    cfg,
                    TrainOptions {
                        custody,
                        plan: Some(plan),
                        ..Default::default()
                    },
                    safety,
                    stop.clone(),
                    start_gate.expect("Full role always has start_gate"),
                    report,
                )
                .await
        }
        LocalRoleSpec::Fallback => {
            let opts = PipelineOptions {
                role: PipelineRole::FullFallback,
                plan: Some(plan),
                microbatches,
                max_inflight_microbatches: max_inflight,
                max_active_leases: max_leases,
                max_activation_bytes,
                timeout: std::time::Duration::from_millis(timeout_ms),
                lease_ttl: std::time::Duration::from_millis(lease_ttl_ms),
                fallback_replica_bytes,
                idle_drain_until_stop: true,
                worker_index: _index,
                attempt_gate: None,
                start_gate,
                min_stage_peers,
            };
            model
                .run_pipeline_with_safety(
                    cfg,
                    TrainOptions {
                        custody,
                        ..Default::default()
                    },
                    opts,
                    safety,
                    stop.clone(),
                    report,
                )
                .await
        }
        LocalRoleSpec::Stage(k) => {
            // Downstream workers receive their exact checked aggregate credit ceiling from parent (P2-7).
            let opts = PipelineOptions {
                role: PipelineRole::Partial(k),
                plan: Some(plan),
                microbatches,
                max_inflight_microbatches: max_inflight,
                max_active_leases: max_leases,
                max_activation_bytes,
                timeout: std::time::Duration::from_millis(timeout_ms),
                lease_ttl: std::time::Duration::from_millis(lease_ttl_ms),
                fallback_replica_bytes,
                idle_drain_until_stop: false,
                worker_index: _index,
                attempt_gate,
                start_gate,
                min_stage_peers,
            };
            model
                .run_pipeline_with_safety(
                    cfg,
                    TrainOptions {
                        custody,
                        ..Default::default()
                    },
                    opts,
                    safety,
                    stop.clone(),
                    report,
                )
                .await
        }
    };
    reader.abort();
    match run_res {
        Ok(()) => send(WorkerMsg::Done),
        Err(err) => {
            let _ = send(WorkerMsg::Failed(format!("{err:#}")));
            Err(err)
        }
    }
}

/// Supervises a mixed local topology specified by `--local N --local-roles ...` (ADR 008 §11).
pub(super) async fn launch_mixed(
    model: ModelId,
    count: usize,
    roles: Vec<LocalRoleSpec>,
    cfg: TrainingConfig,
    pipeline: PipelineOptions,
    safety: TrainingSafetyOptions,
    stop: CancellationToken,
) -> Result<()> {
    ensure!((2..=256).contains(&count), "local requires 2..=256 peers");
    ensure!(
        roles.len() == count,
        "--local-roles count {} != --local {count}",
        roles.len()
    );
    ensure!(
        cfg.leave_at.is_none(),
        "--local-roles does not support leave_at"
    );
    let stage_count = model.stage_count(&cfg)?;
    ensure!(
        stage_count >= 2,
        "--local-roles requires at least 2 pipeline stages"
    );
    let has_driver = roles.contains(&LocalRoleSpec::Stage(0));
    ensure!(
        has_driver,
        "--local-roles requires at least one stage=0 driver"
    );
    let has_fallback = roles.contains(&LocalRoleSpec::Fallback);
    for &r in &roles {
        if let LocalRoleSpec::Stage(k) = r {
            ensure!(
                k < stage_count,
                "local role stage={k} out of range for S={stage_count}"
            );
        }
    }
    for k in 1..stage_count {
        let covered = roles.contains(&LocalRoleSpec::Stage(k)) || has_fallback;
        ensure!(
            covered,
            "--local-roles leaves stage {k} uncovered (add stage={k} or fallback)"
        );
    }
    // P1-5/9: Validate EVERY required contiguous missing-stage fallback interval `[start, end)`
    // against `fallback_replica_bytes` and `max_activation_bytes` before launching!
    if has_fallback {
        let mut k = 1u16;
        while k < stage_count {
            if !roles.contains(&LocalRoleSpec::Stage(k)) {
                let start = k;
                while k < stage_count && !roles.contains(&LocalRoleSpec::Stage(k)) {
                    k += 1;
                }
                model.validate_fallback_interval(&cfg, &pipeline, start, k)?;
            } else {
                k += 1;
            }
        }
    }
    let plan = model.build_plan(&cfg)?;
    let (expected_run, expected_pipeline, layouts) = model.expected_identity(&cfg)?;
    ensure!(
        layouts.len() as u16 == stage_count,
        "compiled layout count {} != stage count {stage_count}",
        layouts.len()
    );
    let starts = cfg.run_setup(None)?.provision(&plan, &cfg.out)?;

    // Order startup: prefer all-stage roles (Observer -> Full -> Fallback) as seed so every
    // stage 0..S gossip topic is immediately hosted by the seed, followed by Stage(k>0) workers
    // and Stage(0) drivers; all producers pause at `StartMixed` until every peer has started!
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by_key(|&i| match roles[i] {
        LocalRoleSpec::Observer => (0u8, 0u16, i),
        LocalRoleSpec::Full => (1u8, 0u16, i),
        LocalRoleSpec::Fallback => (2u8, 0u16, i),
        LocalRoleSpec::Stage(k) if k > 0 => (3u8, k, i),
        LocalRoleSpec::Stage(0) => (4u8, 0u16, i),
        LocalRoleSpec::Stage(_) => unreachable!(),
    });

    struct MixedChild {
        role: LocalRoleSpec,
        peer: Option<PeerId>,
        child: Child,
        input: Option<ChildStdin>,
        started: bool,
        local_training_done: bool,
        saved: bool,
        done: bool,
        committed_steps: usize,
    }

    #[derive(Clone, Debug)]
    struct TerminalEvidence {
        peer: PeerId,
        interval: (u16, u16),
        incoming_edge: Option<Digest>,
        outgoing_edge: Option<Digest>,
        incoming_decision: Option<Digest>,
        outgoing_decision: Option<Digest>,
        credit_tokens: u64,
        local_updated: bool,
        applied_delivered: bool,
        is_fallback: bool,
        commit_unknown: bool,
    }

    fn parse_peer_hex(hex: &str) -> Option<PeerId> {
        if hex.len() != 64 {
            return None;
        }
        let mut out = [0u8; 32];
        for i in 0..32 {
            out[i] = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).ok()?;
        }
        Some(out)
    }

    let expected_tokens_per_step = (cfg.batch as u64) * (cfg.context as u64);
    let has_observer = roles.iter().any(|r| matches!(r, LocalRoleSpec::Observer));
    let driver_count = roles
        .iter()
        .filter(|r| matches!(r, LocalRoleSpec::Stage(0)))
        .count();
    let max_downstream_steps = driver_count
        .checked_mul(cfg.steps)
        .context("mixed downstream aggregate step ceiling overflow")?;

    let exe = env::current_exe().context("cannot locate agora-server binary")?;
    let (tx, mut rx) = mpsc::channel::<(usize, Result<WorkerMsg>)>(count * 32);
    let mut readers = JoinSet::new();
    let mut children: HashMap<usize, MixedChild> = HashMap::new();

    let spawn_one = |idx: usize,
                     role: LocalRoleSpec,
                     tx: &mpsc::Sender<(usize, Result<WorkerMsg>)>,
                     readers: &mut JoinSet<()>|
     -> Result<MixedChild> {
        let mut child = Command::new(&exe)
            .args(["train", "--worker"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| format!("spawning mixed worker {idx}"))?;
        let input = child.stdin.take().context("missing worker stdin")?;
        let mut stdout = child.stdout.take().context("missing worker stdout")?;
        let tx_c = tx.clone();
        readers.spawn(async move {
            loop {
                let msg = read::<WorkerMsg>(&mut stdout).await;
                let terminal = matches!(msg, Ok(WorkerMsg::Done | WorkerMsg::Failed(_)) | Err(_));
                if tx_c.send((idx, msg)).await.is_err() || terminal {
                    break;
                }
            }
        });
        let local_training_done = !matches!(
            role,
            LocalRoleSpec::Stage(0) | LocalRoleSpec::Full | LocalRoleSpec::Fallback
        );
        Ok(MixedChild {
            role,
            peer: None,
            child,
            input: Some(input),
            started: false,
            local_training_done,
            saved: false,
            done: false,
            committed_steps: 0,
        })
    };

    let startup_deadline = Instant::now() + cfg.startup_timeout;
    let progress_budget = cfg.startup_timeout.max(pipeline.timeout * 2);
    let seed_idx = order[0];

    // P0-10 + P0-11: Unified event tracker used across startup AND execution so ZERO
    // completion, terminal, SPARTA, or save events are ever dropped during startup!
    type SpartaGroupKey = (u16, u64, agora_server::net::protocol::GroupId);
    struct SpartaGroupEvidence {
        roster: Vec<PeerId>,
        modes: Vec<agora_server::net::protocol::AveragingMode>,
        normal_reporters: HashSet<PeerId>,
        observer_reporters: HashSet<PeerId>,
    }
    struct MixedTracker {
        pending_evidence: HashMap<(PeerId, u64), Vec<TerminalEvidence>>,
        retired_attempts: HashMap<PeerId, HashSet<u64>>,
        confirmed_by_driver: HashMap<PeerId, usize>,
        active_partial_peers: HashSet<PeerId>,
        observer_pulled_groups: HashSet<SpartaGroupKey>,
        observer_snapshot_min_round: u64,
        normal_exchange_groups: HashSet<SpartaGroupKey>,
        sparta_groups: HashMap<SpartaGroupKey, SpartaGroupEvidence>,
        pending_driver_acks: Vec<PeerId>,
        progress_deadline: Instant,
    }
    let mut tracker = MixedTracker {
        pending_evidence: HashMap::new(),
        retired_attempts: HashMap::new(),
        confirmed_by_driver: HashMap::new(),
        active_partial_peers: HashSet::new(),
        observer_pulled_groups: HashSet::new(),
        observer_snapshot_min_round: 0,
        normal_exchange_groups: HashSet::new(),
        sparta_groups: HashMap::new(),
        pending_driver_acks: Vec::new(),
        progress_deadline: Instant::now() + progress_budget,
    };

    let verify_and_retire_chain = |driver: PeerId,
                                   seq: u64,
                                   parts: &[TerminalEvidence],
                                   confirmed_by_driver: &mut HashMap<PeerId, usize>,
                                   active_partial_peers: &mut HashSet<PeerId>|
     -> Result<bool> {
        let mut sorted = parts.to_vec();
        sorted.sort_by_key(|p| p.interval.0);
        // Check if contiguous `[0, stage_count)` is complete yet.
        let mut cursor = 0u16;
        for p in &sorted {
            if p.interval.0 != cursor || p.interval.1 <= p.interval.0 {
                return Ok(false);
            }
            cursor = p.interval.1;
        }
        if cursor != stage_count {
            return Ok(false);
        }
        // Complete contiguous partition `[0, S)`: strictly verify edges, edge-scoped decisions,
        // local mutation polarity, receipt delivery, and exact SPARTA token credit!
        let mut prev_out_edge: Option<Digest> = None;
        let mut prev_out_dec: Option<Digest> = None;
        for (hop, p) in sorted.iter().enumerate() {
            ensure!(
                !p.commit_unknown && p.applied_delivered,
                "attempt {seq} hop {hop} reported commit_unknown or undelivered Applied"
            );
            if hop == 0 {
                ensure!(
                    p.peer == driver && p.incoming_edge.is_none() && p.incoming_decision.is_none(),
                    "attempt {seq} hop 0 invalid driver binding"
                );
            } else {
                ensure!(
                    p.incoming_edge.is_some() && p.incoming_edge == prev_out_edge,
                    "attempt {seq} adjacent edge digest mismatch at hop {hop}"
                );
                ensure!(
                    p.incoming_decision.is_some() && p.incoming_decision == prev_out_dec,
                    "attempt {seq} adjacent Commit decision mismatch at hop {hop}"
                );
            }
            if p.interval.1 < stage_count {
                ensure!(
                    p.outgoing_edge.is_some() && p.outgoing_decision.is_some(),
                    "attempt {seq} non-terminal hop {hop} missing outgoing edge/decision"
                );
            } else {
                ensure!(
                    p.outgoing_edge.is_none() && p.outgoing_decision.is_none(),
                    "attempt {seq} terminal hop {hop} unexpectedly set outgoing edge/decision"
                );
            }
            if p.is_fallback {
                ensure!(
                    !p.local_updated && p.credit_tokens == 0,
                    "attempt {seq} fallback hop {hop} illegally claimed update or SPARTA credit"
                );
            } else {
                ensure!(
                    p.local_updated && p.credit_tokens == expected_tokens_per_step,
                    "attempt {seq} Partial hop {hop} credit {} != {expected_tokens_per_step} or not updated",
                    p.credit_tokens
                );
                active_partial_peers.insert(p.peer);
            }
            prev_out_edge = p.outgoing_edge;
            prev_out_dec = p.outgoing_decision;
        }
        *confirmed_by_driver.entry(driver).or_insert(0) += 1;
        Ok(true)
    };

    let process_progress = |i: usize,
                            ev: &Progress,
                            children: &mut HashMap<usize, MixedChild>,
                            tracker: &mut MixedTracker|
     -> Result<()> {
        match ev {
            Progress::ObserverStarted {
                peer,
                run,
                pipeline_digest,
                ..
            } => {
                ensure!(
                    *run == expected_run && *pipeline_digest == expected_pipeline,
                    "worker {i} identity mismatch against parent plan"
                );
                if let Some(c) = children.get_mut(&i) {
                    ensure!(
                        c.role == LocalRoleSpec::Observer,
                        "worker {i} emitted ObserverStarted for non-observer role {:?}",
                        c.role
                    );
                    c.peer = Some(*peer);
                    c.started = true;
                }
            }
            Progress::PartialStarted {
                peer,
                stage_id,
                run,
                pipeline_digest,
                ..
            } => {
                ensure!(
                    *run == expected_run && *pipeline_digest == expected_pipeline,
                    "worker {i} identity mismatch against parent plan"
                );
                if let Some(c) = children.get_mut(&i) {
                    ensure!(
                        c.role == LocalRoleSpec::Stage(*stage_id),
                        "worker {i} emitted PartialStarted(stage={stage_id}) for role {:?}",
                        c.role
                    );
                    c.peer = Some(*peer);
                    c.started = true;
                }
            }
            Progress::Started {
                name,
                run,
                pipeline_digest,
                ..
            } => {
                ensure!(
                    *run == expected_run && *pipeline_digest == expected_pipeline,
                    "worker {i} identity mismatch against parent plan"
                );
                if let Some(c) = children.get_mut(&i) {
                    ensure!(
                        matches!(c.role, LocalRoleSpec::Full | LocalRoleSpec::Fallback),
                        "worker {i} emitted Started for role {:?}",
                        c.role
                    );
                    if let Some(parsed) = parse_peer_hex(name) {
                        c.peer = Some(parsed);
                    }
                    c.started = true;
                }
            }
            Progress::PartialReport { step, .. }
            | Progress::Report { step, .. }
            | Progress::PipelineReport { step, .. } => {
                tracker.progress_deadline = Instant::now() + progress_budget;
                if let Some(c) = children.get_mut(&i) {
                    c.committed_steps = c.committed_steps.max(*step);
                }
            }
            Progress::LocalTrainingDone { peer, steps } => {
                tracker.progress_deadline = Instant::now() + progress_budget;
                if let Some(c) = children.get_mut(&i) {
                    if let Some(bound) = c.peer {
                        ensure!(
                            bound == *peer,
                            "worker {i} peer mismatch on LocalTrainingDone"
                        );
                    } else {
                        c.peer = Some(*peer);
                    }
                    c.committed_steps = c.committed_steps.max(*steps);
                    c.local_training_done = true;
                }
            }
            Progress::StepRejected { .. }
            | Progress::RejectedBatchRows { .. }
            | Progress::ComponentNorms { .. }
            | Progress::ComponentDrift { .. }
            | Progress::RecoveryStarted { .. }
            | Progress::RecoveryProgress { .. }
            | Progress::RecoveryCompleted { .. }
            | Progress::RecoveryFailed { .. }
            | Progress::QuarantineChanged { .. } => {
                // Diagnostic/recovery events are forwarded to output without extending
                // the successful-training progress deadline indefinitely (ADR 011 §12.5).
            }
            Progress::PipelineAttemptTerminal {
                driver,
                attempt_seq,
                peer,
                interval,
                incoming_edge,
                outgoing_edge,
                incoming_decision,
                outgoing_decision,
                credit_tokens,
                local_updated,
                applied_delivered,
                is_fallback,
                commit_unknown,
            } => {
                tracker.progress_deadline = Instant::now() + progress_budget;
                ensure!(
                    !commit_unknown && *applied_delivered,
                    "mixed local attempt ({attempt_seq}) ended with commit_unknown or undelivered Applied on worker {i}"
                );
                // P0-10: Reject duplicate replays of an already-retired (driver, attempt_seq)!
                ensure!(
                    !tracker
                        .retired_attempts
                        .get(driver)
                        .is_some_and(|s| s.contains(attempt_seq)),
                    "duplicate terminal evidence for already-retired attempt ({attempt_seq}) on worker {i}"
                );
                // Bind reporting child strictly to its declared role and PeerId!
                if let Some(c) = children.get(&i) {
                    if let Some(bound) = c.peer {
                        ensure!(
                            bound == *peer,
                            "worker {i} claimed terminal evidence for wrong peer"
                        );
                    }
                    match c.role {
                        LocalRoleSpec::Stage(k) => ensure!(
                            !*is_fallback && *interval == (k, k + 1),
                            "worker {i} Stage({k}) reported invalid interval {:?} or fallback={is_fallback}",
                            interval
                        ),
                        LocalRoleSpec::Fallback => ensure!(
                            *is_fallback,
                            "worker {i} Fallback reported is_fallback=false"
                        ),
                        other => {
                            bail!("worker {i} ({other:?}) cannot emit PipelineAttemptTerminal")
                        }
                    }
                }
                let entry = tracker
                    .pending_evidence
                    .entry((*driver, *attempt_seq))
                    .or_default();
                ensure!(
                    !entry
                        .iter()
                        .any(|e| e.peer == *peer && e.interval == *interval),
                    "duplicate hop evidence for attempt ({attempt_seq}) interval {:?} on worker {i}",
                    interval
                );
                entry.push(TerminalEvidence {
                    peer: *peer,
                    interval: *interval,
                    incoming_edge: *incoming_edge,
                    outgoing_edge: *outgoing_edge,
                    incoming_decision: *incoming_decision,
                    outgoing_decision: *outgoing_decision,
                    credit_tokens: *credit_tokens,
                    local_updated: *local_updated,
                    applied_delivered: *applied_delivered,
                    is_fallback: *is_fallback,
                    commit_unknown: *commit_unknown,
                });
                if verify_and_retire_chain(
                    *driver,
                    *attempt_seq,
                    entry,
                    &mut tracker.confirmed_by_driver,
                    &mut tracker.active_partial_peers,
                )? {
                    tracker.pending_evidence.remove(&(*driver, *attempt_seq));
                    tracker
                        .retired_attempts
                        .entry(*driver)
                        .or_default()
                        .insert(*attempt_seq);
                    tracker.pending_driver_acks.push(*driver);
                }
                // P0-10 + ADR 008 §11: Strictly enforce <= 2 unmatched concurrent attempts per driver
                // (paired with ParentMsg::AckAttempt release upon verified chain retirement!).
                let unmatched_for_driver = tracker
                    .pending_evidence
                    .keys()
                    .filter(|(d, _)| *d == *driver)
                    .count();
                ensure!(
                    unmatched_for_driver <= 2,
                    "driver exceeded bounded unmatched terminal evidence ({unmatched_for_driver} > 2)"
                );
            }
            Progress::RoundCompleted {
                peer,
                stage,
                mode,
                round,
                group,
                roster,
                roster_modes,
                remote_elems,
                ..
            } => {
                tracker.progress_deadline = Instant::now() + progress_budget;
                if let Some(c) = children.get(&i)
                    && let Some(bound) = c.peer
                {
                    ensure!(bound == *peer, "worker {i} peer mismatch on RoundCompleted");
                }
                if let Some(gid) = *group {
                    ensure!(
                        roster.len() == roster_modes.len() && roster.contains(peer),
                        "worker {i} reported inconsistent SPARTA roster for stage {stage} round {round}"
                    );
                    let key = (*stage, *round, gid);
                    let entry =
                        tracker
                            .sparta_groups
                            .entry(key)
                            .or_insert_with(|| SpartaGroupEvidence {
                                roster: roster.clone(),
                                modes: roster_modes.clone(),
                                normal_reporters: HashSet::new(),
                                observer_reporters: HashSet::new(),
                            });
                    ensure!(
                        entry.roster == *roster && entry.modes == *roster_modes,
                        "SPARTA roster disagreement on stage {stage} round {round}"
                    );
                    match *mode {
                        agora_server::net::protocol::AveragingMode::Observer => {
                            entry.observer_reporters.insert(*peer);
                            if *remote_elems > 0 {
                                tracker.observer_pulled_groups.insert(key);
                            }
                        }
                        agora_server::net::protocol::AveragingMode::Normal => {
                            entry.normal_reporters.insert(*peer);
                            if *remote_elems > 0 {
                                tracker.normal_exchange_groups.insert(key);
                            }
                        }
                        agora_server::net::protocol::AveragingMode::Client => {}
                    }
                }
            }
            Progress::SnapshotPublished { run, stamp, .. } => {
                tracker.progress_deadline = Instant::now() + progress_budget;
                ensure!(
                    *run == expected_run && stamp.stages.len() == usize::from(stage_count),
                    "worker {i} published SnapshotPublished with mismatched run or stage count"
                );
                let min_round = stamp
                    .stages
                    .iter()
                    .map(|s| s.stage_round)
                    .min()
                    .unwrap_or(0);
                tracker.observer_snapshot_min_round =
                    tracker.observer_snapshot_min_round.max(min_round);
            }
            Progress::Saved(path, _) => {
                ensure!(path.is_file(), "worker {i} reported nonexistent checkpoint");
                if let Some(c) = children.get_mut(&i) {
                    c.saved = true;
                }
            }
            _ => {}
        }
        Ok(())
    };

    let result = async {
        let expected_stage_remotes = |idx: usize| -> usize {
            let hosts_stage = |r: LocalRoleSpec, k: u16| -> bool {
                matches!(
                    r,
                    LocalRoleSpec::Observer | LocalRoleSpec::Full | LocalRoleSpec::Fallback
                ) || r == LocalRoleSpec::Stage(k)
            };
            match roles[idx] {
                LocalRoleSpec::Stage(k) => roles
                    .iter()
                    .enumerate()
                    .filter(|&(j, &r)| j != idx && hosts_stage(r, k))
                    .count(),
                LocalRoleSpec::Full | LocalRoleSpec::Fallback => (0..stage_count)
                    .map(|k| {
                        roles
                            .iter()
                            .enumerate()
                            .filter(|&(j, &r)| j != idx && hosts_stage(r, k))
                            .count()
                    })
                    .min()
                    .unwrap_or(0),
                LocalRoleSpec::Observer => 0,
            }
        };

        // P2-7: Register EVERY spawned child (including seed) inside `children` BEFORE init writes
        // so any startup failure cleanly kills and reaps every child!
        let seed_child = spawn_one(seed_idx, roles[seed_idx], &tx, &mut readers)?;
        children.insert(seed_idx, seed_child);
        let mut seed_cfg = cfg.clone();
        if matches!(roles[seed_idx], LocalRoleSpec::Stage(k) if k > 0) {
            seed_cfg.steps = max_downstream_steps;
        }
        let init_seed = ParentMsg::InitMixed {
            model,
            role: roles[seed_idx],
            cfg: Box::new(seed_cfg),
            custody:starts.get(seed_idx).cloned(),
            safety: Box::new(safety.clone()),
            plan: Box::new(plan.clone()),
            microbatches: pipeline.microbatches,
            max_inflight: pipeline.max_inflight_microbatches,
            max_leases: pipeline.max_active_leases,
            max_activation_bytes: pipeline.max_activation_bytes,
            timeout_ms: pipeline.timeout.as_millis() as u64,
            lease_ttl_ms: pipeline.lease_ttl.as_millis() as u64,
            fallback_replica_bytes: pipeline.fallback_replica_bytes,
            join_ticket: None,
            min_stage_peers: expected_stage_remotes(seed_idx),
            index: seed_idx,
        };
        if let Some(stdin) = children.get_mut(&seed_idx).and_then(|c| c.input.as_mut()) {
            stdin.write_all(&frame(&init_seed)?).await?;
            stdin.flush().await?;
        }

        // Wait for seed worker to emit its private invite ticket (dispatching ALL progress via
        // unified handler so zero completion/terminal events are lost during startup, P0-11!).
        let mut invite_ticket: Option<String> = None;
        while invite_ticket.is_none() {
            let (i, msg) = tokio::select! {
                _ = stop.cancelled() => bail!("mixed local cancelled during seed startup"),
                res = timeout_at(startup_deadline, rx.recv()) => {
                    res.context("timed out waiting for seed invite")?.context("seed exited")?
                }
            };
            match msg? {
                WorkerMsg::MixedInvite(t) => {
                    invite_ticket = Some(t);
                }
                WorkerMsg::Progress(ev) => {
                    process_progress(i, &ev, &mut children, &mut tracker)?;
                    output::report(*ev);
                }
                WorkerMsg::Failed(e) => bail!("seed worker {i} failed: {e}"),
                WorkerMsg::Done => bail!("seed worker {i} exited before emitting invite"),
                _ => {}
            }
        }
        let ticket = invite_ticket.unwrap();

        // Spawn all remaining workers (services + producers) — producers pause at `StartMixed`
        // right after emitting Started/PartialStarted so every stage gossip topic & pipeline
        // service is live BEFORE any producer fires step 1!
        for &idx in order.iter().skip(1) {
            let ch = spawn_one(idx, roles[idx], &tx, &mut readers)?;
            children.insert(idx, ch);
            let mut w_cfg = cfg.clone();
            if matches!(roles[idx], LocalRoleSpec::Stage(k) if k > 0) {
                w_cfg.steps = max_downstream_steps;
            }
            let init = ParentMsg::InitMixed {
                model,
                role: roles[idx],
                cfg: Box::new(w_cfg),
                custody:starts.get(idx).cloned(),
                safety: Box::new(safety.clone()),
                plan: Box::new(plan.clone()),
                microbatches: pipeline.microbatches,
                max_inflight: pipeline.max_inflight_microbatches,
                max_leases: pipeline.max_active_leases,
                max_activation_bytes: pipeline.max_activation_bytes,
                timeout_ms: pipeline.timeout.as_millis() as u64,
                lease_ttl_ms: pipeline.lease_ttl.as_millis() as u64,
                fallback_replica_bytes: pipeline.fallback_replica_bytes,
                join_ticket: Some(ticket.clone()),
                min_stage_peers: expected_stage_remotes(idx),
                index: idx,
            };
            if let Some(stdin) = children.get_mut(&idx).and_then(|c| c.input.as_mut()) {
                stdin.write_all(&frame(&init)?).await?;
                stdin.flush().await?;
            }
        }

        // Wait for ALL declared workers (including Seed, services, Full, Fallback, and Stage(0))
        // to emit Started/PartialStarted/ObserverStarted before releasing the start barrier!
        while !children.values().all(|c| c.started) {
            let (i, msg) = tokio::select! {
                _ = stop.cancelled() => bail!("mixed local cancelled during worker startup"),
                res = timeout_at(startup_deadline, rx.recv()) => {
                    res.context("timed out waiting for mixed workers to start")?
                        .context("worker stream closed")?
                }
            };
            match msg? {
                WorkerMsg::Progress(ev) => {
                    process_progress(i, &ev, &mut children, &mut tracker)?;
                    output::report(*ev);
                }
                WorkerMsg::Failed(e) => bail!("worker {i} failed during startup: {e}"),
                WorkerMsg::Done => bail!("worker {i} exited before startup"),
                _ => {}
            }
        }

        // Release the synchronized mixed start barrier (`ParentMsg::StartMixed`) for all workers!
        let start_bytes = frame(&ParentMsg::StartMixed)?;
        for c in children.values_mut() {
            if let Some(stdin) = c.input.as_mut() {
                stdin.write_all(&start_bytes).await?;
                stdin.flush().await?;
            }
        }

        let observer_all_stages_verified = |tracker: &MixedTracker| -> bool {
            (0..stage_count).all(|k| {
                tracker.observer_pulled_groups.iter().any(|key| {
                    key.0 == k
                        && tracker.sparta_groups.get(key).is_some_and(|ev| {
                            !ev.observer_reporters.is_empty() && !ev.normal_reporters.is_empty()
                        })
                })
            })
        };

        let mut stop_sent = false;
        let maybe_send_stop = |children: &mut HashMap<usize, MixedChild>,
                               tracker: &MixedTracker,
                               stop_sent: &mut bool|
         -> Result<Vec<(usize, Vec<u8>)>> {
            let all_producers_done = children.values().all(|c| c.local_training_done);
            let observer_ready_to_stop = !has_observer
                || (observer_all_stages_verified(tracker)
                    && tracker.observer_snapshot_min_round >= 1);
            if all_producers_done && observer_ready_to_stop && !*stop_sent {
                *stop_sent = true;
                let stop_bytes = frame(&ParentMsg::StopMixed)?;
                let targets: Vec<(usize, Vec<u8>)> = children
                    .iter()
                    .filter(|(_, c)| !c.done)
                    .map(|(&idx, _)| (idx, stop_bytes.clone()))
                    .collect();
                return Ok(targets);
            }
            Ok(Vec::new())
        };

        // Check immediately in case a fast producer finished during startup (P0-11)!
        for (idx, bytes) in maybe_send_stop(&mut children, &tracker, &mut stop_sent)? {
            if let Some(stdin) = children.get_mut(&idx).and_then(|c| c.input.as_mut()) {
                stdin.write_all(&bytes).await?;
                stdin.flush().await?;
            }
        }

        while !children.values().all(|c| c.done) {
            let (i, msg) = tokio::select! {
                _ = stop.cancelled() => bail!("mixed local cancelled"),
                res = timeout_at(tracker.progress_deadline, rx.recv()) => {
                    res.context("mixed local stalled without producer progress")?
                        .context("worker channel closed")?
                }
            };
            match msg? {
                WorkerMsg::Progress(ev) => {
                    process_progress(i, &ev, &mut children, &mut tracker)?;
                    output::report(*ev);
                    if !tracker.pending_driver_acks.is_empty() {
                        let ack_bytes = frame(&ParentMsg::AckAttempt)?;
                        for drv_peer in tracker.pending_driver_acks.drain(..) {
                            if let Some(c) = children
                                .values_mut()
                                .find(|c| c.peer == Some(drv_peer) && !c.done)
                                && let Some(stdin) = c.input.as_mut()
                            {
                                stdin.write_all(&ack_bytes).await?;
                                stdin.flush().await?;
                            }
                        }
                    }
                    for (idx, bytes) in maybe_send_stop(&mut children, &tracker, &mut stop_sent)? {
                        if let Some(stdin) = children.get_mut(&idx).and_then(|c| c.input.as_mut()) {
                            stdin.write_all(&bytes).await?;
                            stdin.flush().await?;
                        }
                    }
                }
                WorkerMsg::Failed(e) => bail!("mixed worker {i} failed: {e}"),
                WorkerMsg::MixedInvite(_) => bail!("unexpected MixedInvite in mixed local run"),
                WorkerMsg::Done => {
                    if let Some(c) = children.get_mut(&i) {
                        c.done = true;
                        if matches!(c.role, LocalRoleSpec::Stage(0) | LocalRoleSpec::Full) {
                            c.local_training_done = true;
                        }
                        c.input = None;
                    }
                    for (idx, bytes) in maybe_send_stop(&mut children, &tracker, &mut stop_sent)? {
                        if let Some(stdin) = children.get_mut(&idx).and_then(|c| c.input.as_mut()) {
                            stdin.write_all(&bytes).await?;
                            stdin.flush().await?;
                        }
                    }
                }
                _ => {}
            }
        }

        // P2-7: Bounded final child wait!
        let wait_deadline = Instant::now() + std::time::Duration::from_secs(30);
        for (&i, c) in &mut children {
            c.input = None;
            let status = timeout_at(wait_deadline, c.child.wait())
                .await
                .with_context(|| format!("timed out waiting for mixed worker {i} to exit"))??;
            ensure!(status.success(), "mixed worker {i} exited with {status}");
            ensure!(c.saved, "mixed worker {i} did not save checkpoint");
            if matches!(
                c.role,
                LocalRoleSpec::Stage(0) | LocalRoleSpec::Full | LocalRoleSpec::Fallback
            ) {
                ensure!(
                    c.committed_steps == cfg.steps,
                    "producer worker {i} ({:?}) completed {} != {} steps",
                    c.role,
                    c.committed_steps,
                    cfg.steps
                );
            }
        }

        // P0-10: Require ZERO unresolved partial attempt records, EXACT per-driver confirmation
        // counts for EVERY declared Stage(0) driver, participation of EVERY declared Partial,
        // per-stage Observer pulls + post-pull snapshot, AND per-stage Normal SPARTA exchanges!
        ensure!(
            tracker.pending_evidence.is_empty(),
            "mixed local ended with {} incomplete/unmatched pipeline attempt(s)",
            tracker.pending_evidence.len()
        );
        for (&i, c) in &children {
            if c.role == LocalRoleSpec::Stage(0) {
                let peer = c
                    .peer
                    .with_context(|| format!("driver worker {i} never reported PeerId"))?;
                let got = tracker
                    .confirmed_by_driver
                    .get(&peer)
                    .copied()
                    .unwrap_or(0);
                ensure!(
                    got == cfg.steps,
                    "driver worker {i} confirmed {got} != {} valid end-to-end chains",
                    cfg.steps
                );
            }
            if matches!(c.role, LocalRoleSpec::Stage(_)) {
                let peer = c
                    .peer
                    .with_context(|| format!("partial worker {i} never reported PeerId"))?;
                ensure!(
                    tracker.active_partial_peers.contains(&peer),
                    "declared Partial worker {i} ({:?}) never participated in any confirmed chain",
                    c.role
                );
            }
        }
        if has_observer {
            ensure!(
                observer_all_stages_verified(&tracker),
                "mixed local Observer did not record trainer-matched SPARTA pulls on all {stage_count} stages"
            );
            ensure!(
                tracker.observer_snapshot_min_round >= 1,
                "mixed local Observer did not publish a post-pull snapshot across all {stage_count} stages"
            );
        }
        for k in 0..stage_count {
            let normal_count = roles
                .iter()
                .filter(|r| {
                    matches!(r, LocalRoleSpec::Full | LocalRoleSpec::Fallback)
                        || **r == LocalRoleSpec::Stage(k)
                })
                .count();
            if normal_count >= 2 {
                let agreed = tracker.normal_exchange_groups.iter().any(|key| {
                    key.0 == k
                        && tracker
                            .sparta_groups
                            .get(key)
                            .is_some_and(|ev| ev.normal_reporters.len() >= 2)
                });
                ensure!(
                    agreed,
                    "stage {k} has {normal_count} Normal trainers but recorded zero mutually agreed Normal-mode SPARTA exchanges"
                );
            }
        }
        Ok::<_, anyhow::Error>(())
    }
    .await;

    if result.is_err() {
        for c in children.values_mut() {
            c.input = None;
            let _ = c.child.start_kill();
        }
        for c in children.values_mut() {
            let _ = c.child.wait().await;
        }
        rx.close();
    }
    while let Some(r) = readers.join_next().await {
        r?;
    }
    result
}
