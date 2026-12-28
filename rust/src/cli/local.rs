//! Private bounded worker protocol and all-child supervisor.
use super::{catalog::ModelId, output};
use agora_server::{
    core::{
        Participation, Progress, TrainingConfig,
        server::runtime::{Gate, LocalWorker, Startup},
    },
    net::{
        Transport,
        protocol::{GroupId, PeerId},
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
const LIMIT: usize = 1 << 20;
#[derive(Serialize, Deserialize)]
enum ParentMsg {
    Init {
        model: ModelId,
        cfg: Box<TrainingConfig>,
        key: [u8; 32],
        index: usize,
        count: usize,
    },
    Bootstrap(Vec<EndpointAddr>),
    Gate(Gate),
}
#[derive(Serialize, Deserialize)]
enum WorkerMsg {
    Bound(EndpointAddr, u64),
    Ready(Vec<PeerId>),
    Primed(u64),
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
    let ParentMsg::Init {
        model,
        cfg,
        key,
        index,
        count,
    } = read(&mut input).await?
    else {
        bail!("missing private Init")
    };
    ensure!(
        (2..=256).contains(&count)
            && index < count
            && !cfg.internet
            && matches!(cfg.participation,Participation::Create(n) if n==count),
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
    let transport = Transport::bind_local_with_sentinel(key, cfg.sentinel).await?;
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
                Startup::Ready(ids) => WorkerMsg::Ready(ids),
                Startup::Primed(tokens) => WorkerMsg::Primed(tokens),
            })?;
        }
        std::future::pending::<Result<()>>().await
    };
    #[cfg(feature = "test-hooks")]
    if index == 0 && env::var("AGORA_LOCAL_FAULT").as_deref() == Ok("skew") {
        tokio::time::sleep(std::time::Duration::from_secs(31)).await;
    }
    let training = model.run_local(*cfg, worker, |event| {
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
        result=training=>{
            if let Err(err)=result{
                // An outstanding stdin read can outlive the runtime future.
                // Notify the supervisor before it starts waiting on our exit.
                send(WorkerMsg::Failed(format!("{err:#}")))?;
                return Err(err);
            }
            send(WorkerMsg::Done)
        }
        result=commands=>result,
        result=responses=>result
    }
}
struct Worker {
    child: Child,
    input: ChildStdin,
    addr: Option<EndpointAddr>,
    identity: Option<([u8; 32], [u8; 32])>,
    ready: bool,
    primed: bool,
    exchanged: bool,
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
pub(super) async fn launch(model: ModelId, count: usize, cfg: TrainingConfig) -> Result<()> {
    let deadline = Instant::now() + cfg.startup_timeout;
    let mut workers = Vec::with_capacity(count);
    let mut readers = JoinSet::new();
    let (tx, mut rx) = mpsc::channel(2 * count);
    let mut phase = "bind";
    let result = async {
        let key = iroh::SecretKey::generate().to_bytes();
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
                exchanged: false,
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
                    key,
                    index: i,
                    count,
                }),
            )
            .await??;
        }
        drop(tx);
        let mut ids = BTreeSet::new();
        let mut identity = None;
        let mut groups: HashMap<GroupId, HashSet<PeerId>> = HashMap::new();
        while !workers.iter().all(|w| w.done) {
            let next = if phase == "training" {
                rx.recv().await
            } else {
                timeout_at(deadline, rx.recv())
                    .await
                    .context("absolute startup deadline expired")?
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
                WorkerMsg::Ready(live) => {
                    ensure!(
                        phase == "discovery"
                            && w.identity.is_some()
                            && !w.ready
                            && live == ids.iter().copied().collect::<Vec<_>>(),
                        "worker {i} cohort mismatch"
                    );
                    w.ready = true;
                }
                WorkerMsg::Primed(n) => {
                    ensure!(
                        phase == "prime" && !w.primed && n == (cfg.batch * cfg.context) as u64,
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
                            layout,
                            name,
                            peers,
                            ..
                        } => {
                            ensure!(
                                w.identity.is_none()
                                    && *peers == count
                                    && *name == blake3::Hash::from_bytes(id).to_string(),
                                "worker {i} startup mismatch"
                            );
                            let pair = (*run, *layout);
                            ensure!(
                                *identity.get_or_insert(pair) == pair,
                                "incompatible local workers"
                            );
                            w.identity = Some(pair);
                        }
                        Progress::RoundCompleted {
                            peer,
                            group: Some(g),
                            roster,
                            remote_elems,
                            stats,
                            ..
                        } if *remote_elems > 0 => {
                            ensure!(
                                *peer == id
                                    && roster.contains(&id)
                                    && roster.iter().all(|id| ids.contains(id))
                                    && stats.payload_bytes > 0,
                                "invalid local exchange"
                            );
                            groups.entry(*g).or_default().insert(id);
                        }
                        Progress::Report {
                            exchanges,
                            final_report: true,
                            ..
                        } => {
                            ensure!(!w.reported, "duplicate final report");
                            w.reported = true;
                            w.exchanged = *exchanges > 0;
                        }
                        Progress::Saved(path, _) => {
                            ensure!(
                                w.reported && path.is_file(),
                                "worker {i} invalid saved report"
                            );
                            w.saved = true;
                        }
                        _ => {}
                    }
                    output::report(event);
                }
                WorkerMsg::Failed(err) => bail!("worker {i} failed during {phase}: {err}"),
                WorkerMsg::Done => {
                    ensure!(phase == "training" && w.saved, "worker {i} incomplete");
                    w.done = true;
                    w.input.shutdown().await?;
                }
            }
            let msg = match phase {
                "bind" if ids.len() == count => {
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
        for (i, w) in workers.iter_mut().enumerate() {
            let status = w.child.wait().await?;
            ensure!(status.success(), "worker {i} exited with {status}");
            let id = w.addr.as_ref().unwrap().id;
            ensure!(
                w.exchanged
                    && groups
                        .values()
                        .any(|set| set.len() >= 2 && set.contains(id.as_bytes())),
                "degraded local run: worker {i} has no verified shared exchange"
            );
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
