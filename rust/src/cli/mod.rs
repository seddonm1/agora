//! Commands, defaults, JSON config loading, and conversion from user input to library settings.
mod catalog;
mod fetch;
mod local;
mod output;

use std::{fs, io::Read, net::SocketAddr, path::Path, path::PathBuf, time::Duration};

use agora_server::{
    core::{
        BootstrapFromObserver, ObserverConfig, Participation, RunPlanV1, TrainOptions,
        TrainingConfig, server::descriptor::parse_hex_digest,
    },
    models::spec::Split,
    net::{
        Invite,
        protocol::sentinel::{SentinelConfig, SentinelMode},
    },
    tch::{DEFAULT_PARTITION_SEED, WirePrecision},
};
use anyhow::{Context, Result, ensure};
use catalog::ModelId;
use clap::{ArgGroup, Args, Parser};
use serde::Deserialize;
use tokio_util::sync::CancellationToken;

const DEFAULT_DATA: &str = "data";

/// The server's top-level commands.
#[derive(Parser)]
#[command(
    version,
    about = "Continue pretraining causal LMs with multi-stage FP32 SPARTA and Iroh"
)]
enum Cli {
    /// Download and verify the pinned checkpoint and tokenizer.
    Fetch {
        /// Model family to fetch.
        #[arg(long, value_enum, default_value_t = ModelId::Olmicro)]
        model: ModelId,
        /// Directory for the published model files (defaults to the model's standard path).
        #[arg(long)]
        model_dir: Option<PathBuf>,
    },
    /// Compute and write a verified `RunPlanV1` JSON file offline without starting networking.
    Plan(PlanArgs),
    /// Train a model locally or in a consensus-free Iroh cluster.
    ///
    /// Pass a `.parquet` file or a directory of `.parquet` files to `--data`;
    /// rows are streamed directly through multi-threaded tokenizers with zero
    /// disk cache.
    Train(TrainArgs),
    /// Run a CPU-only Full Observer that follows all pipeline stages and serves checkpoints.
    Observe(ObserveArgs),
}

/// Optional explicit node role guard in JSON config files.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum RoleConfig {
    /// Full trainer (`agora-server train`).
    Trainer,
    /// CPU-only Full Observer (`agora-server observe`).
    Observer,
}

/// Wire precision option accepted in a JSON config file.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum PrecisionConfig {
    /// 24-bit round-to-nearest-even float + ZipNN exponent zstd (default).
    #[default]
    Fp24,
    /// Lossless 32-bit float + ZipNN exponent zstd.
    Fp32,
}

impl From<PrecisionConfig> for WirePrecision {
    fn from(value: PrecisionConfig) -> Self {
        match value {
            PrecisionConfig::Fp24 => WirePrecision::Fp24,
            PrecisionConfig::Fp32 => WirePrecision::Fp32,
        }
    }
}

/// JSON schema for explicitly trusted Observer startup bootstrap.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BootstrapJson {
    /// Hex-encoded 32-byte Observer endpoint ID.
    peer: String,
    /// Optional hex-encoded 32-byte snapshot root digest pin.
    snapshot_id: Option<String>,
    /// Overall startup bootstrap timeout in seconds (default 180).
    timeout_secs: Option<u64>,
    /// Optional per-stage minimum applied round floors.
    min_stage_rounds: Option<Vec<u64>>,
}

impl BootstrapJson {
    fn resolve(self) -> Result<BootstrapFromObserver> {
        let peer = parse_hex_digest(&self.peer).context("invalid bootstrap_from_observer.peer")?;
        let snapshot_id = self
            .snapshot_id
            .as_deref()
            .map(parse_hex_digest)
            .transpose()
            .context("invalid bootstrap_from_observer.snapshot_id")?;
        Ok(BootstrapFromObserver {
            peer,
            snapshot_id,
            timeout: Duration::from_secs(self.timeout_secs.unwrap_or(600)),
            min_stage_rounds: self.min_stage_rounds,
        })
    }
}

/// Optional JSON configuration file for hyperparameters and advanced paths.
///
/// Every field is optional and falls back to sensible defaults. Unknown fields
/// are rejected so typos fail immediately.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct FileConfig {
    /// Optional role guard (`"trainer"` only for `train`).
    role: Option<RoleConfig>,
    /// Model family identifier (`"olmicro"` default).
    model: Option<ModelId>,
    /// Number of balanced pipeline stages (`>= 1`). Mutually exclusive with `pipeline_cuts`.
    pipeline_stages: Option<u16>,
    /// Explicit interior block cut indices. Mutually exclusive with `pipeline_stages`.
    pipeline_cuts: Option<Vec<u32>>,
    device: Option<String>,
    bandwidth_mbps: Option<f32>,
    partition_seed: Option<u64>,
    startup_timeout_secs: Option<u64>,
    /// Directory containing the pinned model files.
    model_dir: Option<PathBuf>,
    /// Parquet file (`text` column) or directory of `.parquet` files.
    data: Option<PathBuf>,
    /// Directory for saved checkpoints.
    out: Option<PathBuf>,
    /// Optional saved checkpoint to initialize weights from.
    weights: Option<PathBuf>,
    /// Total optimizer steps.
    steps: Option<usize>,
    /// Optimizer steps between reports and target SPARTA synchronization cadence.
    sync_every: Option<usize>,
    /// Sequences per optimizer step (`1..=128`).
    batch: Option<usize>,
    /// Tokens per sequence (`1..=8192`).
    context: Option<usize>,
    /// CPU threads per trainer (`1..=256`).
    threads: Option<i32>,
    /// Positive `AdamW` learning rate.
    lr: Option<f64>,
    /// Per-round timeout in seconds (`1..=86400`).
    timeout_secs: Option<u64>,
    /// SPARTA wire precision (`"fp24"` or `"fp32"`).
    wire_precision: Option<PrecisionConfig>,
    /// Optional step at which to retire gracefully and save local weights.
    leave_at: Option<usize>,
    /// Optional custom Iroh relay URL (connect to a remote relay, or advertise
    /// this URL when `serve_relay` is enabled behind a TLS reverse proxy).
    relay: Option<String>,
    /// Optional local socket address to host an in-process `iroh-relay` server
    /// inside this node (e.g. `"127.0.0.1:3340"`).
    serve_relay: Option<SocketAddr>,
    /// SENTINEL anomaly gating mode (`"enforce"`, `"monitor"`, or `"off"`).
    sentinel: Option<SentinelMode>,
    /// Distinct non-banned peer votes required to ban a client (`0` disables bans).
    ban_quorum: Option<usize>,
    /// Optional explicit trusted Observer pin for startup catch-up bootstrap.
    bootstrap_from_observer: Option<BootstrapJson>,
}

/// Optional JSON configuration file for `agora-server observe`.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct ObserverFileConfig {
    /// Optional role guard (`"observer"` only for `observe`).
    role: Option<RoleConfig>,
    /// Model family identifier (`"olmicro"` default).
    model: Option<ModelId>,
    /// Directory containing the pinned model files.
    model_dir: Option<PathBuf>,
    /// Optional initial checkpoint matching `plan.initial_weights_sha256`.
    weights: Option<PathBuf>,
    /// Directory for periodic and final safetensors checkpoints.
    out: Option<PathBuf>,
    /// CPU threads for tensor operations (`1..=256`).
    threads: Option<i32>,
    /// Advertised upload capacity in Mbps.
    bandwidth_mbps: Option<f32>,
    /// Startup subscription budget in seconds.
    startup_timeout_secs: Option<u64>,
    /// Optional custom Iroh relay URL.
    relay: Option<String>,
    /// Optional local socket address for an in-process `iroh-relay` server.
    serve_relay: Option<SocketAddr>,
    /// SENTINEL configuration mode.
    sentinel: Option<SentinelMode>,
    /// Ban quorum setting.
    ban_quorum: Option<usize>,
    /// Frozen snapshot cadence in seconds (default 60).
    snapshot_interval_secs: Option<u64>,
    /// Optional periodic disk checkpoint cadence in seconds.
    save_interval_secs: Option<u64>,
    /// Whether to serve frozen checkpoints over `agora/boundary/2` (default true).
    serve_checkpoints: Option<bool>,
    /// Optional explicit trusted Observer pin for startup catch-up bootstrap.
    bootstrap_from_observer: Option<BootstrapJson>,
}

/// Offline `RunPlanV1` generator arguments.
#[derive(Args)]
struct PlanArgs {
    /// Optional JSON file specifying model, split, and hyperparameters.
    #[arg(long, value_name = "FILE")]
    config: Option<PathBuf>,
    /// Parquet file (`text` column) or directory of `.parquet` files.
    #[arg(long)]
    data: Option<PathBuf>,
    /// Directory containing pinned model assets.
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// Destination path for the canonical `RunPlanV1` JSON file.
    #[arg(long, value_name = "FILE")]
    out: PathBuf,
}

/// Minimal launch settings for a trainer or local group.
#[derive(Args)]
#[command(group(ArgGroup::new("mode").required(false).args(["solo", "local", "join"])))]
struct TrainArgs {
    /// Parquet file (`text` column) or directory of `.parquet` files [default: data].
    #[arg(long)]
    data: Option<PathBuf>,
    /// Directory for saved checkpoints [default: runs/olmicro].
    #[arg(long)]
    out: Option<PathBuf>,
    /// Optional JSON file overriding hyperparameters and advanced paths.
    #[arg(long, value_name = "FILE")]
    config: Option<PathBuf>,
    /// Write the verified `RunPlanV1` JSON to this file before emitting an invite.
    #[arg(long, value_name = "FILE", conflicts_with = "local")]
    write_run_plan: Option<PathBuf>,
    /// Join an existing group with an `agora4` invite or `@path`. Omit to start a new group.
    #[arg(long, value_name = "INVITE")]
    join: Option<String>,
    /// Launch N peer processes on loopback (`2..=256`).
    #[arg(long, value_name = "N")]
    local: Option<usize>,
    /// Train offline without networking.
    #[arg(long)]
    solo: bool,
    /// Enable public Iroh address discovery and relays.
    #[arg(long, conflicts_with_all = ["solo", "local"])]
    internet: bool,
    /// Receive the local launcher's bootstrap message on stdin.
    #[arg(long, conflicts_with_all = ["solo", "join", "local", "internet", "config", "out", "data", "write_run_plan"], hide = true)]
    worker: bool,
}

/// Launch settings for a CPU-only Full Observer.
#[derive(Args)]
struct ObserveArgs {
    /// Required path to the verified `RunPlanV1` JSON file for the target training run.
    #[arg(long, value_name = "FILE")]
    run_plan: PathBuf,
    /// Optional JSON file overriding Observer paths, relay, cadence, and bootstrap settings.
    #[arg(long, value_name = "FILE")]
    config: Option<PathBuf>,
    /// Join an existing group with an `agora4` invite or `@path`. Omit to start a seed group.
    #[arg(long, value_name = "INVITE")]
    join: Option<String>,
    /// Directory for periodic and graceful-shutdown checkpoints.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Enable public Iroh address discovery and default relays.
    #[arg(long)]
    internet: bool,
}

struct ResolvedTrain {
    model: ModelId,
    config: TrainingConfig,
    options: TrainOptions,
    local: Option<usize>,
}

struct ResolvedObserve {
    model: ModelId,
    config: ObserverConfig,
}

fn bounded_bytes(path: &Path, limit: usize) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    fs::File::open(path)?
        .take((limit + 1) as u64)
        .read_to_end(&mut buf)?;
    anyhow::ensure!(buf.len() <= limit, "input exceeds {limit} bytes");
    Ok(buf)
}

fn bounded_text(path: &Path, limit: usize) -> Result<String> {
    Ok(String::from_utf8(bounded_bytes(path, limit)?)?)
}

fn parse_join_invite(invite: &str) -> Result<Invite> {
    let ticket = match invite.strip_prefix('@') {
        Some(path) => bounded_text(Path::new(path), 16_384)
            .with_context(|| format!("reading invite from {path}"))?,
        None => invite.to_string(),
    };
    Invite::parse(&ticket)
}

fn split_from_file(stages: Option<u16>, cuts: Option<Vec<u32>>) -> Result<Split> {
    ensure!(
        stages.is_none() || cuts.is_none(),
        "specify at most one of pipeline_stages or pipeline_cuts"
    );
    Ok(match (stages, cuts) {
        (Some(s), None) => Split::Balanced { stages: s },
        (None, Some(c)) => Split::Cuts(c),
        (None, None) => Split::default(),
        (Some(_), Some(_)) => unreachable!(),
    })
}

impl PlanArgs {
    fn resolve(self) -> Result<(ModelId, TrainingConfig, PathBuf)> {
        let file = match &self.config {
            Some(path) => {
                let raw = bounded_text(path, 1 << 20)
                    .with_context(|| format!("reading config from {}", path.display()))?;
                serde_json::from_str::<FileConfig>(&raw)
                    .with_context(|| format!("parsing JSON config {}", path.display()))?
            }
            None => FileConfig::default(),
        };
        ensure!(
            file.role != Some(RoleConfig::Observer),
            "plan requires a trainer config, not role=observer"
        );
        let model = file.model.unwrap_or_default();
        let split = split_from_file(file.pipeline_stages, file.pipeline_cuts)?;
        let config = TrainingConfig {
            participation: Participation::Create(1),
            model_dir: self
                .model_dir
                .or(file.model_dir)
                .unwrap_or_else(|| PathBuf::from(model.default_model_dir())),
            data: self
                .data
                .or(file.data)
                .unwrap_or_else(|| PathBuf::from(DEFAULT_DATA)),
            weights: file.weights,
            split,
            out: file
                .out
                .unwrap_or_else(|| PathBuf::from(model.default_out_dir())),
            internet: false,
            relay: file.relay,
            serve_relay: file.serve_relay,
            leave_at: file.leave_at,
            steps: file.steps.unwrap_or(400),
            sync_every: file.sync_every.unwrap_or(20),
            batch: file.batch.unwrap_or(1),
            context: file.context.unwrap_or(64),
            threads: file.threads.unwrap_or(2),
            lr: file.lr.unwrap_or(0.0001),
            timeout: Duration::from_secs(file.timeout_secs.unwrap_or(600)),
            wire_precision: file.wire_precision.unwrap_or_default().into(),
            partition_seed: file.partition_seed.unwrap_or(DEFAULT_PARTITION_SEED),
            device: file.device.as_deref().unwrap_or("auto").parse()?,
            bandwidth_mbps: file.bandwidth_mbps.unwrap_or(0.),
            startup_timeout: Duration::from_secs(file.startup_timeout_secs.unwrap_or(180)),
            sentinel: SentinelConfig {
                mode: file.sentinel.unwrap_or_default(),
                ban_quorum: file
                    .ban_quorum
                    .unwrap_or_else(|| SentinelConfig::default().ban_quorum),
                ..SentinelConfig::default()
            },
        };
        Ok((model, config, self.out))
    }
}

impl TrainArgs {
    /// Loads and parses `--config` if supplied, returning defaults otherwise.
    fn load_file_config(&self) -> Result<FileConfig> {
        match &self.config {
            Some(path) => {
                let raw = bounded_text(path, 1 << 20)
                    .with_context(|| format!("reading config from {}", path.display()))?;
                serde_json::from_str(&raw)
                    .with_context(|| format!("parsing JSON config {}", path.display()))
            }
            None => Ok(FileConfig::default()),
        }
    }

    /// Converts CLI flags + optional JSON config into a validated [`TrainingConfig`].
    fn resolve(self) -> Result<ResolvedTrain> {
        let participation = self.resolve_participation()?;
        let file = self.load_file_config()?;
        ensure!(
            file.role != Some(RoleConfig::Observer),
            "config specifies role=observer; use `agora-server observe`"
        );
        let model = file.model.unwrap_or_default();
        let split = split_from_file(file.pipeline_stages, file.pipeline_cuts)?;
        if self.local.is_some() {
            ensure!(
                !self.internet && file.relay.is_none() && file.serve_relay.is_none(),
                "local mode cannot enable internet, relay, or serve_relay"
            );
        }
        let bootstrap_from_observer = file
            .bootstrap_from_observer
            .map(BootstrapJson::resolve)
            .transpose()?;
        if let Some(boot) = &bootstrap_from_observer {
            ensure!(
                matches!(participation, Participation::Join(_)) && self.local.is_none(),
                "bootstrap_from_observer is only valid with direct `train --join`"
            );
            let _ = boot;
        }
        let config = TrainingConfig {
            participation,
            model_dir: file
                .model_dir
                .unwrap_or_else(|| PathBuf::from(model.default_model_dir())),
            data: self
                .data
                .or(file.data)
                .unwrap_or_else(|| PathBuf::from(DEFAULT_DATA)),
            weights: file.weights,
            split,
            out: self
                .out
                .or(file.out)
                .unwrap_or_else(|| PathBuf::from(model.default_out_dir())),
            internet: self.internet,
            relay: file.relay,
            serve_relay: file.serve_relay,
            leave_at: file.leave_at,
            steps: file.steps.unwrap_or(400),
            sync_every: file.sync_every.unwrap_or(20),
            batch: file.batch.unwrap_or(1),
            context: file.context.unwrap_or(64),
            threads: file.threads.unwrap_or(2),
            lr: file.lr.unwrap_or(0.0001),
            timeout: Duration::from_secs(file.timeout_secs.unwrap_or(600)),
            wire_precision: file.wire_precision.unwrap_or_default().into(),
            partition_seed: file.partition_seed.unwrap_or(DEFAULT_PARTITION_SEED),
            device: file.device.as_deref().unwrap_or("auto").parse()?,
            bandwidth_mbps: file.bandwidth_mbps.unwrap_or(0.),
            startup_timeout: Duration::from_secs(file.startup_timeout_secs.unwrap_or(180)),
            sentinel: SentinelConfig {
                mode: file.sentinel.unwrap_or_default(),
                ban_quorum: file
                    .ban_quorum
                    .unwrap_or_else(|| SentinelConfig::default().ban_quorum),
                ..SentinelConfig::default()
            },
        };
        model.validate(&config)?;
        let options = TrainOptions {
            write_run_plan: self.write_run_plan,
            bootstrap_from_observer,
        };
        Ok(ResolvedTrain {
            model,
            config,
            options,
            local: self.local,
        })
    }

    /// Resolves participation for direct runs (non-launcher parent).
    fn resolve_participation(&self) -> Result<Participation> {
        if self.solo {
            Ok(Participation::Solo)
        } else if let Some(invite) = &self.join {
            Ok(Participation::Join(parse_join_invite(invite)?))
        } else if let Some(peers) = self.local {
            anyhow::ensure!((2..=256).contains(&peers), "local requires 2..=256 peers");
            Ok(Participation::Create(peers))
        } else {
            Ok(Participation::Create(1))
        }
    }
}

impl ObserveArgs {
    fn resolve(self) -> Result<ResolvedObserve> {
        let plan_bytes = bounded_bytes(&self.run_plan, 1 << 20)
            .with_context(|| format!("reading run plan from {}", self.run_plan.display()))?;
        let plan = RunPlanV1::from_json_bytes(&plan_bytes)
            .with_context(|| format!("parsing RunPlanV1 {}", self.run_plan.display()))?;
        let file = match &self.config {
            Some(path) => {
                let raw = bounded_text(path, 1 << 20)
                    .with_context(|| format!("reading observer config from {}", path.display()))?;
                serde_json::from_str::<ObserverFileConfig>(&raw)
                    .with_context(|| format!("parsing observer JSON {}", path.display()))?
            }
            None => ObserverFileConfig::default(),
        };
        ensure!(
            file.role != Some(RoleConfig::Trainer),
            "config specifies role=trainer; use `agora-server train`"
        );
        let model = file.model.unwrap_or_default();
        let participation = match &self.join {
            Some(invite) => Participation::Join(parse_join_invite(invite)?),
            None => Participation::Create(1),
        };
        let bootstrap_from_observer = file
            .bootstrap_from_observer
            .map(BootstrapJson::resolve)
            .transpose()?;
        let config = ObserverConfig {
            plan,
            model_dir: file
                .model_dir
                .unwrap_or_else(|| PathBuf::from(model.default_model_dir())),
            weights: file.weights,
            out: self
                .out
                .or(file.out)
                .unwrap_or_else(|| PathBuf::from(model.default_out_dir())),
            participation,
            internet: self.internet,
            relay: file.relay,
            serve_relay: file.serve_relay,
            sentinel: SentinelConfig {
                mode: file.sentinel.unwrap_or_default(),
                ban_quorum: file
                    .ban_quorum
                    .unwrap_or_else(|| SentinelConfig::default().ban_quorum),
                ..SentinelConfig::default()
            },
            threads: file.threads.unwrap_or(2),
            bandwidth_mbps: file.bandwidth_mbps.unwrap_or(0.0),
            startup_timeout: Duration::from_secs(file.startup_timeout_secs.unwrap_or(180)),
            bootstrap_from_observer,
            snapshot_interval: Duration::from_secs(file.snapshot_interval_secs.unwrap_or(60)),
            save_interval: file.save_interval_secs.map(Duration::from_secs),
            serve_checkpoints: file.serve_checkpoints.unwrap_or(true),
        };
        model.validate_observer(&config)?;
        Ok(ResolvedObserve { model, config })
    }
}

fn install_shutdown_signals() -> CancellationToken {
    let stop = CancellationToken::new();
    let sig_stop = stop.clone();
    tokio::spawn(async move {
        #[cfg(unix)]
        {
            let mut sigterm =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = async {
                    if let Some(s) = sigterm.as_mut() {
                        s.recv().await;
                    } else {
                        std::future::pending::<()>().await;
                    }
                } => {}
            }
        }
        #[cfg(not(unix))]
        {
            let _ = tokio::signal::ctrl_c().await;
        }
        sig_stop.cancel();
    });
    stop
}

/// Dispatches a single command. Only the binary reads arguments and writes to the terminal.
/// Signal handlers are installed ONLY for long-running commands that consume them (P0.13).
pub(super) async fn run() -> Result<()> {
    match Cli::parse() {
        Cli::Fetch { model, model_dir } => {
            let dir = model_dir.unwrap_or_else(|| PathBuf::from(model.default_model_dir()));
            model.fetch(&dir).await
        }
        Cli::Plan(args) => {
            let (model, config, out) = args.resolve()?;
            model.write_plan(&config, &out)
        }
        Cli::Train(args) => {
            if args.worker {
                return local::worker().await;
            }
            let ResolvedTrain {
                model,
                config,
                options,
                local,
            } = args.resolve()?;
            let stop = install_shutdown_signals();
            if let Some(peers) = local {
                local::launch(model, peers, config, stop).await
            } else {
                model
                    .run_with_stop(config, options, stop, output::report)
                    .await
            }
        }
        Cli::Observe(args) => {
            let ResolvedObserve { model, config } = args.resolve()?;
            let stop = install_shutdown_signals();
            model.observe(config, stop, output::report).await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agora_server::{
        core::server::descriptor::{RunInputs, build_run_identity},
        models::{olmicro::Olmicro, spec::ModelSpec},
    };

    /// Parses a training command without allocating a model or opening a socket.
    fn train(args: &[&str]) -> Result<ResolvedTrain> {
        let Cli::Train(train) = Cli::try_parse_from(
            ["agora-server", "train"]
                .into_iter()
                .chain(args.iter().copied()),
        )?
        else {
            anyhow::bail!("expected a training command")
        };
        train.resolve()
    }

    fn observe(args: &[&str]) -> Result<ResolvedObserve> {
        let Cli::Observe(obs) = Cli::try_parse_from(
            ["agora-server", "observe"]
                .into_iter()
                .chain(args.iter().copied()),
        )?
        else {
            anyhow::bail!("expected an observe command")
        };
        obs.resolve()
    }

    #[test]
    fn olmicro_defaults_and_config_overrides() -> Result<()> {
        let default = train(&["--solo"])?.config;
        assert_eq!(default.data, PathBuf::from(DEFAULT_DATA));
        assert_eq!(
            default.model_dir,
            PathBuf::from(ModelId::Olmicro.default_model_dir())
        );
        assert_eq!(
            default.out,
            PathBuf::from(ModelId::Olmicro.default_out_dir())
        );
        assert_eq!(default.wire_precision, WirePrecision::Fp24);
        assert_eq!(
            (
                default.batch,
                default.context,
                default.lr,
                default.timeout.as_secs()
            ),
            (1, 64, 0.0001, 600)
        );

        let dir = tempfile::tempdir()?;
        let cfg_path = dir.path().join("run.json");
        fs::write(
            &cfg_path,
            r#"{
                "data": "from_cfg.parquet",
                "out": "runs/from_cfg",
                "batch": 2,
                "context": 9,
                "lr": 0.00002,
                "timeout_secs": 30,
                "wire_precision": "fp32"
            }"#,
        )?;
        let cfg_str = cfg_path.to_str().unwrap();
        let custom = train(&["--solo", "--config", cfg_str, "--data", "cli.parquet"])?.config;
        assert_eq!(custom.data, PathBuf::from("cli.parquet"));
        assert_eq!(custom.out, PathBuf::from("runs/from_cfg"));
        assert_eq!(custom.wire_precision, WirePrecision::Fp32);
        assert_eq!(
            (
                custom.batch,
                custom.context,
                custom.lr,
                custom.timeout.as_secs()
            ),
            (2, 9, 0.00002, 30)
        );

        let bad_ctx = dir.path().join("bad_ctx.json");
        fs::write(&bad_ctx, r#"{"context": 65537}"#)?;
        assert!(train(&["--solo", "--config", bad_ctx.to_str().unwrap()]).is_err());

        let typo_cfg = dir.path().join("typo.json");
        fs::write(&typo_cfg, r#"{"stpes": 10}"#)?;
        assert!(train(&["--solo", "--config", typo_cfg.to_str().unwrap()]).is_err());

        // Separate `prepare` subcommand no longer exists.
        assert!(Cli::try_parse_from(["agora-server", "prepare"]).is_err());

        // Pipeline split config validation: both solo and networked multi-stage now succeed!
        let s2 = dir.path().join("s2.json");
        fs::write(&s2, r#"{"model":"olmicro","pipeline_stages":2}"#)?;
        let cfg_s2 = train(&["--solo", "--config", s2.to_str().unwrap()])?.config;
        assert_eq!(cfg_s2.split, Split::Balanced { stages: 2 });
        let net_s2 = train(&["--config", s2.to_str().unwrap()])?.config;
        assert_eq!(net_s2.split, Split::Balanced { stages: 2 });

        let cuts = dir.path().join("cuts.json");
        fs::write(&cuts, r#"{"pipeline_cuts":[5]}"#)?;
        let cfg_cuts = train(&["--solo", "--config", cuts.to_str().unwrap()])?.config;
        assert_eq!(cfg_cuts.split, Split::Cuts(vec![5]));

        let both = dir.path().join("both.json");
        fs::write(&both, r#"{"pipeline_stages":2,"pipeline_cuts":[5]}"#)?;
        assert!(train(&["--solo", "--config", both.to_str().unwrap()]).is_err());

        // Role guard mismatch is rejected.
        let obs_role = dir.path().join("obs_role.json");
        fs::write(&obs_role, r#"{"role":"observer"}"#)?;
        assert!(train(&["--solo", "--config", obs_role.to_str().unwrap()]).is_err());

        // Wildcard serve_relay without explicit public relay URL is rejected.
        let wild_relay = dir.path().join("wild_relay.json");
        fs::write(&wild_relay, r#"{"serve_relay":"0.0.0.0:3340"}"#)?;
        assert!(train(&["--config", wild_relay.to_str().unwrap()]).is_err());

        let valid_relay = dir.path().join("valid_relay.json");
        fs::write(
            &valid_relay,
            r#"{"serve_relay":"0.0.0.0:3340","relay":"https://relay.example.com/"}"#,
        )?;
        assert!(train(&["--config", valid_relay.to_str().unwrap()]).is_ok());

        // Write run plan flag resolves cleanly.
        let plan_out = dir.path().join("run_plan.json");
        let with_plan = train(&["--write-run-plan", plan_out.to_str().unwrap()])?;
        assert_eq!(with_plan.options.write_run_plan, Some(plan_out));
        Ok(())
    }

    #[test]
    fn observe_cli_validation_and_plan_binding() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base_cfg = train(&[])?.config;
        let meta = Olmicro.metadata()?;
        let inputs = RunInputs::from_training(&base_cfg)?;
        let identity = build_run_identity(
            &Olmicro,
            &base_cfg.split,
            inputs,
            [0x11; 32],
            meta.base_weights_sha256,
            base_cfg.timeout,
        )?;
        let plan_path = dir.path().join("plan.json");
        fs::write(&plan_path, identity.plan.to_json_bytes()?)?;

        let resolved = observe(&["--run-plan", plan_path.to_str().unwrap()])?;
        assert_eq!(resolved.config.plan.run_id, identity.plan.run_id);
        assert!(resolved.config.serve_checkpoints);
        assert!(matches!(
            resolved.config.participation,
            Participation::Create(1)
        ));

        // Reject role=trainer on observe.
        let bad_role = dir.path().join("bad_role.json");
        fs::write(&bad_role, r#"{"role":"trainer"}"#)?;
        assert!(
            observe(&[
                "--run-plan",
                plan_path.to_str().unwrap(),
                "--config",
                bad_role.to_str().unwrap()
            ])
            .is_err()
        );

        // Reject bootstrap_from_observer without --join.
        let peer_hex = "aa".repeat(32);
        let boot_cfg = dir.path().join("boot.json");
        fs::write(
            &boot_cfg,
            format!(r#"{{"bootstrap_from_observer":{{"peer":"{peer_hex}"}}}}"#),
        )?;
        assert!(
            observe(&[
                "--run-plan",
                plan_path.to_str().unwrap(),
                "--config",
                boot_cfg.to_str().unwrap()
            ])
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn resolved_inputs_are_bounded() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("peer.ticket");
        let id = iroh::SecretKey::generate().public();
        let ticket = |addr: &str| {
            format!(
                "agora4.{}.{}",
                blake3::hash(b"test"),
                iroh_tickets::endpoint::EndpointTicket::new(
                    iroh::EndpointAddr::new(id).with_ip_addr(addr.parse().unwrap())
                )
            )
        };
        let valid = ticket("127.0.0.1:1234");
        fs::write(&path, format!("{valid}\n"))?;
        assert!(train(&["--join", &valid]).is_ok());
        assert!(train(&["--join", &ticket("192.0.2.1:1234")]).is_err());
        assert!(train(&["--join", &" ".repeat(16_385)]).is_err());
        for n in ["1", "257"] {
            assert!(train(&["--local", n]).is_err());
        }
        for json in [
            r#"{"device":"cuda:-1"}"#,
            r#"{"bandwidth_mbps":-1}"#,
            r#"{"startup_timeout_secs":0}"#,
            &" ".repeat(1_048_577),
        ] {
            let cfg = dir.path().join("config");
            fs::write(&cfg, json)?;
            assert!(train(&["--config", cfg.to_str().unwrap()]).is_err());
        }
        let file = format!("@{}", path.display());
        let config = train(&["--join", &file])?.config;
        assert!(matches!(config.participation, Participation::Join(_)));
        dir.close()?;
        assert!(train(&["--join", &file]).is_err());
        Ok(())
    }

    #[test]
    fn training_modes_are_exclusive() -> Result<()> {
        assert!(matches!(
            train(&[])?.config.participation,
            Participation::Create(1)
        ));
        assert!(matches!(
            train(&["--solo"])?.config.participation,
            Participation::Solo
        ));
        assert!(train(&["--join", "invite"]).is_err());
        assert!(Cli::try_parse_from(["agora-server", "train", "--local", "2"]).is_ok());
        for args in [
            &["--solo", "--join", "ticket"][..],
            &["--solo", "--internet"],
            &["--local", "2", "--internet"],
            &["--local", "2", "--join", "ticket"],
        ] {
            assert!(
                Cli::try_parse_from(
                    ["agora-server", "train"]
                        .into_iter()
                        .chain(args.iter().copied())
                )
                .is_err()
                    || train(args).is_err(),
                "unexpectedly accepted {args:?}"
            );
        }
        Ok(())
    }
}
