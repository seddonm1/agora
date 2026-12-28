//! Commands, defaults, JSON config loading, and conversion from user input to library settings.
mod catalog;
mod fetch;
mod local;
mod output;

use std::{fs, io::Read, net::SocketAddr, path::Path, path::PathBuf, time::Duration};

use agora_server::{
    core::{Participation, TrainingConfig},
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

const DEFAULT_DATA: &str = "data";

/// The server's top-level commands.
#[derive(Parser)]
#[command(
    version,
    about = "Continue pretraining OLMicro with FP32 SPARTA and Iroh"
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
    /// Train a model locally or in a consensus-free Iroh cluster.
    ///
    /// Pass a `.parquet` file or a directory of `.parquet` files to `--data`;
    /// rows are streamed directly through multi-threaded tokenizers with zero
    /// disk cache.
    Train(TrainArgs),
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

/// Optional JSON configuration file for hyperparameters and advanced paths.
///
/// Every field is optional and falls back to sensible defaults. Unknown fields
/// are rejected so typos fail immediately.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct FileConfig {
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
    /// inside this node (e.g. `"0.0.0.0:3340"`).
    serve_relay: Option<SocketAddr>,
    /// SENTINEL anomaly gating mode (`"enforce"`, `"monitor"`, or `"off"`).
    sentinel: Option<SentinelMode>,
    /// Distinct non-banned peer votes required to ban a client (`0` disables bans).
    ban_quorum: Option<usize>,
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
    #[arg(long, conflicts_with_all = ["solo", "join", "local", "internet", "config", "out", "data"], hide = true)]
    worker: bool,
}

struct ResolvedTrain {
    model: ModelId,
    config: TrainingConfig,
    local: Option<usize>,
}

fn bounded_text(path: &Path, limit: usize) -> Result<String> {
    let mut buf = Vec::new();
    fs::File::open(path)?
        .take((limit + 1) as u64)
        .read_to_end(&mut buf)?;
    anyhow::ensure!(buf.len() <= limit, "input exceeds {limit} bytes");
    Ok(String::from_utf8(buf)?)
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
        let model = file.model.unwrap_or_default();
        ensure!(
            file.pipeline_stages.is_none() || file.pipeline_cuts.is_none(),
            "specify at most one of pipeline_stages or pipeline_cuts"
        );
        let split = match (file.pipeline_stages, file.pipeline_cuts) {
            (Some(stages), None) => Split::Balanced { stages },
            (None, Some(cuts)) => Split::Cuts(cuts),
            (None, None) => Split::default(),
            (Some(_), Some(_)) => unreachable!(),
        };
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
        Ok(ResolvedTrain {
            model,
            config,
            local: self.local,
        })
    }

    /// Resolves participation for direct runs (non-launcher parent).
    fn resolve_participation(&self) -> Result<Participation> {
        if self.solo {
            Ok(Participation::Solo)
        } else if let Some(invite) = &self.join {
            let ticket = match invite.strip_prefix('@') {
                Some(path) => bounded_text(Path::new(path), 16384)
                    .with_context(|| format!("reading invite from {path}"))?,
                None => invite.clone(),
            };
            Ok(Participation::Join(Invite::parse(&ticket)?))
        } else if let Some(peers) = self.local {
            anyhow::ensure!((2..=256).contains(&peers), "local requires 2..=256 peers");
            Ok(Participation::Create(peers))
        } else {
            Ok(Participation::Create(1))
        }
    }
}

/// Dispatches a single command. Only the binary reads arguments and writes to the terminal.
pub(super) async fn run() -> Result<()> {
    match Cli::parse() {
        Cli::Fetch { model, model_dir } => {
            let dir = model_dir.unwrap_or_else(|| PathBuf::from(model.default_model_dir()));
            model.fetch(&dir).await
        }
        Cli::Train(args) => {
            if args.worker {
                return local::worker().await;
            }
            let ResolvedTrain {
                model,
                config,
                local,
            } = args.resolve()?;
            if let Some(peers) = local {
                local::launch(model, peers, config).await
            } else {
                model.run(config, output::report).await
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parses a training command without allocating a model or opening a socket.
    fn train(args: &[&str]) -> Result<TrainingConfig> {
        let Cli::Train(train) = Cli::try_parse_from(
            ["agora-server", "train"]
                .into_iter()
                .chain(args.iter().copied()),
        )?
        else {
            anyhow::bail!("expected a training command")
        };
        Ok(train.resolve()?.config)
    }

    /// Checks defaults, JSON config overrides, and CLI precedence.
    ///
    /// Scenario: Parse default training, load a JSON config overriding optimizer
    /// settings, override `--data`/`--out` on the CLI, and reject unknown keys or
    /// out-of-range context lengths.
    ///
    /// Guarantees: Defaults match OLMicro pretraining, CLI `--data`/`--out` take
    /// precedence over JSON config, and invalid fields fail before model loading.
    #[test]
    fn olmicro_defaults_and_config_overrides() -> Result<()> {
        let default = train(&["--solo"])?;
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
        let custom = train(&["--solo", "--config", cfg_str, "--data", "cli.parquet"])?;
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

        // Pipeline split config validation: solo multi-stage works; simultaneous fields
        // and networked multi-stage (until Slice 2C) are rejected.
        let s2 = dir.path().join("s2.json");
        fs::write(&s2, r#"{"model":"olmicro","pipeline_stages":2}"#)?;
        let cfg_s2 = train(&["--solo", "--config", s2.to_str().unwrap()])?;
        assert_eq!(cfg_s2.split, Split::Balanced { stages: 2 });
        assert!(train(&["--config", s2.to_str().unwrap()]).is_err());

        let cuts = dir.path().join("cuts.json");
        fs::write(&cuts, r#"{"pipeline_cuts":[5]}"#)?;
        let cfg_cuts = train(&["--solo", "--config", cuts.to_str().unwrap()])?;
        assert_eq!(cfg_cuts.split, Split::Cuts(vec![5]));

        let both = dir.path().join("both.json");
        fs::write(&both, r#"{"pipeline_stages":2,"pipeline_cuts":[5]}"#)?;
        assert!(train(&["--solo", "--config", both.to_str().unwrap()]).is_err());
        Ok(())
    }

    /// Checks how the CLI turns an invite file into a library setting.
    ///
    /// Scenario: Join with a newline-terminated file, then repeat after removing it.
    ///
    /// Guarantees: The trainer receives just the ticket. A missing file fails before
    /// model loading and cannot silently start a new group.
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
        let config = train(&["--join", &file])?;
        assert!(matches!(config.participation, Participation::Join(_)));
        dir.close()?;
        assert!(train(&["--join", &file]).is_err());
        Ok(())
    }

    /// Checks membership choices before starting the training loop.
    ///
    /// Scenario: Omit mode flags to create a group, choose solo/join/local, and
    /// combine incompatible modes.
    ///
    /// Guarantees: Omitting mode flags starts a new group immediately, incompatible
    /// modes are rejected, and local runs stay on loopback.
    #[test]
    fn training_modes_are_exclusive() -> Result<()> {
        assert!(matches!(
            train(&[])?.participation,
            Participation::Create(1)
        ));
        assert!(matches!(
            train(&["--solo"])?.participation,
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
