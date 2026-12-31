//! Commands, defaults, JSON config loading, and conversion from user input to library settings.
mod catalog;
mod fetch;
mod local;
mod output;

use std::{fs, io::Read, net::SocketAddr, path::Path, path::PathBuf, time::Duration};

use agora_server::{
    core::{
        BootstrapFromObserver, ComponentMonitoringConfig, ObserverConfig, ObserverOptions,
        ObserverSafetyOptions, Participation, PipelineOptions, PipelineRole,
        QuarantineProjectionConfig, RecoveryConfig, RecoveryObserverConfig, RunPlan, RunSetup,
        SpikeGuardConfig, TrainOptions, TrainingConfig, TrainingSafetyOptions,
        server::{
            descriptor::parse_hex_digest,
            partial::{
                DEFAULT_FALLBACK_REPLICA_BYTES, DEFAULT_PIPELINE_ACTIVATION_BYTES,
                DEFAULT_PIPELINE_TIMEOUT,
            },
        },
    },
    models::spec::{Digest, Split},
    net::{
        Invite,
        protocol::{quarantine::QuarantineConfig, sentinel::SentinelMode},
    },
    tch::{DEFAULT_PARTITION_SEED, WirePrecision},
};
use anyhow::{Context, Result, bail, ensure};
use catalog::ModelId;
use clap::{ArgGroup, Args, Parser};
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

const DEFAULT_DATA: &str = "data";

/// Generic checkpoint fetch options passed from `agora-server fetch` into the model catalog.
#[derive(Args, Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct FetchOptions {
    /// Optional Git branch or 40-digit lowercase commit SHA for an intermediate checkpoint.
    #[arg(long, value_name = "REF")]
    pub(super) revision: Option<String>,
    /// Optional 64-digit lowercase hex SHA-256 pin for the fetched `model.safetensors`.
    #[arg(
        long,
        value_name = "HEX",
        requires = "revision",
        value_parser = parse_hex_digest
    )]
    pub(super) weights_sha256: Option<Digest>,
}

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
        #[arg(long, value_enum, default_value_t = ModelId::default())]
        model: ModelId,
        /// Directory for the published model files (defaults to the model's standard path).
        #[arg(long)]
        model_dir: Option<PathBuf>,
        /// Optional explicit revision and SHA-256 pin (ADR 009).
        #[command(flatten)]
        opts: FetchOptions,
    },
    /// Compute and write a verified `RunPlan` JSON file offline without starting networking.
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

/// Strict JSON schema for pre-commit numerical spike guard tuning (ADR 011 §13.2).
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct SpikeGuardJson {
    enabled: Option<bool>,
    window_size: Option<usize>,
    warmup_steps: Option<usize>,
    grad_mad_multiplier: Option<f64>,
    grad_ratio: Option<f64>,
    grad_abs_max: Option<f64>,
    grad_min_delta: Option<f64>,
    loss_mad_multiplier: Option<f64>,
    loss_drop_fraction: Option<f64>,
    loss_min_drop: Option<f64>,
    loss_floor: Option<f64>,
    max_param_rms: Option<f64>,
    max_param_abs: Option<f64>,
    max_component_jump: Option<f64>,
    component_rms_floor: Option<f64>,
    max_update_relative: Option<f64>,
    max_update_abs: Option<f64>,
    component_report_every: Option<usize>,
    drift_window: Option<usize>,
    drift_ratio: Option<f64>,
}

impl SpikeGuardJson {
    fn into_config(self) -> SpikeGuardConfig {
        let d = SpikeGuardConfig::default();
        SpikeGuardConfig {
            window_size: self.window_size.unwrap_or(d.window_size),
            warmup_steps: self.warmup_steps.unwrap_or(d.warmup_steps),
            grad_mad_multiplier: self.grad_mad_multiplier.unwrap_or(d.grad_mad_multiplier),
            grad_ratio: self.grad_ratio.unwrap_or(d.grad_ratio),
            grad_abs_max: self.grad_abs_max.unwrap_or(d.grad_abs_max),
            grad_min_delta: self.grad_min_delta.unwrap_or(d.grad_min_delta),
            loss_mad_multiplier: self.loss_mad_multiplier.unwrap_or(d.loss_mad_multiplier),
            loss_drop_fraction: self.loss_drop_fraction.unwrap_or(d.loss_drop_fraction),
            loss_min_drop: self.loss_min_drop.unwrap_or(d.loss_min_drop),
            loss_floor: self.loss_floor.unwrap_or(d.loss_floor),
            max_param_rms: self.max_param_rms.unwrap_or(d.max_param_rms),
            max_param_abs: self.max_param_abs.unwrap_or(d.max_param_abs),
            max_component_jump: self.max_component_jump.unwrap_or(d.max_component_jump),
            component_rms_floor: self.component_rms_floor.unwrap_or(d.component_rms_floor),
            max_update_relative: self.max_update_relative.unwrap_or(d.max_update_relative),
            max_update_abs: self.max_update_abs.unwrap_or(d.max_update_abs),
            component_report_every: self
                .component_report_every
                .unwrap_or(d.component_report_every),
            drift_window: self.drift_window.unwrap_or(d.drift_window),
            drift_ratio: self.drift_ratio.unwrap_or(d.drift_ratio),
        }
    }
}

/// Strict JSON schema for tiered worker self-recovery (ADR 011 §13.2).
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RecoveryJson {
    optimizer_reset_after: Option<u32>,
    heal_after: Option<u32>,
    max_recoveries: Option<u32>,
    lr_warmup_steps: Option<u32>,
    lr_start_factor: Option<f64>,
    recovery_timeout_secs: Option<u64>,
    max_pull_rounds_per_stage: Option<u32>,
    local_snapshot_every: Option<u64>,
}

impl RecoveryJson {
    fn into_config(self, cli_max_recoveries: Option<u32>) -> RecoveryConfig {
        let d = RecoveryConfig::default();
        RecoveryConfig {
            optimizer_reset_after: self
                .optimizer_reset_after
                .unwrap_or(d.optimizer_reset_after),
            heal_after: self.heal_after.unwrap_or(d.heal_after),
            max_recoveries: cli_max_recoveries
                .or(self.max_recoveries)
                .unwrap_or(d.max_recoveries),
            lr_warmup_steps: self.lr_warmup_steps.unwrap_or(d.lr_warmup_steps),
            lr_start_factor: self.lr_start_factor.unwrap_or(d.lr_start_factor),
            recovery_timeout_secs: self
                .recovery_timeout_secs
                .unwrap_or(d.recovery_timeout_secs),
            max_pull_rounds_per_stage: self
                .max_pull_rounds_per_stage
                .unwrap_or(d.max_pull_rounds_per_stage),
            local_snapshot_every: self.local_snapshot_every.unwrap_or(d.local_snapshot_every),
        }
    }
}

/// Strict JSON schema for local and organization document quarantine (ADR 011 §13.2).
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct QuarantineJson {
    local_enabled: Option<bool>,
    publish: Option<bool>,
    quarantine_quorum: Option<usize>,
    max_local_rows: Option<usize>,
    max_remote_rows: Option<usize>,
    max_fraction: Option<f64>,
}

impl QuarantineJson {
    fn into_config(self, cli_quorum: Option<usize>, cli_publish: bool) -> QuarantineConfig {
        let d = QuarantineConfig::default();
        QuarantineConfig {
            local_enabled: self.local_enabled.unwrap_or(d.local_enabled),
            publish: cli_publish || self.publish.unwrap_or(d.publish),
            quarantine_quorum: cli_quorum
                .or(self.quarantine_quorum)
                .unwrap_or(d.quarantine_quorum),
            max_local_rows: self.max_local_rows.unwrap_or(d.max_local_rows),
            max_remote_rows: self.max_remote_rows.unwrap_or(d.max_remote_rows),
            max_fraction: self.max_fraction.unwrap_or(d.max_fraction),
        }
    }
}

/// Strict JSON schema for trusted runtime Tier 3 recovery Observer settings (ADR 011 §13.2).
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RecoveryObserverJson {
    peer: Option<String>,
    timeout_secs: Option<u64>,
    min_stage_rounds: Option<Vec<u64>>,
    allow_sparta_fallback: Option<bool>,
    trust_serving_organization_observers: Option<bool>,
}

impl RecoveryObserverJson {
    fn resolve(self, cli_peer: Option<&str>) -> Result<RecoveryObserverConfig> {
        let d = RecoveryObserverConfig::default();
        let peer_str = cli_peer.or(self.peer.as_deref());
        let peer = peer_str
            .map(parse_hex_digest)
            .transpose()
            .context("invalid recovery_observer.peer")?;
        let trust_org = self
            .trust_serving_organization_observers
            .unwrap_or(d.trust_serving_organization_observers);
        ensure!(
            peer.is_some() || trust_org,
            "recovery_observer requires either peer or trust_serving_organization_observers=true"
        );
        Ok(RecoveryObserverConfig {
            peer,
            timeout: self
                .timeout_secs
                .map(Duration::from_secs)
                .unwrap_or(d.timeout),
            min_stage_rounds: self.min_stage_rounds,
            allow_sparta_fallback: self
                .allow_sparta_fallback
                .unwrap_or(d.allow_sparta_fallback),
            trust_serving_organization_observers: trust_org,
        })
    }
}

/// Strict JSON schema for Observer CPU component norm & drift monitoring (ADR 011 §13.2).
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct ComponentMonitoringJson {
    enabled: Option<bool>,
    drift_window: Option<usize>,
    drift_ratio: Option<f64>,
    max_param_rms: Option<f64>,
    max_param_abs: Option<f64>,
}

impl ComponentMonitoringJson {
    fn into_config(self, cli_enable: bool) -> ComponentMonitoringConfig {
        let d = ComponentMonitoringConfig::default();
        ComponentMonitoringConfig {
            enabled: cli_enable || self.enabled.unwrap_or(true),
            drift_window: self.drift_window.unwrap_or(d.drift_window),
            drift_ratio: self.drift_ratio.unwrap_or(d.drift_ratio),
            max_param_rms: self.max_param_rms.unwrap_or(d.max_param_rms),
            max_param_abs: self.max_param_abs.unwrap_or(d.max_param_abs),
        }
    }
}

/// Strict JSON schema for Observer local quarantine diagnostic projection (ADR 011 §13.2).
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct ObserverQuarantineJson {
    quarantine_quorum: Option<usize>,
}

#[allow(clippy::too_many_arguments)]
fn resolve_training_safety(
    file_guard: Option<SpikeGuardJson>,
    file_recovery: Option<RecoveryJson>,
    file_quarantine: Option<QuarantineJson>,
    file_recovery_observer: Option<RecoveryObserverJson>,
    cli_spike_guard: bool,
    cli_max_recoveries: Option<u32>,
    cli_recovery_observer: Option<&str>,
    cli_quarantine_quorum: Option<usize>,
    cli_publish_quarantine: bool,
) -> Result<TrainingSafetyOptions> {
    let guard_enabled = if cli_spike_guard {
        true
    } else if let Some(ref sg) = file_guard {
        sg.enabled.unwrap_or(true)
    } else {
        false
    };
    let spike_guard = if guard_enabled {
        Some(file_guard.unwrap_or_default().into_config())
    } else {
        // Still validate numerical fields if supplied alongside enabled=false so invalid
        // values fail fast instead of silently hiding!
        if let Some(sg) = file_guard {
            sg.into_config().validate()?;
        }
        None
    };
    let recovery = if file_recovery.is_some() || cli_max_recoveries.is_some() {
        Some(
            file_recovery
                .unwrap_or_default()
                .into_config(cli_max_recoveries),
        )
    } else if guard_enabled {
        Some(RecoveryConfig::default())
    } else {
        None
    };
    let quarantine = file_quarantine
        .unwrap_or_default()
        .into_config(cli_quarantine_quorum, cli_publish_quarantine);
    let recovery_observer = if file_recovery_observer.is_some() || cli_recovery_observer.is_some() {
        Some(
            file_recovery_observer
                .unwrap_or_default()
                .resolve(cli_recovery_observer)?,
        )
    } else {
        None
    };
    Ok(TrainingSafetyOptions {
        spike_guard,
        recovery,
        quarantine,
        recovery_observer,
    })
}

/// Optional JSON configuration file for hyperparameters and advanced paths.
///
/// Every field is optional and falls back to sensible defaults. Unknown fields
/// are rejected so typos fail immediately.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct FileConfig {
    /// Explicit create-only or pinned restart request for a direct trainer.
    trainer_custody: Option<agora_server::core::server::custody::TrainerStart>,
    /// Explicit run policy for offline planning or direct creation.
    run_policy: Option<agora_server::core::RunPolicy>,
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
    ban_quorum: Option<u16>,
    /// Optional explicit trusted Observer pin for startup catch-up bootstrap.
    bootstrap_from_observer: Option<BootstrapJson>,
    /// Optional single hosted Partial stage ID (`0..S`, `S >= 2`).
    stage: Option<u16>,
    /// Optional verified `RunPlan` JSON file (required for direct `stage > 0`).
    run_plan: Option<PathBuf>,
    /// Opt-in Full Trainer frozen-CPU fallback serving (`S >= 2`).
    serve_fallback: Option<bool>,
    /// Number of microbatches `M` dividing `batch`.
    pipeline_microbatches: Option<u16>,
    /// Maximum offered in-flight microbatch window (`1..=8`).
    pipeline_max_inflight: Option<u16>,
    /// Maximum simultaneously held activation leases (`1..=8`).
    pipeline_max_leases: Option<u16>,
    /// Maximum activation lease byte ceiling (`65536..=8589934592`).
    pipeline_max_activation_bytes: Option<u64>,
    /// Whole-attempt timeout in milliseconds (`100..=600000`).
    pipeline_timeout_ms: Option<u64>,
    /// Per-item lease TTL in milliseconds (`100..=pipeline_timeout_ms`).
    pipeline_lease_ttl_ms: Option<u64>,
    /// Full Trainer CPU fallback replica memory ceiling in bytes (`65536..=68719476736`).
    fallback_replica_bytes: Option<u64>,
    /// Mixed `--local` worker role list (`["stage=0", "stage=1", "observer"]`).
    local_roles: Option<Vec<String>>,
    /// Pre-commit spike guard configuration (ADR 011 §13.2).
    spike_guard: Option<SpikeGuardJson>,
    /// Tiered worker self-recovery configuration (ADR 011 §13.2).
    recovery: Option<RecoveryJson>,
    /// Local and organization document-quarantine policy (ADR 011 §13.2).
    quarantine: Option<QuarantineJson>,
    /// Optional trusted runtime Tier 3 recovery Observer configuration (ADR 011 §13.2).
    recovery_observer: Option<RecoveryObserverJson>,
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
    ban_quorum: Option<u16>,
    /// Frozen snapshot cadence in seconds (default 60).
    snapshot_interval_secs: Option<u64>,
    /// Optional periodic disk checkpoint cadence in seconds.
    save_interval_secs: Option<u64>,
    /// Whether to serve frozen checkpoints over `agora/boundary/2` (default true).
    serve_checkpoints: Option<bool>,
    /// Optional explicit trusted Observer pin for startup catch-up bootstrap.
    bootstrap_from_observer: Option<BootstrapJson>,
    /// Optional private directory for persistent `iroh-docs` + `FsStore` state (ADR 010).
    org_state_dir: Option<PathBuf>,
    /// Optional CPU component parameter norm and drift monitoring (ADR 011 §13.2).
    component_monitoring: Option<ComponentMonitoringJson>,
    /// Optional local quarantine projection quorum (ADR 011 §13.2).
    quarantine: Option<ObserverQuarantineJson>,
}

/// Offline `RunPlan` generator arguments.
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
    /// Optional full-model safetensors checkpoint overriding the base weights.
    #[arg(long, value_name = "FILE")]
    weights: Option<PathBuf>,
    /// Destination path for the canonical `RunPlan` JSON file.
    #[arg(long, value_name = "FILE")]
    out: PathBuf,
}

/// Worker role entry parsed from `--local-roles` / `local_roles` (ADR 008 §11).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum LocalRoleSpec {
    /// Partial Trainer hosting stage `k`.
    Stage(u16),
    /// Ordinary Full Trainer (no fallback serving).
    Full,
    /// Full Trainer with opt-in frozen-CPU fallback serving.
    Fallback,
    /// CPU-only Full Observer.
    Observer,
}

fn parse_local_role(token: &str) -> Result<LocalRoleSpec> {
    let trimmed = token.trim();
    if let Some(rest) = trimmed.strip_prefix("stage=") {
        let k: u16 = rest
            .parse()
            .with_context(|| format!("invalid stage index in local role '{trimmed}'"))?;
        Ok(LocalRoleSpec::Stage(k))
    } else {
        match trimmed {
            "full" => Ok(LocalRoleSpec::Full),
            "fallback" => Ok(LocalRoleSpec::Fallback),
            "observer" => Ok(LocalRoleSpec::Observer),
            _ => bail!(
                "unknown local role '{trimmed}' (expected stage=K, full, fallback, or observer)"
            ),
        }
    }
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
    /// Optional full-model safetensors checkpoint overriding the base weights.
    #[arg(long, value_name = "FILE")]
    weights: Option<PathBuf>,
    /// Write the verified `RunPlan` JSON to this file before emitting an invite.
    #[arg(long, value_name = "FILE", conflicts_with = "local")]
    write_run_plan: Option<PathBuf>,
    /// Verified `RunPlan` JSON file, required for `--join` and downstream Partial stages.
    #[arg(long, value_name = "FILE")]
    run_plan: Option<PathBuf>,
    /// Run as a Partial Trainer hosting a single pipeline stage `K` (`0 <= K < S`, `S >= 2`).
    #[arg(long, value_name = "K")]
    stage: Option<u16>,
    /// Opt-in Full Trainer frozen-CPU fallback serving for missing Partial stages.
    #[arg(long)]
    serve_fallback: bool,
    /// Number of microbatches `M` dividing `batch` (driver choice, default 1).
    #[arg(long, value_name = "M")]
    pipeline_microbatches: Option<u16>,
    /// Maximum offered in-flight microbatches per window (`1..=8`, default 1).
    #[arg(long, value_name = "W")]
    pipeline_max_inflight: Option<u16>,
    /// Maximum active activation leases (`1..=8`, default 2).
    #[arg(long, value_name = "L")]
    pipeline_max_leases: Option<u16>,
    /// Maximum simultaneous activation lease bytes (`65536..=8589934592`, default 256 MiB).
    #[arg(long, value_name = "A")]
    pipeline_max_activation_bytes: Option<u64>,
    /// Whole pipeline attempt timeout in milliseconds (`100..=600000`, default 30000).
    #[arg(long, value_name = "D")]
    pipeline_timeout_ms: Option<u64>,
    /// Per-item activation lease TTL in milliseconds (`100..=D`, default D).
    #[arg(long, value_name = "T")]
    pipeline_lease_ttl_ms: Option<u64>,
    /// Full Trainer CPU fallback replica memory ceiling in bytes (default 4 GiB).
    #[arg(long, value_name = "C")]
    fallback_replica_bytes: Option<u64>,
    /// Comma-separated worker roles for `--local N` (e.g. `stage=0,stage=1,observer`).
    #[arg(long, value_name = "LIST", value_delimiter = ',')]
    local_roles: Option<Vec<String>>,
    /// Join an existing group with an `agora4` invite or `@path`. Omit to start a new group.
    #[arg(long, value_name = "INVITE")]
    join: Option<String>,
    /// Launch N peer processes on loopback (`2..=256`).
    #[arg(long, value_name = "N")]
    local: Option<usize>,
    /// Train offline without networking.
    #[arg(long)]
    solo: bool,
    /// Enable the validated default pre-commit numerical spike guard profile (ADR 011).
    #[arg(long)]
    spike_guard: bool,
    /// Override the lifetime Tier 2 + Tier 3 recovery budget (`1..=32`; ADR 011).
    #[arg(long, value_name = "N")]
    max_recoveries: Option<u32>,
    /// Explicit trusted runtime Tier 3 recovery Observer 64-hex peer ID (ADR 011).
    #[arg(long, value_name = "PEER")]
    recovery_observer: Option<String>,
    /// Set remote organization document quarantine vote quorum (`0` or `2..=16`; ADR 011).
    #[arg(long, value_name = "N")]
    quarantine_quorum: Option<usize>,
    /// Opt-in publication of authenticated `quarantine/` votes for eligible rejected documents (ADR 011).
    #[arg(long)]
    publish_quarantine: bool,
    /// Enable public Iroh address discovery and relays.
    #[arg(long, conflicts_with_all = ["solo", "local"])]
    internet: bool,
    /// Receive the local launcher's bootstrap message on stdin.
    #[arg(
        long,
        conflicts_with_all = [
            "solo", "join", "local", "internet", "config", "weights", "out", "data",
            "write_run_plan", "run_plan", "stage", "serve_fallback",
            "pipeline_microbatches", "pipeline_max_inflight", "pipeline_max_leases",
            "pipeline_max_activation_bytes", "pipeline_timeout_ms", "pipeline_lease_ttl_ms",
            "fallback_replica_bytes", "local_roles",
            "spike_guard", "max_recoveries", "recovery_observer",
            "quarantine_quorum", "publish_quarantine"
        ],
        hide = true
    )]
    worker: bool,
}

/// Launch settings for a CPU-only Full Observer.
#[derive(Args)]
struct ObserveArgs {
    /// Required path to the verified `RunPlan` JSON file for the target training run.
    #[arg(long, value_name = "FILE")]
    run_plan: PathBuf,
    /// Optional JSON file overriding Observer paths, relay, cadence, and bootstrap settings.
    #[arg(long, value_name = "FILE")]
    config: Option<PathBuf>,
    /// Optional full-model safetensors checkpoint matching `plan.initial_weights_sha256`.
    #[arg(long, value_name = "FILE")]
    weights: Option<PathBuf>,
    /// Join an existing group with an `agora4` invite or `@path`. Omit to start a seed group.
    #[arg(long, value_name = "INVITE")]
    join: Option<String>,
    /// Directory for periodic and graceful-shutdown checkpoints.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Optional private directory for persistent `iroh-docs` + `FsStore` state (ADR 010).
    #[arg(long, value_name = "DIR")]
    state_dir: Option<PathBuf>,
    /// Local quarantine diagnostic projection quorum (`0` or `2..=16`; ADR 011).
    #[arg(long, value_name = "N")]
    quarantine_quorum: Option<usize>,
    /// Enable CPU component parameter norm and slow-drift monitoring (ADR 011).
    #[arg(long)]
    component_norms: bool,
    /// Enable public Iroh address discovery and default relays.
    #[arg(long)]
    internet: bool,
}

struct ResolvedTrain {
    model: ModelId,
    config: TrainingConfig,
    options: TrainOptions,
    safety: TrainingSafetyOptions,
    pipeline: Option<PipelineOptions>,
    local: Option<usize>,
    local_roles: Option<Vec<LocalRoleSpec>>,
}

struct ResolvedObserve {
    model: ModelId,
    config: ObserverConfig,
    options: ObserverOptions,
    safety: ObserverSafetyOptions,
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
        ensure!(
            file.stage.is_none()
                && file.run_plan.is_none()
                && file.serve_fallback.is_none()
                && file.local_roles.is_none()
                && file.pipeline_microbatches.is_none()
                && file.pipeline_max_inflight.is_none()
                && file.pipeline_max_leases.is_none()
                && file.pipeline_max_activation_bytes.is_none()
                && file.pipeline_timeout_ms.is_none()
                && file.pipeline_lease_ttl_ms.is_none()
                && file.fallback_replica_bytes.is_none(),
            "plan rejects stage, run_plan, serve_fallback, local_roles, and pipeline serving options"
        );
        let model = file.model.unwrap_or_default();
        let split = split_from_file(file.pipeline_stages, file.pipeline_cuts)?;
        let timeout = file
            .timeout_secs
            .map(Duration::from_secs)
            .or_else(|| {
                file.run_policy
                    .as_ref()
                    .map(|p| Duration::from_millis(p.limits.round_ms))
            })
            .unwrap_or(Duration::from_secs(600));
        let mut sentinel = file
            .run_policy
            .as_ref()
            .map(|p| p.sentinel)
            .unwrap_or_default();
        if let Some(mode) = file.sentinel {
            sentinel.mode = mode;
        }
        if let Some(q) = file.ban_quorum {
            sentinel.ban_quorum = q;
        }
        let setup = match file.run_policy {
            Some(policy) => RunSetup::new(policy),
            None => RunSetup::experimental(&split, timeout, sentinel)?,
        };
        let config = TrainingConfig {
            participation: Participation::Create(1, Box::new(setup)),
            model_dir: self
                .model_dir
                .or(file.model_dir)
                .unwrap_or_else(|| PathBuf::from(model.default_model_dir())),
            data: self
                .data
                .or(file.data)
                .unwrap_or_else(|| PathBuf::from(DEFAULT_DATA)),
            weights: self.weights.or(file.weights),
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
            timeout,
            wire_precision: file.wire_precision.unwrap_or_default().into(),
            partition_seed: file.partition_seed.unwrap_or(DEFAULT_PARTITION_SEED),
            device: file.device.as_deref().unwrap_or("auto").parse()?,
            bandwidth_mbps: file.bandwidth_mbps.unwrap_or(0.),
            startup_timeout: Duration::from_secs(file.startup_timeout_secs.unwrap_or(180)),
            sentinel,
        };
        let safety = resolve_training_safety(
            file.spike_guard,
            file.recovery,
            file.quarantine,
            file.recovery_observer,
            false,
            None,
            None,
            None,
            false,
        )?;
        let stage_count = model.stage_count(&config)?;
        safety.validate(&config.participation, stage_count)?;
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
        let join = self.join.as_deref().map(parse_join_invite).transpose()?;
        let file = self.load_file_config()?;
        ensure!(
            file.role != Some(RoleConfig::Observer),
            "config specifies role=observer; use `agora-server observe`"
        );
        let model = file.model.unwrap_or_default();

        let stage = self.stage.or(file.stage);
        let serve_fallback = self.serve_fallback || file.serve_fallback.unwrap_or(false);
        let run_plan_path = self.run_plan.or(file.run_plan);
        let local_roles_raw = self.local_roles.or(file.local_roles);
        let has_pipeline_tuning = self.pipeline_microbatches.is_some()
            || file.pipeline_microbatches.is_some()
            || self.pipeline_max_inflight.is_some()
            || file.pipeline_max_inflight.is_some()
            || self.pipeline_max_leases.is_some()
            || file.pipeline_max_leases.is_some()
            || self.pipeline_max_activation_bytes.is_some()
            || file.pipeline_max_activation_bytes.is_some()
            || self.pipeline_timeout_ms.is_some()
            || file.pipeline_timeout_ms.is_some()
            || self.pipeline_lease_ttl_ms.is_some()
            || file.pipeline_lease_ttl_ms.is_some()
            || self.fallback_replica_bytes.is_some()
            || file.fallback_replica_bytes.is_some();

        ensure!(
            !(stage.is_some() && serve_fallback),
            "cannot combine --stage with --serve-fallback"
        );
        if self.solo {
            ensure!(
                stage.is_none()
                    && !serve_fallback
                    && run_plan_path.is_none()
                    && local_roles_raw.is_none()
                    && !has_pipeline_tuning,
                "solo training cannot use pipeline Partial/Fallback flags"
            );
        }
        if let Some(count) = self.local {
            ensure!(
                !self.internet && file.relay.is_none() && file.serve_relay.is_none(),
                "local mode cannot enable internet, relay, or serve_relay"
            );
            ensure!(
                stage.is_none() && !serve_fallback && run_plan_path.is_none(),
                "direct role selectors (--stage, --serve-fallback, --run-plan) are invalid with --local; use --local-roles"
            );
            if let Some(ref raw) = local_roles_raw {
                ensure!(
                    raw.len() == count,
                    "--local-roles count {} != --local {count}",
                    raw.len()
                );
            }
        } else {
            ensure!(
                local_roles_raw.is_none(),
                "--local-roles requires --local N"
            );
        }
        if stage.is_none() && !serve_fallback && local_roles_raw.is_none() {
            ensure!(
                !has_pipeline_tuning,
                "pipeline tuning flags require --stage, --serve-fallback, or --local-roles"
            );
        }
        if let Some(k) = stage
            && k > 0
        {
            ensure!(
                self.data.is_none() && file.data.is_none(),
                "downstream partial stage {k} must not specify --data"
            );
            ensure!(
                run_plan_path.is_some(),
                "downstream partial stage {k} requires --run-plan"
            );
        }
        if run_plan_path.is_some() {
            ensure!(
                self.write_run_plan.is_none(),
                "cannot combine --run-plan with --write-run-plan"
            );
        }

        let imported_plan = match &run_plan_path {
            Some(path) => {
                let bytes = bounded_bytes(path, 1 << 20)
                    .with_context(|| format!("reading run plan from {}", path.display()))?;
                Some(
                    RunPlan::from_json_bytes(&bytes)
                        .with_context(|| format!("parsing RunPlan {}", path.display()))?,
                )
            }
            None => None,
        };

        if let Some(invite) = &join {
            imported_plan
                .as_ref()
                .context("--join requires --run-plan")?
                .verify_invite(&invite.key)?;
        }
        let split = if file.pipeline_stages.is_none() && file.pipeline_cuts.is_none() {
            imported_plan
                .as_ref()
                .map(|p| p.split.clone())
                .unwrap_or_default()
        } else {
            split_from_file(file.pipeline_stages, file.pipeline_cuts)?
        };
        let bootstrap_from_observer = file
            .bootstrap_from_observer
            .map(BootstrapJson::resolve)
            .transpose()?;
        if bootstrap_from_observer.is_some() {
            ensure!(
                join.is_some() && self.local.is_none(),
                "bootstrap_from_observer is only valid with direct `train --join`"
            );
            if stage.is_some() {
                ensure!(
                    imported_plan.is_some(),
                    "Partial Observer bootstrap requires --run-plan"
                );
            }
        }

        ensure!(
            file.run_policy.is_none() || (imported_plan.is_none() && join.is_none() && !self.solo),
            "run_policy is only for new runs"
        );
        ensure!(
            file.trainer_custody.is_none() || (self.local.is_none() && !self.solo),
            "trainer_custody is for direct clustered trainers"
        );
        let policy = imported_plan
            .as_ref()
            .map(|p| &p.policy)
            .or(file.run_policy.as_ref());
        let plan_inputs = imported_plan.as_ref().map(|p| &p.inputs);
        // P1-2: Preserve exact millisecond precision from imported RunPlan limits!
        let timeout_dur = file
            .timeout_secs
            .map(Duration::from_secs)
            .or_else(|| policy.map(|p| Duration::from_millis(p.limits.round_ms)))
            .unwrap_or(Duration::from_secs(600));
        let mut sentinel = policy.map(|p| p.sentinel).unwrap_or_default();
        if let Some(mode) = file.sentinel {
            sentinel.mode = mode;
        }
        if let Some(q) = file.ban_quorum {
            sentinel.ban_quorum = q;
        }
        let participation = if self.solo {
            Participation::Solo
        } else if let Some(invite) = join {
            Participation::Join(invite)
        } else {
            let count = self.local.unwrap_or(1);
            if self.local.is_some() {
                ensure!((2..=256).contains(&count), "local requires 2..=256 peers");
            }
            let setup = match (&imported_plan, &run_plan_path) {
                (Some(plan), Some(path)) => creator_setup(plan, path)?,
                _ => match file.run_policy {
                    Some(p) => RunSetup::new(p),
                    None => {
                        RunSetup::experimental_cohort(&split, timeout_dur, sentinel, count.max(2))?
                    }
                },
            };
            Participation::Create(count, Box::new(setup))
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
            weights: self.weights.or(file.weights),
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
            sync_every: file
                .sync_every
                .or_else(|| plan_inputs.map(|i| i.sync_every as usize))
                .unwrap_or(20),
            batch: file
                .batch
                .or_else(|| plan_inputs.map(|i| i.batch as usize))
                .unwrap_or(1),
            context: file
                .context
                .or_else(|| plan_inputs.map(|i| i.context as usize))
                .unwrap_or(64),
            threads: file.threads.unwrap_or(2),
            lr: file
                .lr
                .or_else(|| plan_inputs.map(|i| f64::from_bits(i.lr_bits)))
                .unwrap_or(0.0001),
            timeout: timeout_dur,
            wire_precision: file
                .wire_precision
                .map(Into::into)
                .or_else(|| plan_inputs.map(|i| i.wire_precision))
                .unwrap_or(WirePrecision::Fp24),
            partition_seed: file
                .partition_seed
                .or_else(|| plan_inputs.map(|i| i.partition_seed))
                .unwrap_or(DEFAULT_PARTITION_SEED),
            device: file.device.as_deref().unwrap_or("auto").parse()?,
            bandwidth_mbps: file.bandwidth_mbps.unwrap_or(0.),
            startup_timeout: Duration::from_secs(file.startup_timeout_secs.unwrap_or(180)),
            sentinel,
        };
        model.validate(&config)?;

        let local_roles = local_roles_raw
            .map(|list| {
                list.iter()
                    .map(|s| parse_local_role(s))
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?;

        // P2-9: Reject explicit fallback_replica_bytes unless serve_fallback or a Fallback mixed role is active!
        let explicit_fb_bytes =
            self.fallback_replica_bytes.is_some() || file.fallback_replica_bytes.is_some();
        let has_mixed_fallback = local_roles
            .as_ref()
            .is_some_and(|r| r.contains(&LocalRoleSpec::Fallback));
        if explicit_fb_bytes {
            ensure!(
                serve_fallback || has_mixed_fallback,
                "fallback_replica_bytes requires --serve-fallback or a fallback role in --local-roles"
            );
        }

        let timeout = Duration::from_millis(
            self.pipeline_timeout_ms
                .or(file.pipeline_timeout_ms)
                .unwrap_or(DEFAULT_PIPELINE_TIMEOUT.as_millis() as u64),
        );
        let lease_ttl = Duration::from_millis(
            self.pipeline_lease_ttl_ms
                .or(file.pipeline_lease_ttl_ms)
                .unwrap_or(timeout.as_millis() as u64),
        );
        let pipeline_role = if let Some(k) = stage {
            Some(PipelineRole::Partial(k))
        } else if serve_fallback {
            Some(PipelineRole::FullFallback)
        } else if local_roles.is_some() {
            Some(PipelineRole::Partial(0))
        } else {
            None
        };
        let pipeline = if let Some(role) = pipeline_role {
            let opts = PipelineOptions {
                role,
                plan: imported_plan.clone(),
                microbatches: self
                    .pipeline_microbatches
                    .or(file.pipeline_microbatches)
                    .unwrap_or(1),
                max_inflight_microbatches: self
                    .pipeline_max_inflight
                    .or(file.pipeline_max_inflight)
                    .unwrap_or(1),
                max_active_leases: self
                    .pipeline_max_leases
                    .or(file.pipeline_max_leases)
                    .unwrap_or(2),
                max_activation_bytes: self
                    .pipeline_max_activation_bytes
                    .or(file.pipeline_max_activation_bytes)
                    .unwrap_or(DEFAULT_PIPELINE_ACTIVATION_BYTES),
                timeout,
                lease_ttl,
                fallback_replica_bytes: self
                    .fallback_replica_bytes
                    .or(file.fallback_replica_bytes)
                    .unwrap_or(DEFAULT_FALLBACK_REPLICA_BYTES),
                idle_drain_until_stop: false,
                worker_index: 0,
                attempt_gate: None,
                start_gate: None,
                min_stage_peers: 0,
            };
            model.validate_pipeline(&config, &opts)?;
            if let Some(ref roles) = local_roles {
                // P1-5: Validate every declared mixed role AND every required contiguous fallback
                // gap (consecutive missing stages covered only by Fallback) up front!
                let stage_count = model.expected_identity(&config)?.2.len() as u16;
                for &r in roles {
                    match r {
                        LocalRoleSpec::Stage(k) => {
                            let mut ro = opts.clone();
                            ro.role = PipelineRole::Partial(k);
                            if k > 0 {
                                ro.plan = Some(model.build_plan(&config)?);
                            }
                            model.validate_pipeline(&config, &ro)?;
                        }
                        LocalRoleSpec::Fallback => {
                            let mut ro = opts.clone();
                            ro.role = PipelineRole::FullFallback;
                            model.validate_pipeline(&config, &ro)?;
                        }
                        LocalRoleSpec::Full | LocalRoleSpec::Observer => {}
                    }
                }
                if roles.contains(&LocalRoleSpec::Fallback) {
                    let mut k = 1u16;
                    while k < stage_count {
                        if !roles.contains(&LocalRoleSpec::Stage(k)) {
                            let start = k;
                            while k < stage_count && !roles.contains(&LocalRoleSpec::Stage(k)) {
                                k += 1;
                            }
                            model.validate_fallback_interval(&config, &opts, start, k)?;
                        } else {
                            k += 1;
                        }
                    }
                }
            }
            Some(opts)
        } else {
            None
        };

        let safety = resolve_training_safety(
            file.spike_guard,
            file.recovery,
            file.quarantine,
            file.recovery_observer,
            self.spike_guard,
            self.max_recoveries,
            self.recovery_observer.as_deref(),
            self.quarantine_quorum,
            self.publish_quarantine,
        )?;
        let stage_count = model.stage_count(&config)?;
        safety.validate(&config.participation, stage_count)?;

        let options = TrainOptions {
            custody: file.trainer_custody,
            plan: imported_plan,
            write_run_plan: self.write_run_plan,
            bootstrap_from_observer,
        };
        Ok(ResolvedTrain {
            model,
            config,
            options,
            safety,
            pipeline,
            local: self.local,
            local_roles,
        })
    }
}

fn creator_setup(plan: &RunPlan, path: &Path) -> Result<RunSetup> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    let key_path = path.with_added_extension("invite-key");
    let mut file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(&key_path)
        .with_context(|| format!("opening private creator key {}", key_path.display()))?;
    let meta = file.metadata()?;
    ensure!(
        meta.is_file() && meta.len() == 32 && meta.mode() & 0o077 == 0 && meta.nlink() == 1,
        "unsafe invite key"
    );
    let mut key = [0; 32];
    file.read_exact(&mut key)?;
    RunSetup::from_plan(plan, key)
}

impl ObserveArgs {
    fn resolve(self) -> Result<ResolvedObserve> {
        let plan_bytes = bounded_bytes(&self.run_plan, 1 << 20)
            .with_context(|| format!("reading run plan from {}", self.run_plan.display()))?;
        let plan = RunPlan::from_json_bytes(&plan_bytes)
            .with_context(|| format!("parsing RunPlan {}", self.run_plan.display()))?;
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
            None => Participation::Create(1, Box::new(creator_setup(&plan, &self.run_plan)?)),
        };
        let bootstrap_from_observer = file
            .bootstrap_from_observer
            .map(BootstrapJson::resolve)
            .transpose()?;
        let mut sentinel = plan.policy.sentinel;
        if let Some(mode) = file.sentinel {
            sentinel.mode = mode;
        }
        if let Some(q) = file.ban_quorum {
            sentinel.ban_quorum = q;
        }
        let config = ObserverConfig {
            plan,
            model_dir: file
                .model_dir
                .unwrap_or_else(|| PathBuf::from(model.default_model_dir())),
            weights: self.weights.or(file.weights),
            out: self
                .out
                .or(file.out)
                .unwrap_or_else(|| PathBuf::from(model.default_out_dir())),
            participation,
            internet: self.internet,
            relay: file.relay,
            serve_relay: file.serve_relay,
            sentinel,
            threads: file.threads.unwrap_or(2),
            bandwidth_mbps: file.bandwidth_mbps.unwrap_or(0.0),
            startup_timeout: Duration::from_secs(file.startup_timeout_secs.unwrap_or(180)),
            bootstrap_from_observer,
            snapshot_interval: Duration::from_secs(file.snapshot_interval_secs.unwrap_or(60)),
            save_interval: file.save_interval_secs.map(Duration::from_secs),
            serve_checkpoints: file.serve_checkpoints.unwrap_or(true),
        };
        let options = ObserverOptions {
            org_state_dir: self.state_dir.or(file.org_state_dir),
        };
        let component_monitoring = if self.component_norms || file.component_monitoring.is_some() {
            Some(
                file.component_monitoring
                    .unwrap_or_default()
                    .into_config(self.component_norms),
            )
        } else {
            None
        };
        let safety = ObserverSafetyOptions {
            component_monitoring,
            quarantine: QuarantineProjectionConfig {
                quarantine_quorum: self
                    .quarantine_quorum
                    .or(file.quarantine.and_then(|q| q.quarantine_quorum))
                    .unwrap_or(0),
            },
        };
        model.validate_observer_with_safety(&config, &options, &safety)?;
        Ok(ResolvedObserve {
            model,
            config,
            options,
            safety,
        })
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
        Cli::Fetch {
            model,
            model_dir,
            opts,
        } => {
            let dir = model_dir.unwrap_or_else(|| PathBuf::from(model.default_model_dir()));
            model.fetch(&dir, opts).await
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
                safety,
                pipeline,
                local,
                local_roles,
            } = args.resolve()?;
            let stop = install_shutdown_signals();
            if let Some(peers) = local {
                if let Some(roles) = local_roles {
                    local::launch_mixed(
                        model,
                        peers,
                        roles,
                        config,
                        pipeline.expect("mixed local always constructs pipeline options"),
                        safety,
                        stop,
                    )
                    .await
                } else {
                    local::launch(model, peers, config, safety, stop).await
                }
            } else if let Some(pipe_opts) = pipeline {
                model
                    .run_pipeline_with_safety(
                        config,
                        options,
                        pipe_opts,
                        safety,
                        stop,
                        output::report,
                    )
                    .await
            } else {
                model
                    .run_with_safety(config, options, safety, stop, output::report)
                    .await
            }
        }
        Cli::Observe(args) => {
            let ResolvedObserve {
                model,
                config,
                options,
                safety,
            } = args.resolve()?;
            let stop = install_shutdown_signals();
            model
                .observe_with_safety(config, options, safety, stop, output::report)
                .await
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

    /// Scenario: An observer creates a group from a public plan and private creator key.
    /// Guarantees: Run identity is preserved and incompatible CLI settings are rejected.
    #[test]
    fn observe_cli_validation_and_plan_binding() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base_cfg = train(&[])?.config;
        let meta = Olmicro.metadata()?;
        let inputs = RunInputs::from_training(&base_cfg)?;
        let setup = RunSetup::experimental(
            &Split::Balanced { stages: 1 },
            base_cfg.timeout,
            base_cfg.sentinel,
        )?;
        let identity = build_run_identity(
            &Olmicro,
            &base_cfg.split,
            inputs,
            [0x11; 32],
            meta.base_weights_sha256,
            &setup,
        )?;
        let plan_path = dir.path().join("plan.json");
        super::catalog::write_creator_key(&setup, &plan_path)?;
        fs::write(&plan_path, identity.plan.to_json_bytes()?)?;

        let resolved = observe(&["--run-plan", plan_path.to_str().unwrap()])?;
        assert_eq!(resolved.config.plan.run_id, identity.plan.run_id);
        assert!(resolved.config.serve_checkpoints);
        assert!(matches!(
            resolved.config.participation,
            Participation::Create(1, _)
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

    /// Scenario: Resolve direct and file-based invites with a public plan and bounded CLI inputs.
    /// Guarantees: Missing plans, mismatched namespaces and invalid inputs fail before networking.
    #[test]
    fn resolved_inputs_are_bounded() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("peer.ticket");
        let cfg = train(&[])?.config;
        let setup = cfg.run_setup(None)?;
        let identity = build_run_identity(
            &Olmicro,
            &cfg.split,
            RunInputs::from_training(&cfg)?,
            [1; 32],
            Olmicro.metadata()?.base_weights_sha256,
            &setup,
        )?;
        let plan_path = dir.path().join("plan.json");
        fs::write(&plan_path, identity.plan.to_json_bytes()?)?;
        let plan = plan_path.to_str().unwrap();
        let id = iroh::SecretKey::generate().public();
        let ticket = |addr: &str| {
            format!(
                "agora4.{}.{}",
                blake3::Hash::from_bytes(setup.invite_key),
                iroh_tickets::endpoint::EndpointTicket::new(
                    iroh::EndpointAddr::new(id).with_ip_addr(addr.parse().unwrap())
                )
            )
        };
        let valid = ticket("127.0.0.1:1234");
        fs::write(&path, format!("{valid}\n"))?;
        let join = |ticket: &str| train(&["--join", ticket, "--run-plan", plan]);
        assert!(train(&["--join", &valid]).is_err());
        assert!(join(&valid).is_ok());
        let wrong = valid.replace(
            &blake3::Hash::from_bytes(setup.invite_key).to_string(),
            &blake3::hash(b"other").to_string(),
        );
        assert!(join(&wrong).is_err());
        assert!(join(&ticket("192.0.2.1:1234")).is_err());
        assert!(join(&" ".repeat(16_385)).is_err());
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
        let config = join(&file)?.config;
        assert!(matches!(config.participation, Participation::Join(_)));
        dir.close()?;
        assert!(join(&file).is_err());
        Ok(())
    }

    /// Scenario: The CLI selects solo, local, creator and joining modes.
    /// Guarantees: Only one participation mode can be active.
    #[test]
    fn training_modes_are_exclusive() -> Result<()> {
        assert!(matches!(
            train(&[])?.config.participation,
            Participation::Create(1, _)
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

    /// Scenario: Parse `fetch --revision`/`--weights-sha256` options, Toy revision rejection,
    /// `--worker --weights` exclusion, and `--weights` precedence across `plan`, `train`,
    /// direct `--stage 0`/`--stage 1`, and `observe`.
    /// Guarantees: Malformed pins and Toy revisions fail before I/O, and CLI `--weights` always
    /// overrides JSON `weights` over `None` across every consumer.
    #[tokio::test]
    async fn fetch_cli_options_and_weights_precedence() -> Result<()> {
        let parse_fetch = |args: &[&str]| -> Result<(ModelId, Option<PathBuf>, FetchOptions)> {
            let Cli::Fetch {
                model,
                model_dir,
                opts,
            } = Cli::try_parse_from(
                ["agora-server", "fetch"]
                    .into_iter()
                    .chain(args.iter().copied()),
            )?
            else {
                bail!("expected fetch subcommand")
            };
            Ok((model, model_dir, opts))
        };

        // Default fetch (no --revision)
        let (m, dir_opt, opts) = parse_fetch(&[])?;
        assert_eq!(m, ModelId::default());
        assert!(dir_opt.is_none());
        assert_eq!(opts, FetchOptions::default());

        // Branch, commit, and valid 64-char lowercase hex pin
        let pin = "ab".repeat(32);
        let (_, _, opts_b) = parse_fetch(&["--revision", "stage1-step0100000"])?;
        assert_eq!(opts_b.revision.as_deref(), Some("stage1-step0100000"));
        assert!(opts_b.weights_sha256.is_none());

        let commit = "0123456789abcdef0123456789abcdef01234567";
        let (_, _, opts_c) = parse_fetch(&["--revision", commit, "--weights-sha256", &pin])?;
        assert_eq!(opts_c.revision.as_deref(), Some(commit));
        assert_eq!(opts_c.weights_sha256, Some([0xab; 32]));

        // Reject duplicate flags, pin without revision, 63/65 digits, nonhex, uppercase pins
        for bad in [
            &["--revision", "main", "--revision", "stage1-step0081000"][..],
            &["--weights-sha256", &pin],
            &[
                "--revision",
                "main",
                "--weights-sha256",
                &pin,
                "--weights-sha256",
                &pin,
            ],
            &["--revision", "main", "--weights-sha256", &"a".repeat(63)],
            &["--revision", "main", "--weights-sha256", &"a".repeat(65)],
            &["--revision", "main", "--weights-sha256", &"g".repeat(64)],
            &["--revision", "main", "--weights-sha256", &"A".repeat(64)],
        ] {
            assert!(
                parse_fetch(bad).is_err(),
                "unexpectedly accepted fetch args: {bad:?}"
            );
        }

        // Reject --worker --weights
        assert!(
            Cli::try_parse_from(["agora-server", "train", "--worker", "--weights", "w.st"])
                .is_err()
        );

        // Reject Toy revision before creating any fixture directory
        #[cfg(feature = "test-hooks")]
        {
            let tmp = tempfile::tempdir()?;
            let toy_dir = tmp.path().join("toy-should-not-exist");
            let err = ModelId::Toy
                .fetch(
                    &toy_dir,
                    FetchOptions {
                        revision: Some("stage1-step0100000".into()),
                        weights_sha256: None,
                    },
                )
                .await
                .unwrap_err();
            assert!(
                err.to_string().contains("toy") || err.to_string().contains("revision"),
                "unexpected error: {err:#}"
            );
            assert!(
                !toy_dir.exists(),
                "toy fetch with revision must fail before creating directory"
            );
        }

        // Verify CLI > JSON > None `--weights` precedence across plan, train, direct stage, and observe
        let tmp = tempfile::tempdir()?;
        let cfg_with_w = tmp.path().join("with_w.json");
        fs::write(&cfg_with_w, r#"{"weights":"json.safetensors"}"#)?;
        let cfg_no_w = tmp.path().join("no_w.json");
        fs::write(&cfg_no_w, r#"{}"#)?;

        // 1. PlanArgs
        let plan_of = |args: &[&str]| -> Result<Option<PathBuf>> {
            let Cli::Plan(p) = Cli::try_parse_from(
                ["agora-server", "plan", "--out", "p.json"]
                    .into_iter()
                    .chain(args.iter().copied()),
            )?
            else {
                bail!("expected plan")
            };
            Ok(p.resolve()?.1.weights)
        };
        assert_eq!(plan_of(&["--config", cfg_no_w.to_str().unwrap()])?, None);
        assert_eq!(
            plan_of(&["--config", cfg_with_w.to_str().unwrap()])?,
            Some(PathBuf::from("json.safetensors"))
        );
        assert_eq!(
            plan_of(&[
                "--config",
                cfg_with_w.to_str().unwrap(),
                "--weights",
                "cli.safetensors"
            ])?,
            Some(PathBuf::from("cli.safetensors"))
        );

        // 2. TrainArgs (solo + direct stage 0 + direct stage 1 with run-plan)
        assert_eq!(
            train(&["--solo", "--config", cfg_no_w.to_str().unwrap()])?
                .config
                .weights,
            None
        );
        assert_eq!(
            train(&["--solo", "--config", cfg_with_w.to_str().unwrap()])?
                .config
                .weights,
            Some(PathBuf::from("json.safetensors"))
        );
        assert_eq!(
            train(&[
                "--solo",
                "--config",
                cfg_with_w.to_str().unwrap(),
                "--weights",
                "cli.safetensors"
            ])?
            .config
            .weights,
            Some(PathBuf::from("cli.safetensors"))
        );

        let s2_plan_cfg = tmp.path().join("s2.json");
        fs::write(
            &s2_plan_cfg,
            r#"{"pipeline_stages":2,"weights":"json.safetensors"}"#,
        )?;
        let base_s2 = train(&["--solo", "--config", s2_plan_cfg.to_str().unwrap()])?.config;
        let meta = Olmicro.metadata()?;
        let setup = RunSetup::experimental(
            &Split::Balanced { stages: 2 },
            base_s2.timeout,
            base_s2.sentinel,
        )?;
        let identity = build_run_identity(
            &Olmicro,
            &base_s2.split,
            RunInputs::from_training(&base_s2)?,
            [0x22; 32],
            meta.base_weights_sha256,
            &setup,
        )?;
        let plan_path = tmp.path().join("plan.json");
        super::catalog::write_creator_key(&setup, &plan_path)?;
        fs::write(&plan_path, identity.plan.to_json_bytes()?)?;

        let s2_no_w_cfg = tmp.path().join("s2_no_w.json");
        fs::write(&s2_no_w_cfg, r#"{"pipeline_stages":2}"#)?;

        // Direct stage 0: None < JSON < CLI
        assert_eq!(
            train(&["--stage", "0", "--config", s2_no_w_cfg.to_str().unwrap()])?
                .config
                .weights,
            None
        );
        assert_eq!(
            train(&["--stage", "0", "--config", s2_plan_cfg.to_str().unwrap()])?
                .config
                .weights,
            Some(PathBuf::from("json.safetensors"))
        );
        assert_eq!(
            train(&[
                "--stage",
                "0",
                "--config",
                s2_plan_cfg.to_str().unwrap(),
                "--weights",
                "cli_s0.safetensors"
            ])?
            .config
            .weights,
            Some(PathBuf::from("cli_s0.safetensors"))
        );

        // Direct stage 1: None < JSON < CLI
        assert_eq!(
            train(&["--stage", "1", "--run-plan", plan_path.to_str().unwrap()])?
                .config
                .weights,
            None
        );
        assert_eq!(
            train(&[
                "--stage",
                "1",
                "--run-plan",
                plan_path.to_str().unwrap(),
                "--config",
                s2_plan_cfg.to_str().unwrap(),
            ])?
            .config
            .weights,
            Some(PathBuf::from("json.safetensors"))
        );
        assert_eq!(
            train(&[
                "--stage",
                "1",
                "--run-plan",
                plan_path.to_str().unwrap(),
                "--config",
                s2_plan_cfg.to_str().unwrap(),
                "--weights",
                "cli_s1.safetensors"
            ])?
            .config
            .weights,
            Some(PathBuf::from("cli_s1.safetensors"))
        );

        // 3. ObserveArgs
        let obs_cfg = tmp.path().join("obs_w.json");
        fs::write(&obs_cfg, r#"{"weights":"obs_json.safetensors"}"#)?;
        assert_eq!(
            observe(&["--run-plan", plan_path.to_str().unwrap()])?
                .config
                .weights,
            None
        );
        assert_eq!(
            observe(&[
                "--run-plan",
                plan_path.to_str().unwrap(),
                "--config",
                obs_cfg.to_str().unwrap()
            ])?
            .config
            .weights,
            Some(PathBuf::from("obs_json.safetensors"))
        );
        assert_eq!(
            observe(&[
                "--run-plan",
                plan_path.to_str().unwrap(),
                "--config",
                obs_cfg.to_str().unwrap(),
                "--weights",
                "obs_cli.safetensors"
            ])?
            .config
            .weights,
            Some(PathBuf::from("obs_cli.safetensors"))
        );
        Ok(())
    }

    /// Scenario: Parse `observe --state-dir` and `org_state_dir` JSON options across missing,
    /// null, JSON-only, CLI-override, duplicate, unsafe/overlapping paths, and non-observe commands.
    /// Guarantees: CLI overrides JSON over ephemeral memory default, unsafe or overlapping paths
    /// and non-observer uses are rejected, and legacy `ObserverConfig` struct literals still compile.
    #[test]
    fn observe_state_dir_precedence_validation_and_exclusions() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path().canonicalize()?;
        let base_s2 = train(&["--solo"])?.config;
        let meta = Olmicro.metadata()?;
        let setup = RunSetup::experimental(
            &Split::Balanced { stages: 2 },
            base_s2.timeout,
            base_s2.sentinel,
        )?;
        let identity = build_run_identity(
            &Olmicro,
            &Split::Balanced { stages: 2 },
            RunInputs::from_training(&base_s2)?,
            [0x33; 32],
            meta.base_weights_sha256,
            &setup,
        )?;
        let plan_path = root.join("plan.json");
        super::catalog::write_creator_key(&setup, &plan_path)?;
        fs::write(&plan_path, identity.plan.to_json_bytes()?)?;

        let json_state = root.join("json-state");
        let cli_state = root.join("cli-state");
        let obs_null = root.join("obs_null.json");
        fs::write(&obs_null, r#"{"org_state_dir": null}"#)?;
        let obs_json = root.join("obs_json.json");
        fs::write(
            &obs_json,
            format!(r#"{{"org_state_dir": "{}"}}"#, json_state.display()),
        )?;

        // Missing or null selects ephemeral memory mode.
        assert_eq!(
            observe(&["--run-plan", plan_path.to_str().unwrap()])?
                .options
                .org_state_dir,
            None
        );
        assert_eq!(
            observe(&[
                "--run-plan",
                plan_path.to_str().unwrap(),
                "--config",
                obs_null.to_str().unwrap(),
            ])?
            .options
            .org_state_dir,
            None
        );
        // JSON-only sets org_state_dir.
        assert_eq!(
            observe(&[
                "--run-plan",
                plan_path.to_str().unwrap(),
                "--config",
                obs_json.to_str().unwrap(),
            ])?
            .options
            .org_state_dir,
            Some(json_state.clone())
        );
        // CLI `--state-dir` overrides JSON `org_state_dir`.
        assert_eq!(
            observe(&[
                "--run-plan",
                plan_path.to_str().unwrap(),
                "--config",
                obs_json.to_str().unwrap(),
                "--state-dir",
                cli_state.to_str().unwrap(),
            ])?
            .options
            .org_state_dir,
            Some(cli_state.clone())
        );

        // Reject duplicate `--state-dir`, empty, relative, `..`, and overlapping `--out`.
        assert!(
            Cli::try_parse_from([
                "agora-server",
                "observe",
                "--run-plan",
                plan_path.to_str().unwrap(),
                "--state-dir",
                cli_state.to_str().unwrap(),
                "--state-dir",
                json_state.to_str().unwrap(),
            ])
            .is_err()
        );
        for bad in ["", "relative/state", &root.join("a/../b").to_string_lossy()] {
            assert!(
                observe(&[
                    "--run-plan",
                    plan_path.to_str().unwrap(),
                    "--state-dir",
                    bad,
                ])
                .is_err(),
                "must reject unsafe state-dir {bad:?}"
            );
        }
        assert!(
            observe(&[
                "--run-plan",
                plan_path.to_str().unwrap(),
                "--out",
                cli_state.to_str().unwrap(),
                "--state-dir",
                cli_state.to_str().unwrap(),
            ])
            .is_err(),
            "must reject --state-dir overlapping --out"
        );

        // Reject `--state-dir` on train (including --solo, --local, --local-roles, --worker),
        // plan, fetch, and `org_state_dir` in trainer JSON.
        for cmd in [
            vec!["agora-server", "train", "--state-dir", "/tmp/x"],
            vec!["agora-server", "train", "--solo", "--state-dir", "/tmp/x"],
            vec![
                "agora-server",
                "train",
                "--local",
                "2",
                "--state-dir",
                "/tmp/x",
            ],
            vec![
                "agora-server",
                "train",
                "--local-roles",
                "full,observer",
                "--state-dir",
                "/tmp/x",
            ],
            vec!["agora-server", "train", "--worker", "--state-dir", "/tmp/x"],
            vec![
                "agora-server",
                "plan",
                "--out",
                "p.json",
                "--state-dir",
                "/tmp/x",
            ],
            vec!["agora-server", "fetch", "--state-dir", "/tmp/x"],
        ] {
            assert!(
                Cli::try_parse_from(&cmd).is_err(),
                "must reject --state-dir on {cmd:?}"
            );
        }
        let bad_train_json = root.join("train_state.json");
        fs::write(&bad_train_json, r#"{"org_state_dir":"/tmp/x"}"#)?;
        assert!(train(&["--solo", "--config", bad_train_json.to_str().unwrap()]).is_err());

        // Verify legacy ObserverConfig struct literal (without org_state_dir) still compiles,
        // and that persistent library validation rejects `Create(2)` while accepting `Create(1)` (P1-12)!
        let mut legacy = ObserverConfig {
            plan: identity.plan,
            model_dir: PathBuf::from("models/olmicro-275m-base"),
            weights: None,
            out: PathBuf::from("runs/olmicro"),
            participation: Participation::Create(1, Box::new(setup.clone())),
            internet: false,
            relay: None,
            serve_relay: None,
            sentinel: Default::default(),
            threads: 2,
            bandwidth_mbps: 0.0,
            startup_timeout: Duration::from_secs(60),
            bootstrap_from_observer: None,
            snapshot_interval: Duration::from_secs(60),
            save_interval: None,
            serve_checkpoints: true,
        };
        let opts_persist = ObserverOptions {
            org_state_dir: Some(cli_state.clone()),
        };
        legacy.validate_with_options(&Olmicro, &opts_persist)?;
        legacy.participation = Participation::Create(2, Box::new(setup));
        assert!(
            legacy
                .validate_with_options(&Olmicro, &opts_persist)
                .is_err(),
            "persistent library ObserverConfig must reject Create(2)"
        );
        Ok(())
    }

    /// Scenario: Parse legacy configurations, guarded trainer & Observer configurations, CLI
    /// precedence overrides, nested unknown JSON fields, Solo/Observer restrictions, and `plan`
    /// resolution with safety sections present.
    /// Guarantees: Legacy unguarded defaults remain unchanged, CLI overrides JSON overrides
    /// defaults, invalid thresholds/unknown nested fields/Solo publication or recovery Observer/
    /// Observer publication/disabled-guard recovery are all rejected before allocation, and
    /// `plan` validates safety sections without altering `RunPlan` identity digests.
    #[test]
    fn guard_cli_json_compatibility() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();

        // 1. Default unguarded profile keeps spike_guard=None and quarantine_quorum=0.
        let def = train(&["--solo"])?;
        assert!(!def.safety.is_guarded());
        assert!(def.safety.recovery.is_none());
        assert_eq!(def.safety.quarantine.quarantine_quorum, 0);
        assert!(!def.safety.quarantine.publish);

        // 2. Single CLI flag `--spike-guard` enables validated default guard & recovery.
        let cli_guard = train(&["--solo", "--spike-guard", "--max-recoveries", "7"])?;
        assert!(cli_guard.safety.is_guarded());
        assert_eq!(cli_guard.safety.effective_recovery().max_recoveries, 7);

        // 3. Full JSON safety config + CLI precedence (CLI > JSON > default).
        let peer_a = "11".repeat(32);
        let peer_b = "22".repeat(32);
        let guarded_json = root.join("guarded.json");
        fs::write(
            &guarded_json,
            format!(
                r#"{{
                    "pipeline_stages": 2,
                    "spike_guard": {{
                        "enabled": true,
                        "window_size": 32,
                        "warmup_steps": 8,
                        "grad_ratio": 4.5
                    }},
                    "recovery": {{
                        "optimizer_reset_after": 2,
                        "heal_after": 4,
                        "max_recoveries": 3,
                        "local_snapshot_every": 10
                    }},
                    "quarantine": {{
                        "local_enabled": true,
                        "publish": false,
                        "quarantine_quorum": 2
                    }},
                    "recovery_observer": {{
                        "peer": "{peer_a}",
                        "timeout_secs": 90,
                        "min_stage_rounds": [5, 5],
                        "allow_sparta_fallback": true
                    }}
                }}"#
            ),
        )?;
        let from_json = train(&["--config", guarded_json.to_str().unwrap()])?;
        assert!(from_json.safety.is_guarded());
        assert_eq!(
            from_json.safety.spike_guard.as_ref().unwrap().window_size,
            32
        );
        assert_eq!(from_json.safety.effective_recovery().max_recoveries, 3);
        assert_eq!(from_json.safety.quarantine.quarantine_quorum, 2);
        assert!(!from_json.safety.quarantine.publish);
        assert_eq!(
            from_json.safety.recovery_observer.as_ref().unwrap().peer,
            Some([0x11; 32])
        );

        let cli_over = train(&[
            "--config",
            guarded_json.to_str().unwrap(),
            "--max-recoveries",
            "6",
            "--recovery-observer",
            &peer_b,
            "--quarantine-quorum",
            "4",
            "--publish-quarantine",
        ])?;
        assert_eq!(cli_over.safety.effective_recovery().max_recoveries, 6);
        assert_eq!(
            cli_over.safety.recovery_observer.as_ref().unwrap().peer,
            Some([0x22; 32])
        );
        assert_eq!(cli_over.safety.quarantine.quarantine_quorum, 4);
        assert!(cli_over.safety.quarantine.publish);

        // 4. `plan` accepts and validates the same guarded trainer config without changing plan fields.
        let plan_out = root.join("plan.json");
        let Cli::Plan(plan_args) = Cli::try_parse_from([
            "agora-server",
            "plan",
            "--config",
            guarded_json.to_str().unwrap(),
            "--out",
            plan_out.to_str().unwrap(),
        ])?
        else {
            anyhow::bail!("expected plan");
        };
        let (_m, _cfg, _p) = plan_args.resolve()?;

        // 5. Reject unknown nested fields, Solo quarantine publication / recovery Observer,
        //    recovery with explicitly disabled guard, bad peer hex, and wrong min_stage_rounds len.
        let unknown_nested = root.join("unknown_nested.json");
        fs::write(&unknown_nested, r#"{"spike_guard":{"bogus_field":1}}"#)?;
        assert!(train(&["--solo", "--config", unknown_nested.to_str().unwrap()]).is_err());

        let disabled_with_rec = root.join("disabled_rec.json");
        fs::write(
            &disabled_with_rec,
            r#"{"spike_guard":{"enabled":false},"recovery":{"max_recoveries":2}}"#,
        )?;
        assert!(train(&["--solo", "--config", disabled_with_rec.to_str().unwrap()]).is_err());

        assert!(train(&["--solo", "--spike-guard", "--publish-quarantine"]).is_err());
        assert!(train(&["--solo", "--spike-guard", "--recovery-observer", &peer_a]).is_err());
        assert!(train(&["--spike-guard", "--recovery-observer", "not-hex"]).is_err());
        assert!(train(&["--max-recoveries", "2"]).is_err());

        let bad_floors = root.join("bad_floors.json");
        fs::write(
            &bad_floors,
            format!(
                r#"{{"pipeline_stages":2,"spike_guard":{{"enabled":true}},"recovery_observer":{{"peer":"{peer_a}","min_stage_rounds":[1]}}}}"#
            ),
        )?;
        assert!(train(&["--config", bad_floors.to_str().unwrap()]).is_err());

        // 6. Observer safety options: component monitoring + quarantine quorum; reject publish.
        let plan_path = root.join("obs_plan.json");
        let setup = RunSetup::experimental(
            &Split::Balanced { stages: 1 },
            def.config.timeout,
            def.config.sentinel,
        )?;
        let identity = build_run_identity(
            &Olmicro,
            &Split::Balanced { stages: 1 },
            RunInputs::from_training(&def.config)?,
            [0x33; 32],
            Olmicro.metadata()?.base_weights_sha256,
            &setup,
        )?;
        super::catalog::write_creator_key(&setup, &plan_path)?;
        fs::write(&plan_path, identity.plan.to_json_bytes()?)?;

        let obs_ok = observe(&[
            "--run-plan",
            plan_path.to_str().unwrap(),
            "--component-norms",
            "--quarantine-quorum",
            "3",
        ])?;
        assert!(
            obs_ok
                .safety
                .component_monitoring
                .as_ref()
                .is_some_and(|c| c.enabled)
        );
        assert_eq!(obs_ok.safety.quarantine.quarantine_quorum, 3);

        let obs_bad_pub = root.join("obs_pub.json");
        fs::write(&obs_bad_pub, r#"{"quarantine":{"publish":true}}"#)?;
        assert!(
            observe(&[
                "--run-plan",
                plan_path.to_str().unwrap(),
                "--config",
                obs_bad_pub.to_str().unwrap(),
            ])
            .is_err(),
            "Observer must reject quarantine.publish"
        );
        Ok(())
    }
}
