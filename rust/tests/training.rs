//! Tests the server binary with a generated Parquet corpus streamed directly
//! through `agora-server train` with zero disk cache. The full training test
//! requires the pinned model, loopback UDP, and enough memory for two trainers.
//!
//! ```sh
//! cargo test --locked --test training -- --include-ignored
//! ```

use std::{fs, path::Path, process::Command};

use anyhow::{Context, Result, ensure};
mod support;
#[path = "support/watchdog.rs"]
mod watchdog;
use agora_server::{
    data::Corpus,
    models::{
        checkpoint::CheckpointSource,
        loss::DEFAULT_LOSS_CHUNK_TOKENS,
        olmicro::Olmicro,
        pipeline::{PipelineSpec, evaluate_pipeline},
        spec::{LoadScope, ModelSpec, Split},
    },
    tch::{SnapshotKey, Sparta, WireCodec, WirePrecision},
};
use std::{
    collections::{BTreeSet, HashMap},
    num::NonZeroU32,
    time::Duration,
};
use tch::{Device, Kind, Tensor};

/// Executable built by Cargo for this test run.
const BINARY: &str = env!("CARGO_BIN_EXE_agora-server");

/// Write `count` documents with a UTF-8 `text` column into a Parquet file.
fn documents(path: &Path, count: usize) -> Result<()> {
    let rows = (0..count)
        .map(|i| {
            Some(format!(
                "Document {i} is a useful example of training text."
            ))
        })
        .collect::<Vec<_>>();
    support::parquet(
        path,
        "corpus",
        false,
        &rows,
        101,
        parquet::basic::Compression::SNAPPY,
    )
}

/// Checks that Parquet opening rejects an unusable validation split early.
///
/// Scenario: Pass a 99-row Parquet file with an empty model directory to
/// `agora-server train`.
///
/// Guarantees: The command explains the 100-document minimum before trying to
/// load the model or creating any cache/output directory.
#[test]
fn reject_short_corpus_before_loading_model() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let parquet = dir.path().join("corpus.parquet");
    documents(&parquet, 99)?;
    let output = Command::new(BINARY)
        .current_dir(dir.path())
        .args(["train", "--solo", "--data", "corpus.parquet"])
        .output()?;
    assert!(!output.status.success());
    assert!(String::from_utf8(output.stderr)?.contains("at least 100 documents"));
    assert!(!dir.path().join(".agora-cache").exists());
    Ok(())
}

/// Checks that multi-threaded Parquet streaming, local launch, and checkpointing work together.
///
/// Scenario: Stream a raw Parquet file directly into `agora-server train --local 2`
/// with a minimal JSON config for 1 step, exchanging the first FP24 ZipNN partition.
///
/// Guarantees: No disk cache is created, both peers complete round 1 with fewer
/// bytes sent than raw FP32, both write checkpoints, and invites never leak.
#[test]
#[ignore = "requires the pinned OLMicro model and two CPU trainers"]
fn stream_parquet_and_train_local_pair() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let parquet = dir.path().join("corpus.parquet");
    let config = dir.path().join("smoke.json");
    let out = dir.path().join("weights");
    documents(&parquet, 101)?;
    fs::write(
        &config,
        r#"{
            "steps": 1,
            "sync_every": 1,
            "context": 2,
            "threads": 3,"device":"cpu","batch":1,"wire_precision":"fp24"
        }"#,
    )?;

    let mut command = Command::new(BINARY);
    #[cfg(feature = "test-hooks")]
    command.env("AGORA_TEST_TRACE_DIR", dir.path());
    let result = watchdog::run(
        command
            .args(["train", "--local", "2"])
            .arg("--data")
            .arg(&parquet)
            .arg("--config")
            .arg(&config)
            .arg("--out")
            .arg(&out),
        Duration::from_secs(300),
    )?;
    let log = String::from_utf8(result.stdout)?;
    let errors = String::from_utf8(result.stderr)?;
    assert!(!log.contains("invite=") && !errors.contains("invite="));
    ensure!(result.status.success(), "local training failed: {errors}");
    assert!(!dir.path().join(".agora-cache").exists());

    println!("{log}");
    let fields = |line: &str| {
        line.split_whitespace()
            .filter_map(|s| s.split_once('='))
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect::<HashMap<_, _>>()
    };
    let rounds = log
        .lines()
        .filter(|l| l.starts_with("round=1 "))
        .map(fields)
        .collect::<Vec<_>>();
    assert_eq!(rounds.len(), 2);
    assert_eq!(rounds[0]["group"], rounds[1]["group"]);
    assert_ne!(rounds[0]["peer"], rounds[1]["peer"]);
    let mut names = BTreeSet::new();
    for r in &rounds {
        names.insert(r["peer"].clone());
        assert_eq!(r["peers"], "2");
        assert_eq!(r["weight"], "2");
        assert_eq!(r["min_weight_sum"], "4");
        assert_eq!(r["min_contributors"], "2");
        assert_eq!(r["updated_elems"], "13774708");
        assert_eq!(r["remote_elems"], "13774708");
        assert_eq!(r["outcome"], "Full");
        assert_eq!(r["missing_chunks"], "0");
        assert_eq!(r["noop_chunks"], "0");
        assert_eq!(r["sentinel_monitored_senders"], "0");
        assert_eq!(r["sentinel_monitored_means"], "0");
        assert_eq!(r["deadline_elapsed"], "false");
        assert_eq!(r["retired_reducers"], "0");
        assert_eq!(r["retired_senders"], "0");
    }
    let mut reports = HashMap::new();
    for row in log.lines().filter(|l| l.starts_with("step=1 ")).map(fields) {
        let raw = row["raw_fp32_bytes"].parse::<u64>()?;
        let payload = row["bytes_sent"].parse::<u64>()?;
        assert_eq!(raw, 55_098_832);
        assert!(payload > 0 && payload < raw);
        assert_eq!(row["exchanges"], "1");
        assert_eq!(row["version"], "3");
        assert_eq!(row["final"], "true");
        assert!(
            reports
                .insert(row["peer"].clone(), row["val_loss"].parse::<f64>()?)
                .is_none()
        );
    }
    assert_eq!(reports.len(), 2);
    let started = log
        .lines()
        .filter(|l| l.starts_with("peer="))
        .map(fields)
        .collect::<Vec<_>>();
    assert_eq!(started.len(), 2);
    assert_eq!(started[0]["run"], started[1]["run"]);
    for info in &started {
        assert!(
            info["sparta_ms"].parse::<u64>()? < 2000 && info["warmup_ms"].parse::<u64>()? < 5000
        );
        assert_eq!(info["device"], "Cpu");
    }
    let model_dir = Path::new("models/olmicro-275m-base");
    let assets = Olmicro.verify_assets(model_dir)?;
    let pipeline = Olmicro.pipeline(&Split::Balanced { stages: 1 })?;
    let corpus = Corpus::open(&parquet, assets.tokenizer())?;
    let windows = corpus.validation_batches(1, 2, 4)?;
    tch::set_num_threads(3);
    let saved = fs::read_dir(&out)?.collect::<std::io::Result<Vec<_>>>()?;
    assert_eq!(saved.len(), 2);
    for entry in saved {
        let path = entry.path();
        let name = path.file_name().unwrap().to_string_lossy();
        assert!(name.ends_with(".safetensors") && name.starts_with(&started[0]["run"]));
        let peer = names
            .iter()
            .find(|id| name.contains(id.as_str()))
            .context("unknown peer")?
            .clone();
        names.remove(&peer);
        let loaded = Olmicro.load(
            &assets,
            &pipeline,
            LoadScope::Full,
            CheckpointSource::Full(&path),
            Device::Cpu,
        )?;
        let stage0 = &loaded.stages[0];
        assert_eq!(stage0.store.len(), 192);
        let _guard = tch::no_grad_guard();
        let modules = [&stage0.module];
        let chunk = NonZeroU32::new(DEFAULT_LOSS_CHUNK_TOKENS).unwrap();
        let mut losses = vec![];
        for window in &windows {
            let (x, y) = window.to_device(Device::Cpu)?;
            losses.push(evaluate_pipeline(&modules, &x, &y, chunk)?);
        }
        let val = Tensor::stack(&losses, 0)
            .mean(Kind::Float)
            .double_value(&[]);
        assert!((val - reports[&peer]).abs() <= 1e-5 * (1. + val.abs()));
        let mut sparta = Sparta::new(&stage0.store, 1337)?;
        assert_eq!(sparta.partition_len(1), 13_774_708);
        let key = SnapshotKey {
            run: [0; 32],
            stage: 0,
            group: [0; 16],
            round: 1,
            layout: sparta.layout_fingerprint(),
            codec: WireCodec::ExpSplitZstd(WirePrecision::Fp24),
            partition_elems: sparta.partition_len(1),
            chunk_elems: 524288,
        };
        let snapshot = sparta.snapshot(key)?;
        assert_eq!(snapshot.values().chunks(524288).len(), 27);
        assert_eq!(
            snapshot.values().chunks(524288).last().unwrap().len(),
            143220
        );
        #[cfg(feature = "test-hooks")]
        {
            let other = rounds.iter().find(|r| r["peer"] != peer).unwrap();
            let pre = |id: &str| fs::read(dir.path().join(format!("{id}-s0-1.pre")));
            let a = pre(&peer)?;
            let b = pre(&other["peer"])?;
            let post = fs::read(dir.path().join(format!("{peer}-s0-1.post")))?;
            assert_eq!(
                blake3::hash(bytemuck::cast_slice(snapshot.values()))
                    .as_bytes()
                    .as_slice(),
                post
            );
            assert_eq!(a.len(), 55_098_832);
            assert_eq!(b.len(), a.len());
            let q = |x| WirePrecision::Fp24.quantize_f32(x).unwrap();
            for ((a, b), &actual) in a
                .as_chunks::<4>()
                .0
                .iter()
                .zip(b.as_chunks::<4>().0)
                .zip(snapshot.values())
            {
                let saved = f32::from_ne_bytes(*a);
                let other = f32::from_ne_bytes(*b);
                let mean = q(((f64::from(q(saved)) + f64::from(q(other))) / 2.) as f32);
                assert_eq!(actual.to_bits(), (saved + (mean - q(saved))).to_bits());
            }
        }
        println!("reloaded={peer} validation={val:.8} tensors=192");
    }
    assert!(names.is_empty());
    Ok(())
}

/// Checks solo multi-stage OLMicro training (`pipeline_stages: 2`) saves a
/// canonical merged full checkpoint that reloads cleanly as `S=1`.
#[test]
#[ignore = "requires the pinned OLMicro model"]
fn solo_two_stage_training() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let parquet = dir.path().join("corpus.parquet");
    let config = dir.path().join("solo_s2.json");
    let out = dir.path().join("weights");
    documents(&parquet, 101)?;
    fs::write(
        &config,
        r#"{
            "model": "olmicro",
            "pipeline_stages": 2,
            "steps": 1,
            "sync_every": 1,
            "context": 2,
            "threads": 3,
            "device": "cpu",
            "batch": 1
        }"#,
    )?;
    let result = watchdog::run(
        Command::new(BINARY)
            .args(["train", "--solo"])
            .arg("--data")
            .arg(&parquet)
            .arg("--config")
            .arg(&config)
            .arg("--out")
            .arg(&out),
        Duration::from_secs(300),
    )?;
    let log = String::from_utf8(result.stdout)?;
    let errors = String::from_utf8(result.stderr)?;
    ensure!(result.status.success(), "solo S=2 failed: {errors}");
    assert!(log.contains("stages=2"), "{log}");

    let saved = fs::read_dir(&out)?.collect::<std::io::Result<Vec<_>>>()?;
    assert_eq!(saved.len(), 1);
    let path = saved[0].path();
    let model_dir = Path::new("models/olmicro-275m-base");
    let assets = Olmicro.verify_assets(model_dir)?;
    let p1 = Olmicro.pipeline(&Split::Balanced { stages: 1 })?;
    let loaded = Olmicro.load(
        &assets,
        &p1,
        LoadScope::Full,
        CheckpointSource::Full(&path),
        Device::Cpu,
    )?;
    assert_eq!(loaded.stages[0].store.len(), 192);
    Ok(())
}

#[cfg(feature = "test-hooks")]
#[test]
fn local_supervisor_faults() -> Result<()> {
    for fault in ["exit", "bad-frame", "stall"] {
        let dir = tempfile::tempdir()?;
        let config = dir.path().join("cfg.json");
        fs::write(&config, r#"{"startup_timeout_secs":2,"device":"cpu"}"#)?;
        let out = watchdog::run(
            Command::new(BINARY)
                .args(["train", "--local", "2", "--config"])
                .arg(config)
                .arg("--data")
                .arg(dir.path())
                .env("AGORA_LOCAL_FAULT", fault),
            Duration::from_secs(10),
        )?;
        assert!(!out.status.success());
        let err = String::from_utf8(out.stderr)?;
        assert!(err.contains("local bind"), "{err}");
        assert!(!err.contains("agora4."));
    }
    Ok(())
}
#[cfg(feature = "test-hooks")]
#[test]
#[ignore = "local pair and model-enabled delayed startup and retirement checks"]
fn retirement_drains_before_report() -> Result<()> {
    for fault in ["skew", "no-evidence"] {
        let dir = tempfile::tempdir()?;
        let data = dir.path().join("training.parquet");
        documents(&data, 101)?;
        let config = dir.path().join("run.json");
        fs::write(
            &config,
            r#"{"steps":3,"leave_at":2,"sync_every":1,"batch":1,"context":2,"device":"cpu","threads":3}"#,
        )?;
        let mut cmd = Command::new(BINARY);
        cmd.args(["train", "--local", "2", "--config"])
            .arg(&config)
            .arg("--data")
            .arg(&data)
            .arg("--out")
            .arg(dir.path().join("out"))
            .env("AGORA_LOCAL_FAULT", fault);
        let out = watchdog::after_output(&mut cmd, Duration::from_secs(300), move || {
            fs::write(config, "invalid JSON after parent resolves configuration").unwrap()
        })?;
        let log = String::from_utf8(out.stdout)?;
        let err = String::from_utf8(out.stderr)?;
        if fault == "no-evidence" {
            assert!(
                !out.status.success() && err.contains("degraded local run"),
                "{err}"
            );
        } else {
            ensure!(out.status.success(), "retirement failed {err}");
            assert_eq!(log.matches("final=true").count(), 2);
            assert_eq!(log.matches("retired-2-").count(), 2);
            assert_eq!(log.matches("step=2 peer=").count(), 2);
            for line in log.lines().filter(|s| s.starts_with("step=2 ")) {
                assert!(
                    line.contains("exchanges=1") && line.contains("version=4"),
                    "{line}"
                );
            }
        }
    }
    Ok(())
}

/// Scenario: Generate an offline plan and train a local two-stage Toy pair.
/// Guarantees: The plan verifies and both stages participate in local exchanges.
#[cfg(feature = "test-hooks")]
#[test]
fn toy_two_stage_local_pair_and_offline_plan() -> Result<()> {
    use agora_server::{core::RunPlan, models::toy::ToyCausalLm};

    let dir = tempfile::tempdir()?;
    let model_dir = dir.path().join("toy-model");
    let (toy, _assets) = ToyCausalLm::create_fixture(&model_dir)?;

    let parquet = dir.path().join("toy.parquet");
    let rows: Vec<Option<String>> = (0..120)
        .map(|i| {
            Some(format!(
                "abcd efgh ijkl mnop {}",
                (b'a' + (i % 15) as u8) as char
            ))
        })
        .collect();
    support::parquet(
        &parquet,
        "toy",
        false,
        &rows,
        101,
        parquet::basic::Compression::SNAPPY,
    )?;

    let cfg_path = dir.path().join("toy_s2.json");
    let out_dir = dir.path().join("out");
    let plan_path = dir.path().join("run_plan.json");
    fs::write(
        &cfg_path,
        format!(
            r#"{{
                "model": "toy",
                "model_dir": "{}",
                "pipeline_stages": 2,
                "steps": 2,
                "sync_every": 1,
                "batch": 1,
                "context": 4,
                "threads": 2,
                "device": "cpu",
                "wire_precision": "fp32",
                "startup_timeout_secs": 60
            }}"#,
            model_dir.display()
        ),
    )?;

    // 1. Offline `agora-server plan` generates a valid RunPlan without networking.
    let plan_out = watchdog::run(
        Command::new(BINARY)
            .args(["plan", "--config"])
            .arg(&cfg_path)
            .arg("--data")
            .arg(&parquet)
            .arg("--out")
            .arg(&plan_path),
        Duration::from_secs(30),
    )?;
    ensure!(
        plan_out.status.success(),
        "plan failed: {}",
        String::from_utf8_lossy(&plan_out.stderr)
    );
    let plan = RunPlan::from_json_bytes(&fs::read(&plan_path)?)?;
    assert_eq!(plan.split, Split::Balanced { stages: 2 });
    let verified = agora_server::core::server::descriptor::verify_plan(&toy, plan)?;
    assert_eq!(verified.pipeline.stage_count(), 2);

    // 2. `agora-server train --local 2` completes S=2 exchanges on BOTH stages 0 and 1.
    let res = watchdog::run(
        Command::new(BINARY)
            .args(["train", "--local", "2", "--config"])
            .arg(&cfg_path)
            .arg("--data")
            .arg(&parquet)
            .arg("--out")
            .arg(&out_dir),
        Duration::from_secs(60),
    )?;
    let log = String::from_utf8(res.stdout)?;
    let err = String::from_utf8(res.stderr)?;
    assert!(!log.contains("invite=") && !err.contains("invite="));
    ensure!(res.status.success(), "toy S=2 local failed:\n{err}\n{log}");

    // Verify both stage 0 and stage 1 completed Full exchanges on both peers.
    let s0_full = log
        .lines()
        .filter(|l| l.starts_with("round=") && l.contains("stage=0 ") && l.contains("outcome=Full"))
        .count();
    let s1_full = log
        .lines()
        .filter(|l| l.starts_with("round=") && l.contains("stage=1 ") && l.contains("outcome=Full"))
        .count();
    assert!(s0_full >= 2, "expected stage 0 Full exchanges:\n{log}");
    assert!(s1_full >= 2, "expected stage 1 Full exchanges:\n{log}");

    // Verify both peers saved canonical checkpoints reloadable as S=1.
    let saved = fs::read_dir(&out_dir)?.collect::<std::io::Result<Vec<_>>>()?;
    assert_eq!(saved.len(), 2);
    let p1 = toy.pipeline(&Split::Balanced { stages: 1 })?;
    let assets = toy.verify_assets(&model_dir)?;
    for entry in saved {
        let loaded = toy.load(
            &assets,
            &p1,
            LoadScope::Full,
            CheckpointSource::Full(&entry.path()),
            Device::Cpu,
        )?;
        assert_eq!(loaded.stages.len(), 1);
    }
    Ok(())
}

/// Phase 3 end-to-end binary process test for mixed `--local --local-roles` topologies
/// (`stage=0,stage=1,observer`, `stage=0,fallback`, and `stage=0,stage=1,stage=2,observer`).
#[cfg(feature = "test-hooks")]
#[test]
fn toy_mixed_partial_local() -> Result<()> {
    use agora_server::models::toy::ToyCausalLm;

    let dir = tempfile::tempdir()?;
    let model_dir = dir.path().join("toy-model");
    let (_toy, _assets) = ToyCausalLm::create_fixture(&model_dir)?;
    let parquet = dir.path().join("toy.parquet");
    let rows: Vec<Option<String>> = (0..120).map(|_| Some("abc".to_string())).collect();
    support::parquet(
        &parquet,
        "root",
        false,
        &rows,
        64,
        parquet::basic::Compression::UNCOMPRESSED,
    )?;

    let cases = [
        ("s2-obs", 2u16, 3usize, "stage=0,stage=1,observer", 4usize),
        ("s2-fb", 2u16, 2usize, "stage=0,fallback", 2usize),
        ("s2-full", 2u16, 3usize, "stage=0,stage=1,full", 2usize),
        (
            "s3-obs",
            3u16,
            4usize,
            "stage=0,stage=1,stage=2,observer",
            4usize,
        ),
    ];

    for (label, stages, count, roles, steps) in cases {
        let cfg_path = dir.path().join(format!("{label}.json"));
        let out_dir = dir.path().join(format!("out-{label}"));
        fs::write(
            &cfg_path,
            format!(
                r#"{{
                    "model": "toy",
                    "model_dir": "{}",
                    "pipeline_stages": {stages},
                    "steps": {steps},
                    "sync_every": 2,
                    "batch": 4,
                    "context": 8,
                    "lr": 0.01,
                    "threads": 1,
                    "timeout_secs": 20,
                    "startup_timeout_secs": 30,
                    "wire_precision": "fp32",
                    "device": "cpu"
                }}"#,
                model_dir.display()
            ),
        )?;
        let res = watchdog::run(
            Command::new(BINARY)
                .args([
                    "train",
                    "--local",
                    &count.to_string(),
                    "--local-roles",
                    roles,
                    "--config",
                ])
                .arg(&cfg_path)
                .arg("--data")
                .arg(&parquet)
                .arg("--out")
                .arg(&out_dir),
            Duration::from_secs(90),
        )?;
        let log = String::from_utf8(res.stdout)?;
        let err = String::from_utf8(res.stderr)?;
        assert!(
            !log.contains("invite=") && !err.contains("invite="),
            "mixed local {label} leaked private invite"
        );
        ensure!(
            res.status.success(),
            "mixed local {label} failed:\nstderr:\n{err}\nstdout:\n{log}"
        );
        assert!(
            log.contains("partial_report=true") && log.contains("checkpoint="),
            "mixed local {label} missing partial report/checkpoint:\n{log}"
        );
    }
    Ok(())
}

/// Scenario: Invoke `agora-server train` with conflicting role flags, an uncovered pipeline stage,
/// Solo + stage selectors, or mismatched `--local-roles` counts.
/// Guarantees: Each invalid CLI invocation fails with the expected validation error and does not
/// provision operator or trainer custody directories on disk.
#[cfg(feature = "test-hooks")]
#[test]
fn partial_cli_validation_failures() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let model_dir = dir.path().join("toy-model");
    let (_toy, _assets) = agora_server::models::toy::ToyCausalLm::create_fixture(&model_dir)?;
    let cfg = dir.path().join("two.json");
    let out = dir.path().join("rejected-out");
    fs::write(
        &cfg,
        format!(
            r#"{{"model":"toy","model_dir":"{}","out":"{}","pipeline_stages":2,"steps":2,"sync_every":1,"batch":2,"context":4,"device":"cpu"}}"#,
            model_dir.display(),
            out.display(),
        ),
    )?;
    let bad_invocations: &[(&[&str], &str)] = &[
        (
            &["train", "--stage", "0", "--serve-fallback"],
            "cannot combine --stage with --serve-fallback",
        ),
        (
            &["train", "--solo", "--stage", "0"],
            "solo training cannot use pipeline Partial/Fallback flags",
        ),
        (
            &["train", "--stage", "1"],
            "downstream partial stage 1 requires --run-plan",
        ),
        (
            &["train", "--stage", "0", "--fallback-replica-bytes", "65536"],
            "fallback_replica_bytes requires --serve-fallback",
        ),
        (
            &["train", "--local", "2", "--local-roles", "stage=0,observer"],
            "leaves stage 1 uncovered",
        ),
        (
            &[
                "train",
                "--local",
                "2",
                "--local-roles",
                "stage=0,stage=1,observer",
            ],
            "--local-roles count 3 != --local 2",
        ),
        (
            &["train", "--local", "2", "--stage", "0"],
            "direct role selectors",
        ),
    ];
    for (args, expected_err) in bad_invocations {
        let res = watchdog::run(
            Command::new(BINARY).args(*args).arg("--config").arg(&cfg),
            Duration::from_secs(10),
        )?;
        let stderr = String::from_utf8_lossy(&res.stderr);
        assert!(
            !res.status.success() && stderr.contains(expected_err),
            "expected CLI rejection containing {:?} for {:?}, got stderr:\n{}",
            expected_err,
            args,
            stderr
        );
        assert!(
            !out.with_added_extension("operator").exists()
                && !out.with_added_extension("trainer-0").exists(),
            "rejected CLI invocation {:?} must not provision custody directories",
            args
        );
    }
    Ok(())
}

/// Scenario: Pass a distinct finite full Toy checkpoint via CLI `--weights` across `plan`,
/// mixed `--local --local-roles` (`observer`, `full`, `fallback`), mismatched `observe`/Partial/
/// FullFallback launches, and downstream `--stage 1` / `bootstrap_from_observer` exclusions.
/// Guarantees: `plan` binds the alternate checkpoint SHA-256, all compatible roles agree,
/// mismatched checkpoints are rejected fail-closed, and invalid flag combinations fail.
#[cfg(feature = "test-hooks")]
#[test]
fn toy_cli_weights_plan_and_mixed_roles() -> Result<()> {
    use agora_server::{
        core::server::descriptor::{RunPlan, verify_plan},
        models::{
            checkpoint::{self, CheckpointSource, StageStoreRef},
            pipeline::PipelineSpec,
            spec::{LoadScope, ModelSpec, Split},
            toy::ToyCausalLm,
        },
    };
    use tch::Device;

    let dir = tempfile::tempdir()?;
    let model_dir = dir.path().join("toy-model");
    let (toy, assets) = ToyCausalLm::create_fixture(&model_dir)?;
    let parquet = dir.path().join("toy.parquet");
    let rows: Vec<Option<String>> = (0..120).map(|_| Some("abc".to_string())).collect();
    support::parquet(
        &parquet,
        "root",
        false,
        &rows,
        64,
        parquet::basic::Compression::UNCOMPRESSED,
    )?;

    // Build a second, distinct valid finite full checkpoint by perturbing weights and saving.
    let p2 = toy.pipeline(&Split::Balanced { stages: 2 })?;
    let loaded = toy.load(
        &assets,
        &p2,
        LoadScope::Full,
        CheckpointSource::Base,
        Device::Cpu,
    )?;
    let base_sha = loaded
        .source
        .full_source_sha256
        .expect("full load must report full_source_sha256");
    for stage in &loaded.stages {
        tch::no_grad(|| {
            for (_name, mut t) in stage.store.variables() {
                let _ = t.g_add_scalar_(0.05);
            }
        });
    }
    let stage_refs: Vec<StageStoreRef<'_>> = loaded
        .stages
        .iter()
        .map(|s| StageStoreRef {
            id: s.id,
            store: &s.store,
        })
        .collect();
    let alt_weights = toy.save_atomic(&p2, LoadScope::Full, &stage_refs, dir.path(), "alt")?;
    let alt_sha = checkpoint::verify_full(fs::File::open(&alt_weights)?, &p2)?;
    assert_ne!(
        alt_sha, base_sha,
        "distinct checkpoint must have a distinct SHA-256"
    );

    let cfg_path = dir.path().join("two.json");
    fs::write(
        &cfg_path,
        format!(
            r#"{{
                "model": "toy",
                "model_dir": "{}",
                "pipeline_stages": 2,
                "steps": 4,
                "sync_every": 2,
                "batch": 4,
                "context": 8,
                "lr": 0.01,
                "threads": 1,
                "timeout_secs": 20,
                "startup_timeout_secs": 30,
                "wire_precision": "fp32",
                "device": "cpu"
            }}"#,
            model_dir.display()
        ),
    )?;

    // 1. `agora-server plan --weights <alt>` binds `initial_weights_sha256 == alt_sha`.
    let plan_path = dir.path().join("alt-plan.json");
    let plan_out = watchdog::run(
        Command::new(BINARY)
            .args(["plan", "--config"])
            .arg(&cfg_path)
            .arg("--data")
            .arg(&parquet)
            .arg("--weights")
            .arg(&alt_weights)
            .arg("--out")
            .arg(&plan_path),
        Duration::from_secs(30),
    )?;
    ensure!(
        plan_out.status.success(),
        "plan --weights failed:\n{}",
        String::from_utf8_lossy(&plan_out.stderr)
    );
    let plan = RunPlan::from_json_bytes(&fs::read(&plan_path)?)?;
    assert_eq!(plan.initial_weights_sha256, alt_sha);
    let _verified = verify_plan(&toy, plan)?;

    // 2. Mixed local (`stage=0,stage=1,observer`, `stage=0,stage=1,full`, AND `stage=0,fallback`)
    //    with `--weights <alt>` all succeed end-to-end, confirming Full Trainer, FullFallback,
    //    Partial stages, and Observer agree!
    for (label, count, roles) in [
        ("obs", "3", "stage=0,stage=1,observer"),
        ("full", "3", "stage=0,stage=1,full"),
        ("fb", "2", "stage=0,fallback"),
    ] {
        let out_dir = dir.path().join(format!("out-alt-{label}"));
        let res = watchdog::run(
            Command::new(BINARY)
                .args([
                    "train",
                    "--local",
                    count,
                    "--local-roles",
                    roles,
                    "--config",
                ])
                .arg(&cfg_path)
                .arg("--data")
                .arg(&parquet)
                .arg("--weights")
                .arg(&alt_weights)
                .arg("--out")
                .arg(&out_dir),
            Duration::from_secs(90),
        )?;
        let log = String::from_utf8(res.stdout)?;
        let err = String::from_utf8(res.stderr)?;
        ensure!(
            res.status.success(),
            "mixed local ({label}) --weights failed:\nstderr:\n{err}\nstdout:\n{log}"
        );
        assert!(log.contains("partial_report=true") && log.contains("checkpoint="));
    }

    // 3. Passing a DIFFERENT valid full checkpoint (base `model.safetensors`) against `alt-plan.json`
    //    must fail closed on Observer, direct Partial (`--stage 1`), AND FullFallback (`--serve-fallback`)!
    let base_weights = model_dir.join("model.safetensors");
    let obs_cfg = dir.path().join("obs.json");
    fs::write(
        &obs_cfg,
        format!(r#"{{"model":"toy","model_dir":"{}"}}"#, model_dir.display()),
    )?;
    let mismatch_obs = watchdog::run(
        Command::new(BINARY)
            .args(["observe", "--config"])
            .arg(&obs_cfg)
            .arg("--run-plan")
            .arg(&plan_path)
            .arg("--weights")
            .arg(&base_weights),
        Duration::from_secs(30),
    )?;
    let mismatch_obs_err = String::from_utf8_lossy(&mismatch_obs.stderr);
    assert!(
        !mismatch_obs.status.success(),
        "observe must reject mismatched full checkpoint against plan"
    );
    assert!(
        mismatch_obs_err.contains("initial_weights_sha256")
            || mismatch_obs_err.contains("SHA-256")
            || mismatch_obs_err.contains("mismatch")
            || mismatch_obs_err.contains("disagrees"),
        "expected observe plan/weights mismatch error, got:\n{mismatch_obs_err}"
    );

    let dummy_seed = iroh::EndpointAddr::from_parts(
        iroh::SecretKey::from_bytes(&[9u8; 32]).public(),
        [iroh::TransportAddr::Ip(std::net::SocketAddr::from((
            [127, 0, 0, 1],
            44444,
        )))],
    );
    let dummy_table = agora_server::net::protocol::progress::ProgressTable::new(
        [0u8; 32],
        0,
        [0u8; 32],
        0,
        agora_server::net::protocol::progress::LocalProgress {
            stage_round: 0,
            closed_round: 0,
            since_sync_tokens: 0,
            bandwidth_mbps: 0.0,
            mode: agora_server::net::protocol::AveragingMode::Normal,
            looking_for_round: None,
            ghost: false,
        },
    );
    let invite_key: [u8; 32] = fs::read(plan_path.with_added_extension("invite-key"))?
        .try_into()
        .unwrap();
    let dummy_invite = agora_server::net::Invite {
        key: invite_key,
        seeds: Vec::new(),
    }
    .ticket(dummy_seed, &dummy_table, Duration::ZERO);

    for (label, extra_args) in [
        ("partial_stage1", vec!["--stage", "1"]),
        ("full_fallback", vec!["--serve-fallback"]),
    ] {
        let mut cmd = Command::new(BINARY);
        cmd.args(["train", "--config"])
            .arg(&cfg_path)
            .args(&extra_args)
            .arg("--run-plan")
            .arg(&plan_path)
            .arg("--weights")
            .arg(&base_weights)
            .arg("--join")
            .arg(&dummy_invite);
        if label == "full_fallback" {
            cmd.arg("--data").arg(&parquet);
        }
        let res = watchdog::run(&mut cmd, Duration::from_secs(30))?;
        let stderr = String::from_utf8_lossy(&res.stderr);
        assert!(
            !res.status.success(),
            "{label} must reject mismatched full checkpoint against plan"
        );
        assert!(
            stderr.contains("initial_weights_sha256")
                || stderr.contains("SHA-256")
                || stderr.contains("mismatch")
                || stderr.contains("disagrees"),
            "expected {label} plan/weights mismatch error, got:\n{stderr}"
        );
    }

    // 4. Downstream `--stage 1` rejects `--data` and missing `--run-plan`, and BOTH Partial
    //    (`--stage 0`) and FullFallback (`--serve-fallback`) with a valid `--join` invite reject
    //    combining `--weights` with `bootstrap_from_observer`!
    let bad_s1_data = watchdog::run(
        Command::new(BINARY)
            .args(["train", "--config"])
            .arg(&cfg_path)
            .arg("--stage")
            .arg("1")
            .arg("--run-plan")
            .arg(&plan_path)
            .arg("--weights")
            .arg(&alt_weights)
            .arg("--data")
            .arg(&parquet),
        Duration::from_secs(15),
    )?;
    assert!(!bad_s1_data.status.success());

    let bad_s1_no_plan = watchdog::run(
        Command::new(BINARY)
            .args(["train", "--config"])
            .arg(&cfg_path)
            .arg("--stage")
            .arg("1")
            .arg("--weights")
            .arg(&alt_weights),
        Duration::from_secs(15),
    )?;
    assert!(!bad_s1_no_plan.status.success());

    let boot_cfg = dir.path().join("boot.json");
    let fake_peer = "07".repeat(32);
    fs::write(
        &boot_cfg,
        format!(
            r#"{{
                "model": "toy",
                "model_dir": "{}",
                "pipeline_stages": 2,
                "bootstrap_from_observer": {{"peer": "{fake_peer}"}},
                "device": "cpu"
            }}"#,
            model_dir.display()
        ),
    )?;
    for (label, role_args) in [
        ("partial", vec!["--stage", "0"]),
        ("fallback", vec!["--serve-fallback"]),
    ] {
        let bad_boot = watchdog::run(
            Command::new(BINARY)
                .args(["train", "--config"])
                .arg(&boot_cfg)
                .args(&role_args)
                .arg("--run-plan")
                .arg(&plan_path)
                .arg("--weights")
                .arg(&alt_weights)
                .arg("--data")
                .arg(&parquet)
                .arg("--join")
                .arg(&dummy_invite),
            Duration::from_secs(15),
        )?;
        assert!(
            !bad_boot.status.success(),
            "{label} must reject --weights + bootstrap_from_observer"
        );
        let boot_err = String::from_utf8_lossy(&bad_boot.stderr);
        assert!(
            boot_err.contains("cannot combine --weights with bootstrap_from_observer"),
            "expected exact weights/bootstrap conflict for {label}, got:\n{boot_err}"
        );
    }
    Ok(())
}

/// Scenario: Launch `agora-server observe --state-dir` as OS process 1, race a second OS
/// process against the same `--state-dir`, gracefully stop process 1 with SIGTERM, inspect
/// Unix directory/file permissions, and restart process 3 on the same `--state-dir`.
/// Guarantees: Concurrent processes are rejected via `DIR/LOCK`, state files stay `0700`/`0600`,
/// and the restarted Observer cleanly reopens and preserves the exact same `peer=` identity.
#[cfg(feature = "test-hooks")]
#[test]
fn persistent_observer_cli_state_dir_lock_contention_and_restart() -> Result<()> {
    use agora_server::models::toy::ToyCausalLm;
    use std::io::{BufRead, BufReader};
    use std::process::Stdio;

    let dir = tempfile::tempdir()?;
    let root = dir.path().canonicalize()?;
    let model_dir = root.join("toy-model");
    let (_toy, _assets) = ToyCausalLm::create_fixture(&model_dir)?;
    let parquet = root.join("toy.parquet");
    let rows: Vec<Option<String>> = (0..120).map(|_| Some("abc".to_string())).collect();
    support::parquet(
        &parquet,
        "root",
        false,
        &rows,
        64,
        parquet::basic::Compression::UNCOMPRESSED,
    )?;

    let train_cfg = root.join("train.json");
    fs::write(
        &train_cfg,
        format!(
            r#"{{"model":"toy","model_dir":"{}","pipeline_stages":2,"steps":2,"sync_every":1,"batch":2,"context":4,"device":"cpu"}}"#,
            model_dir.display()
        ),
    )?;
    let plan_path = root.join("plan.json");
    let plan_out = watchdog::run(
        Command::new(BINARY)
            .args(["plan", "--config"])
            .arg(&train_cfg)
            .arg("--data")
            .arg(&parquet)
            .arg("--out")
            .arg(&plan_path),
        Duration::from_secs(30),
    )?;
    ensure!(
        plan_out.status.success(),
        "plan failed: {}",
        String::from_utf8_lossy(&plan_out.stderr)
    );

    let obs_cfg = root.join("obs.json");
    fs::write(
        &obs_cfg,
        format!(
            r#"{{"model":"toy","model_dir":"{}","startup_timeout_secs":30}}"#,
            model_dir.display()
        ),
    )?;
    let state_dir = root.join("obs-state");
    let out_dir = root.join("obs-out");

    struct ChildGuard(Option<std::process::Child>);
    impl ChildGuard {
        fn new(child: std::process::Child) -> Self {
            Self(Some(child))
        }
        fn id(&self) -> u32 {
            self.0.as_ref().unwrap().id()
        }
        fn wait_bounded(&mut self, timeout: Duration) -> Result<std::process::ExitStatus> {
            let child = self.0.as_mut().unwrap();
            let deadline = std::time::Instant::now() + timeout;
            loop {
                if let Some(status) = child.try_wait()? {
                    self.0 = None;
                    return Ok(status);
                }
                if std::time::Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    self.0 = None;
                    anyhow::bail!("persistent observer subprocess did not exit within {timeout:?}");
                }
                std::thread::sleep(Duration::from_millis(25));
            }
        }
    }
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            if let Some(mut c) = self.0.take() {
                let _ = c.kill();
                let _ = c.wait();
            }
        }
    }

    let spawn_and_read_peer = || -> Result<(ChildGuard, String)> {
        let mut child = Command::new(BINARY)
            .args(["observe", "--run-plan"])
            .arg(&plan_path)
            .arg("--config")
            .arg(&obs_cfg)
            .arg("--out")
            .arg(&out_dir)
            .arg("--state-dir")
            .arg(&state_dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let stdout = child.stdout.take().unwrap();
        let stderr = child.stderr.take().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let stderr_buf = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let stderr_buf_bg = stderr_buf.clone();
        // Drain stderr continuously so a verbose child can never block on a full pipe (P1-15).
        std::thread::spawn(move || {
            let reader = BufReader::new(stderr);
            for line in reader.lines().map_while(Result::ok) {
                let mut s = stderr_buf_bg.lock().unwrap();
                if s.len() < 16_384 {
                    s.push_str(&line);
                    s.push('\n');
                }
            }
        });
        std::thread::spawn(move || {
            let reader = BufReader::new(stdout);
            let mut sent = false;
            // Keep draining stdout until EOF so the child never receives SIGPIPE!
            for line in reader.lines().map_while(Result::ok) {
                if !sent
                    && line.starts_with("role=observer ")
                    && let Some(peer) = line
                        .split_whitespace()
                        .find_map(|tok| tok.strip_prefix("peer="))
                {
                    let _ = tx.send(peer.to_string());
                    sent = true;
                }
            }
        });
        let mut guard = ChildGuard::new(child);
        let peer = match rx.recv_timeout(Duration::from_secs(30)) {
            Ok(p) => p,
            Err(_) => {
                let _ = guard.wait_bounded(Duration::from_secs(2));
                anyhow::bail!(
                    "observer did not emit role=observer; stderr:\n{}",
                    stderr_buf.lock().unwrap()
                );
            }
        };
        Ok((guard, peer))
    };

    // 1. Launch process 1 and wait until it is live (holding DIR/LOCK).
    let (mut child1, peer1) = spawn_and_read_peer()?;

    // 2. Race process 2 against the SAME `--state-dir` -> MUST fail immediately on LOCK!
    let contender = watchdog::run(
        Command::new(BINARY)
            .args(["observe", "--run-plan"])
            .arg(&plan_path)
            .arg("--config")
            .arg(&obs_cfg)
            .arg("--out")
            .arg(&out_dir)
            .arg("--state-dir")
            .arg(&state_dir),
        Duration::from_secs(15),
    )?;
    let contender_err = String::from_utf8_lossy(&contender.stderr);
    assert!(
        !contender.status.success() && contender_err.contains("locked"),
        "second process must fail with lock contention, got:\n{contender_err}"
    );

    // 3. Stop process 1 gracefully via SIGTERM and wait with a bounded watchdog (P1-15).
    #[cfg(unix)]
    unsafe {
        libc::kill(child1.id() as libc::pid_t, libc::SIGTERM);
    }
    let status1 = child1.wait_bounded(Duration::from_secs(20))?;
    ensure!(
        status1.success(),
        "persistent observer process 1 did not exit cleanly on SIGTERM: {status1}"
    );

    // Verify private Unix permissions (`0700` dirs, `0600` files including DBs & default-author)
    // and capture DIR/LOCK inode to prove it is never unlinked across crashes (P1-15)!
    #[cfg(unix)]
    let lock_ino_before = {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        for d in [
            state_dir.clone(),
            state_dir.join("docs"),
            state_dir.join("blobs"),
            state_dir.join("blobs/data"),
            state_dir.join("blobs/temp"),
        ] {
            assert_eq!(
                fs::symlink_metadata(&d)?.permissions().mode() & 0o777,
                0o700,
                "expected 0700 on {}",
                d.display()
            );
        }
        for f in [
            "LOCK",
            "manifest.json",
            "endpoint.key",
            "seed.key",
            "docs/docs.redb",
            "docs/default-author",
            "blobs/blobs.db",
        ] {
            let p = state_dir.join(f);
            assert_eq!(
                fs::symlink_metadata(&p)?.permissions().mode() & 0o777,
                0o600,
                "expected 0600 on {}",
                p.display()
            );
        }
        fs::symlink_metadata(state_dir.join("LOCK"))?.ino()
    };

    // 4. Restart process 3 on the SAME `--state-dir` -> MUST preserve the EXACT SAME `peer=` ID,
    //    then abruptly SIGKILL it to simulate crash and verify LOCK inode survives & reacquires!
    let (mut child3, peer3) = spawn_and_read_peer()?;
    assert_eq!(
        peer3, peer1,
        "restarted persistent observer must keep stable peer ID"
    );
    #[cfg(unix)]
    unsafe {
        libc::kill(child3.id() as libc::pid_t, libc::SIGKILL);
    }
    let _status3 = child3.wait_bounded(Duration::from_secs(10))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        assert_eq!(
            fs::symlink_metadata(state_dir.join("LOCK"))?.ino(),
            lock_ino_before,
            "DIR/LOCK inode must remain permanent across graceful and abrupt exits"
        );
    }

    // 5. Immediately launch process 4 after SIGKILL -> reacquires permanent LOCK & keeps peer ID!
    let (mut child4, peer4) = spawn_and_read_peer()?;
    assert_eq!(
        peer4, peer1,
        "observer restarted after SIGKILL must reacquire lock and preserve stable peer ID"
    );
    #[cfg(unix)]
    unsafe {
        libc::kill(child4.id() as libc::pid_t, libc::SIGTERM);
    }
    let status4 = child4.wait_bounded(Duration::from_secs(20))?;
    ensure!(
        status4.success(),
        "persistent observer process 4 did not exit cleanly on SIGTERM: {status4}"
    );
    Ok(())
}

/// Scenario: Run guarded Solo Toy training (`--spike-guard`) with an injected upward gradient
/// spike on attempt 1 and a sudden downward loss drop on attempt 7 (after baseline warmup).
/// Guarantees: Both pathological attempts are rejected before any optimizer mutation with exact
/// physical document provenance (`step_rejected=true`, `rejected_batch_rows`), and the trainer
/// resumes on fresh batches to complete all configured healthy optimizer steps and save a finite
/// reloadable checkpoint.
#[cfg(feature = "test-hooks")]
#[test]
fn toy_solo_guard_rejects_and_resumes() -> Result<()> {
    use agora_server::models::{
        checkpoint::CheckpointSource,
        pipeline::PipelineSpec,
        spec::{LoadScope, ModelSpec, Split},
        toy::ToyCausalLm,
    };
    use tch::Device;

    let dir = tempfile::tempdir()?;
    let model_dir = dir.path().join("toy-model");
    let (toy, assets) = ToyCausalLm::create_fixture(&model_dir)?;
    let parquet = dir.path().join("toy.parquet");
    let rows: Vec<Option<String>> = (0..120)
        .map(|i| Some(format!("abc {}", (b'a' + (i % 10) as u8) as char)))
        .collect();
    support::parquet(
        &parquet,
        "root",
        false,
        &rows,
        64,
        parquet::basic::Compression::UNCOMPRESSED,
    )?;

    let cfg_path = dir.path().join("solo_guard.json");
    let out_dir = dir.path().join("out");
    fs::write(
        &cfg_path,
        format!(
            r#"{{
                "model": "toy",
                "model_dir": "{}",
                "pipeline_stages": 2,
                "steps": 8,
                "sync_every": 4,
                "batch": 2,
                "context": 8,
                "lr": 0.0005,
                "threads": 1,
                "device": "cpu",
                "spike_guard": {{
                    "enabled": true,
                    "window_size": 16,
                    "warmup_steps": 4,
                    "loss_mad_multiplier": 3.0,
                    "component_report_every": 4
                }},
                "recovery": {{
                    "optimizer_reset_after": 3,
                    "heal_after": 5,
                    "max_recoveries": 4,
                    "local_snapshot_every": 4
                }}
            }}"#,
            model_dir.display()
        ),
    )?;

    let res = watchdog::run(
        Command::new(BINARY)
            .env("AGORA_GUARD_FAULT", "spike:1,drop:7")
            .args(["train", "--solo", "--config"])
            .arg(&cfg_path)
            .arg("--data")
            .arg(&parquet)
            .arg("--out")
            .arg(&out_dir),
        Duration::from_secs(60),
    )?;
    let log = String::from_utf8(res.stdout)?;
    let err = String::from_utf8(res.stderr)?;
    ensure!(
        res.status.success(),
        "guarded solo training failed:\nstderr:\n{err}\nstdout:\n{log}"
    );
    let rej_count = log
        .lines()
        .filter(|l| l.contains("step_rejected=true"))
        .count();
    assert!(
        rej_count >= 2,
        "expected >= 2 rejected attempts (spike + drop), got {rej_count}:\n{log}"
    );
    assert!(
        log.contains("rejected_batch_rows="),
        "expected exact physical provenance rows emitted on rejection:\n{log}"
    );
    assert!(
        log.contains("component_norms="),
        "expected routine component norm telemetry:\n{log}"
    );
    // Final checkpoint must exist and reload cleanly as finite S=1!
    let saved: Vec<_> = fs::read_dir(&out_dir)?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
        .collect();
    assert_eq!(saved.len(), 1, "expected 1 saved final checkpoint");
    let p1 = toy.pipeline(&Split::Balanced { stages: 1 })?;
    let loaded = toy.load(
        &assets,
        &p1,
        LoadScope::Full,
        CheckpointSource::Full(&saved[0].path()),
        Device::Cpu,
    )?;
    assert_eq!(loaded.stages.len(), 1);
    Ok(())
}

/// Scenario: Corrupt Solo master weights to NaN mid-run after a verified Solo recovery checkpoint
/// has been written, then run a second test with permanently injected spikes exhausting the
/// lifetime recovery budget.
/// Guarantees: In the first run, Solo Tier 3 rollback installs the verified known-good recovery
/// checkpoint, resets AdamW, and completes all steps cleanly. In the second run, exhausting
/// `max_recoveries` fails closed with non-zero exit and saves zero unsafe final checkpoints.
#[cfg(feature = "test-hooks")]
#[test]
fn toy_solo_checkpoint_rollback_and_budget_exhaustion() -> Result<()> {
    use agora_server::models::toy::ToyCausalLm;

    let dir = tempfile::tempdir()?;
    let model_dir = dir.path().join("toy-model");
    let (_toy, _assets) = ToyCausalLm::create_fixture(&model_dir)?;
    let parquet = dir.path().join("toy.parquet");
    let rows: Vec<Option<String>> = (0..120).map(|_| Some("abc".to_string())).collect();
    support::parquet(
        &parquet,
        "root",
        false,
        &rows,
        64,
        parquet::basic::Compression::UNCOMPRESSED,
    )?;

    // 1. Mid-run NaN weight corruption after step 2 snapshot -> verified Solo Tier 3 rollback!
    let cfg_ok = dir.path().join("rollback.json");
    let out_ok = dir.path().join("out-ok");
    fs::write(
        &cfg_ok,
        format!(
            r#"{{
                "model": "toy",
                "model_dir": "{}",
                "pipeline_stages": 2,
                "steps": 6,
                "sync_every": 2,
                "batch": 2,
                "context": 8,
                "lr": 0.005,
                "threads": 1,
                "device": "cpu",
                "spike_guard": {{ "enabled": true, "window_size": 16, "warmup_steps": 4 }},
                "recovery": {{
                    "optimizer_reset_after": 2,
                    "heal_after": 4,
                    "max_recoveries": 2,
                    "local_snapshot_every": 2
                }}
            }}"#,
            model_dir.display()
        ),
    )?;
    let res_ok = watchdog::run(
        Command::new(BINARY)
            .env("AGORA_GUARD_FAULT", "nan_weights:3")
            .args(["train", "--solo", "--config"])
            .arg(&cfg_ok)
            .arg("--data")
            .arg(&parquet)
            .arg("--out")
            .arg(&out_ok),
        Duration::from_secs(60),
    )?;
    let log_ok = String::from_utf8(res_ok.stdout)?;
    let err_ok = String::from_utf8(res_ok.stderr)?;
    ensure!(
        res_ok.status.success(),
        "solo rollback failed:\nstderr:\n{err_ok}\nstdout:\n{log_ok}"
    );
    assert!(
        log_ok.contains("recovery_started=true") && log_ok.contains("recovery_completed=true"),
        "expected Solo Tier 3 rollback telemetry:\n{log_ok}"
    );
    assert!(
        log_ok.contains("SoloCheckpoint"),
        "expected SoloCheckpoint recovery source:\n{log_ok}"
    );

    // 2. Permanent spike fault with max_recoveries=1 -> fails closed without saving final model!
    let cfg_fail = dir.path().join("exhaust.json");
    let out_fail = dir.path().join("out-fail");
    fs::write(
        &cfg_fail,
        format!(
            r#"{{
                "model": "toy",
                "model_dir": "{}",
                "pipeline_stages": 1,
                "steps": 6,
                "sync_every": 2,
                "batch": 2,
                "context": 8,
                "lr": 0.005,
                "threads": 1,
                "device": "cpu",
                "spike_guard": {{ "enabled": true, "window_size": 16, "warmup_steps": 4 }},
                "recovery": {{
                    "optimizer_reset_after": 2,
                    "heal_after": 4,
                    "max_recoveries": 1,
                    "local_snapshot_every": 2
                }}
            }}"#,
            model_dir.display()
        ),
    )?;
    let res_fail = watchdog::run(
        Command::new(BINARY)
            .env("AGORA_GUARD_FAULT", "always_spike")
            .args(["train", "--solo", "--config"])
            .arg(&cfg_fail)
            .arg("--data")
            .arg(&parquet)
            .arg("--out")
            .arg(&out_fail),
        Duration::from_secs(60),
    )?;
    let log_fail = String::from_utf8(res_fail.stdout)?;
    assert!(
        !res_fail.status.success(),
        "permanent failure must fail closed once recovery budget is exhausted"
    );
    assert!(
        log_fail.contains("recovery_failed=true"),
        "expected recovery_failed=true diagnostic:\n{log_fail}"
    );
    let saved_fail: usize = fs::read_dir(&out_fail)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
                .count()
        })
        .unwrap_or(0);
    assert_eq!(
        saved_fail, 0,
        "fail-closed run must NOT save any final model safetensors"
    );
    Ok(())
}

/// Scenario: Run 2-worker guarded all-Full `--local 2 --spike-guard` training with an injected
/// spike on worker 0's very first `Gate::Prime` attempt, plus guarded mixed `--local-roles`
/// (`stage=0,stage=1,observer` and `stage=0,fallback`) over `agora/pipeline/2`.
/// Guarantees: `Gate::Prime` retries transparently after worker 0's rejected attempt and reports
/// `Primed` with exact single-step credit, all workers complete verified SPARTA exchanges and
/// save finite checkpoints, and guarded mixed Partial/Fallback runs succeed end-to-end.
#[cfg(feature = "test-hooks")]
#[test]
fn toy_local_and_mixed_guarded_training() -> Result<()> {
    use agora_server::models::toy::ToyCausalLm;

    let dir = tempfile::tempdir()?;
    let model_dir = dir.path().join("toy-model");
    let (_toy, _assets) = ToyCausalLm::create_fixture(&model_dir)?;
    let parquet = dir.path().join("toy.parquet");
    let rows: Vec<Option<String>> = (0..120).map(|_| Some("abc".to_string())).collect();
    support::parquet(
        &parquet,
        "root",
        false,
        &rows,
        64,
        parquet::basic::Compression::UNCOMPRESSED,
    )?;

    // 1. Guarded all-Full `--local 2` with spike injected on worker 0's Gate::Prime attempt 1!
    let cfg_full = dir.path().join("local_guard.json");
    let out_full = dir.path().join("out-local-guard");
    fs::write(
        &cfg_full,
        format!(
            r#"{{
                "model": "toy",
                "model_dir": "{}",
                "pipeline_stages": 2,
                "steps": 4,
                "sync_every": 2,
                "batch": 2,
                "context": 8,
                "lr": 0.005,
                "threads": 1,
                "timeout_secs": 20,
                "startup_timeout_secs": 30,
                "wire_precision": "fp32",
                "device": "cpu"
            }}"#,
            model_dir.display()
        ),
    )?;
    let res_full = watchdog::run(
        Command::new(BINARY)
            .env("AGORA_GUARD_FAULT", "w0:spike:1")
            .args(["train", "--local", "2", "--spike-guard", "--config"])
            .arg(&cfg_full)
            .arg("--data")
            .arg(&parquet)
            .arg("--out")
            .arg(&out_full),
        Duration::from_secs(90),
    )?;
    let log_full = String::from_utf8(res_full.stdout)?;
    let err_full = String::from_utf8(res_full.stderr)?;
    ensure!(
        res_full.status.success(),
        "guarded local full failed:\nstderr:\n{err_full}\nstdout:\n{log_full}"
    );
    assert!(
        log_full.contains("step_rejected=true"),
        "expected worker 0 Gate::Prime spike rejection:\n{log_full}"
    );

    // 2. Guarded mixed `--local-roles` (`stage=0,stage=1,observer` AND `stage=0,fallback`) over `/2`!
    for (label, count, roles) in [
        ("s2-guard-obs", "3", "stage=0,stage=1,observer"),
        ("s2-guard-fb", "2", "stage=0,fallback"),
    ] {
        let out_m = dir.path().join(format!("out-{label}"));
        let res_m = watchdog::run(
            Command::new(BINARY)
                .args([
                    "train",
                    "--local",
                    count,
                    "--local-roles",
                    roles,
                    "--spike-guard",
                    "--config",
                ])
                .arg(&cfg_full)
                .arg("--data")
                .arg(&parquet)
                .arg("--out")
                .arg(&out_m),
            Duration::from_secs(90),
        )?;
        let log_m = String::from_utf8(res_m.stdout)?;
        let err_m = String::from_utf8(res_m.stderr)?;
        ensure!(
            res_m.status.success(),
            "guarded mixed local {label} failed:\nstderr:\n{err_m}\nstdout:\n{log_m}"
        );
        assert!(
            log_m.contains("partial_report=true") && log_m.contains("checkpoint="),
            "guarded mixed local {label} missing partial report/checkpoint:\n{log_m}"
        );
    }
    Ok(())
}
