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

/// Fast CI multi-stage (`pipeline_stages: 2`) local pair test using `ToyCausalLm`
/// (zero 275M weight download required) plus offline `agora-server plan` verification.
#[cfg(feature = "test-hooks")]
#[test]
fn toy_two_stage_local_pair_and_offline_plan() -> Result<()> {
    use agora_server::{core::RunPlanV1, models::toy::ToyCausalLm};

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

    // 1. Offline `agora-server plan` generates a valid RunPlanV1 without networking.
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
    let plan = RunPlanV1::from_json_bytes(&fs::read(&plan_path)?)?;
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

/// Phase 3 CLI validation negative tests (conflicting role flags, uncovered stage, Solo + stage).
#[cfg(feature = "test-hooks")]
#[test]
fn partial_cli_validation_failures() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let model_dir = dir.path().join("toy-model");
    let (_toy, _assets) = agora_server::models::toy::ToyCausalLm::create_fixture(&model_dir)?;
    let cfg = dir.path().join("two.json");
    fs::write(
        &cfg,
        format!(
            r#"{{"model":"toy","model_dir":"{}","pipeline_stages":2,"steps":2,"sync_every":1,"batch":2,"context":4,"device":"cpu"}}"#,
            model_dir.display()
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
    }
    Ok(())
}
