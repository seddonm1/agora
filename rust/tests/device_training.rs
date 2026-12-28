//! Explicit device qualification. The requested backend must execute the full workload.
use agora_server::{
    core::{
        optimization::optimizer_sparta_async_nstep::optimize_pipeline, server::device::DevicePolicy,
    },
    models::{
        checkpoint::{CheckpointSource, StageStoreRef},
        loss::DEFAULT_LOSS_CHUNK_TOKENS,
        olmicro::Olmicro,
        pipeline::{PipelineSpec, backward_pipeline, evaluate_pipeline},
        spec::{LoadScope, ModelSpec, Split},
        stage::LossOptions,
    },
    tch::{SnapshotKey, Sparta, WireCodec, WirePrecision},
};
use anyhow::{Result, ensure};
use std::{
    num::{NonZeroU32, NonZeroU64},
    path::Path,
    time::Instant,
};
use tch::{
    Device, Kind, Tensor,
    nn::{self, OptimizerConfig},
};
#[test]
fn cpu_capability_probe() -> Result<()> {
    assert_eq!(DevicePolicy::Cpu.resolve(0, &Olmicro)?, Device::Cpu);
    assert_eq!(
        DevicePolicy::Auto.resolve(usize::MAX, &Olmicro)?,
        Device::Cpu
    );
    Ok(())
}
#[test]
#[ignore = "requires pinned weights and AGORA_TEST_DEVICE on a designated runner"]
fn explicit_training_profile() -> Result<()> {
    tch::set_num_threads(3);
    let requested = std::env::var("AGORA_TEST_DEVICE")?;
    let policy = requested.parse::<DevicePolicy>()?;
    let expected = match policy {
        DevicePolicy::Cpu => Device::Cpu,
        DevicePolicy::Mps => Device::Mps,
        DevicePolicy::Cuda(n) => Device::Cuda(n),
        DevicePolicy::Auto => anyhow::bail!("explicit backend required"),
    };
    let d = policy.resolve(0, &Olmicro)?;
    ensure!(d == expected, "unexpected backend");
    let dir = Path::new("models/olmicro-275m-base");
    let assets = Olmicro.verify_assets(dir)?;
    let pipeline = Olmicro.pipeline(&Split::Balanced { stages: 1 })?;
    let chunk = NonZeroU32::new(DEFAULT_LOSS_CHUNK_TOKENS).unwrap();
    let tmp = tempfile::tempdir()?;
    for n in [65, 1024] {
        let start = Instant::now();
        let tokens = Tensor::arange(n + 1, (Kind::Int64, Device::Cpu)).view([1, n + 1]);
        let x = tokens.narrow(1, 0, n);
        let y = tokens.narrow(1, 1, n);
        let (reference, grad, mask) = {
            let cpu = Olmicro.load(
                &assets,
                &pipeline,
                LoadScope::Full,
                CheckpointSource::Base,
                Device::Cpu,
            )?;
            let s0 = &cpu.stages[0];
            let modules = [&s0.module];
            let loss_opts = LossOptions {
                chunk_tokens: chunk,
                normalization_tokens: NonZeroU64::new(y.numel() as u64).unwrap(),
            };
            let loss = backward_pipeline(&modules, &x, &y, loss_opts)?;
            let grad = s0.store.variables()["lm_head.weight"]
                .grad()
                .narrow(0, 1, 4)
                .copy();
            let mut s = Sparta::new(&s0.store, 1337)?;
            let mask = s.snapshot(key(&s))?;
            (loss.double_value(&[]), grad, mask)
        };
        let model = Olmicro.load(
            &assets,
            &pipeline,
            LoadScope::Full,
            CheckpointSource::Base,
            d,
        )?;
        let s0 = &model.stages[0];
        ensure!(
            s0.store.variables().values().all(|p| p.device() == d),
            "CPU fallback"
        );
        let mut opt = nn::AdamW::default().build(&s0.store, 0.0001)?;
        let (x, y) = (x.to_device(d), y.to_device(d));
        let mut s = Sparta::new(&s0.store, 1337)?;
        assert_eq!(s.snapshot(key(&s))?.values(), mask.values());
        drop(mask);
        let modules = [&s0.module];
        let loss_opts = LossOptions {
            chunk_tokens: chunk,
            normalization_tokens: NonZeroU64::new(y.numel() as u64).unwrap(),
        };
        let loss = backward_pipeline(&modules, &x, &y, loss_opts)?.double_value(&[]);
        ensure!(
            (loss - reference).abs() <= 1e-4 + 1e-3 * reference.abs(),
            "loss mismatch"
        );
        assert!(
            s0.store.variables()["lm_head.weight"]
                .grad()
                .narrow(0, 1, 4)
                .to_device(Device::Cpu)
                .allclose(&grad, 1e-3, 1e-4, false)
        );
        #[cfg(feature = "test-hooks")]
        use agora_server::core::optimization::optimizer_sparta_async_nstep::status_reads;
        #[cfg(feature = "test-hooks")]
        let before = status_reads();
        let mut opts = [&mut opt];
        optimize_pipeline(&modules, &mut opts, &x, &y, 1)?;
        let k = key(&s);
        let saved = s.snapshot(k)?;
        let remote = saved.clone();
        let worker = std::thread::spawn(move || {
            remote
                .values()
                .chunks(524288)
                .map(|v| Some(v.iter().map(|x| x + 0.00001).collect()))
                .collect::<Vec<_>>()
        });
        optimize_pipeline(&modules, &mut opts, &x, &y, 2)?;
        #[cfg(feature = "test-hooks")]
        assert_eq!(status_reads() - before, 2);
        let means = worker.join().unwrap();
        assert_eq!(s.apply_chunks(&saved, k, &means)?, k.partition_elems);
        let eval = || -> Result<f64> {
            let _ng = tch::no_grad_guard();
            Ok(evaluate_pipeline(&modules, &x, &y, chunk)?.double_value(&[]))
        };
        let after = eval()?;
        ensure!(after.is_finite(), "invalid model");
        let stores = [StageStoreRef {
            id: 0,
            store: &s0.store,
        }];
        let file =
            Olmicro.save_atomic(&pipeline, LoadScope::Full, &stores, tmp.path(), "device")?;
        drop(opt);
        drop(s);
        drop(model);
        let loaded = Olmicro.load(
            &assets,
            &pipeline,
            LoadScope::Full,
            CheckpointSource::Full(&file),
            d,
        )?;
        let loaded_modules = [&loaded.stages[0].module];
        let val =
            tch::no_grad(|| evaluate_pipeline(&loaded_modules, &x, &y, chunk))?.double_value(&[]);
        assert!((after - val).abs() <= 1e-5 * val.abs().max(1.));
        println!(
            "device={d:?} context={n} steps=2 elapsed={:?} loss={loss} val={val} selected={}",
            start.elapsed(),
            k.partition_elems
        );
    }
    Ok(())
}
fn key(s: &Sparta) -> SnapshotKey {
    SnapshotKey {
        run: [1; 32],
        stage: 0,
        round: 1,
        group: [3; 16],
        layout: s.layout_fingerprint(),
        codec: WireCodec::ExpSplitZstd(WirePrecision::Fp24),
        partition_elems: s.partition_len(1),
        chunk_elems: 524288,
    }
}
