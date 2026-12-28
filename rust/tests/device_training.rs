//! Explicit device qualification. The requested backend must execute the full workload.
use agora_server::{
    core::{optimization::optimizer_sparta_async_nstep::optimize, server::device::DevicePolicy},
    models::olmicro::{Olmicro, save_atomic},
    tch::{SnapshotKey, Sparta, WireCodec, WirePrecision},
};
use anyhow::{Result, ensure};
use std::{path::Path, time::Instant};
use tch::{
    Device, Kind, Tensor,
    nn::{self, OptimizerConfig},
};
#[test]
fn cpu_capability_probe() -> Result<()> {
    assert_eq!(DevicePolicy::Cpu.resolve(0)?, Device::Cpu);
    assert_eq!(DevicePolicy::Auto.resolve(usize::MAX)?, Device::Cpu);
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
    let d = policy.resolve(0)?;
    ensure!(d == expected, "unexpected backend");
    let dir = Path::new("models/olmicro-275m-base");
    let tmp = tempfile::tempdir()?;
    for n in [65, 1024] {
        let start = Instant::now();
        let tokens = Tensor::arange(n + 1, (Kind::Int64, Device::Cpu)).view([1, n + 1]);
        let x = tokens.narrow(1, 0, n);
        let y = tokens.narrow(1, 1, n);
        let (reference, grad, mask) = {
            let cpu = Olmicro::load(dir, Device::Cpu, None)?;
            let loss = cpu.model.backward_chunked_loss(&x, &y, 256)?;
            let grad = cpu.store.variables()["lm_head.weight"]
                .grad()
                .narrow(0, 1, 4)
                .copy();
            let mut s = Sparta::new(&cpu.store, 1337)?;
            let mask = s.snapshot(key(&s))?;
            (loss.double_value(&[]), grad, mask)
        };
        let model = Olmicro::load(dir, d, None)?;
        ensure!(
            model.store.variables().values().all(|p| p.device() == d),
            "CPU fallback"
        );
        let mut opt = nn::AdamW::default().build(&model.store, 0.0001)?;
        let (x, y) = (x.to_device(d), y.to_device(d));
        #[cfg(feature = "test-hooks")]
        model.model.verify_layer_four_cut(&x, &y)?;
        let mut s = Sparta::new(&model.store, 1337)?;
        assert_eq!(s.snapshot(key(&s))?.values(), mask.values());
        drop(mask);
        let loss = model
            .model
            .backward_chunked_loss(&x, &y, 256)?
            .double_value(&[]);
        ensure!(
            (loss - reference).abs() <= 1e-4 + 1e-3 * reference.abs(),
            "loss mismatch"
        );
        assert!(
            model.store.variables()["lm_head.weight"]
                .grad()
                .narrow(0, 1, 4)
                .to_device(Device::Cpu)
                .allclose(&grad, 1e-3, 1e-4, false)
        );
        #[cfg(feature = "test-hooks")]
        use agora_server::core::optimization::optimizer_sparta_async_nstep::status_reads;
        #[cfg(feature = "test-hooks")]
        let before = status_reads();
        optimize(&model.model, &mut opt, &x, &y, 1)?;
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
        optimize(&model.model, &mut opt, &x, &y, 2)?;
        #[cfg(feature = "test-hooks")]
        assert_eq!(status_reads() - before, 2);
        let means = worker.join().unwrap();
        assert_eq!(s.apply_chunks(&saved, k, &means)?, k.partition_elems);
        let eval = || tch::no_grad(|| model.model.loss(&x, &y).double_value(&[]));
        let after = eval();
        ensure!(after.is_finite(), "invalid model");
        let file = save_atomic(&model.store, tmp.path(), "device")?;
        drop(opt);
        drop(s);
        drop(model);
        let loaded = Olmicro::load(dir, d, Some(&file))?;
        let val = tch::no_grad(|| loaded.model.loss(&x, &y).double_value(&[]));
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
