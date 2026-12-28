//! Release-only multi-process loopback measurements. No synthetic transport.
use agora_server::{
    net::{
        Transport,
        protocol::{matchmaking::RoundLimits, progress::LocalProgress},
    },
    tch::{Sparta, WireCodec, WirePrecision},
};
use anyhow::{Context, Result, ensure};
use futures_util::future::try_join_all;
use iroh::EndpointAddr;
use std::{process::Stdio, time::Duration};
use tch::{Device, nn};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::Command,
    time::{Instant, timeout},
};
const PARTITION: usize = 27 * 2048;
async fn child(index: usize) -> Result<()> {
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    let key = serde_json::from_str(&lines.next_line().await?.context("missing key")?)?;
    let transport = Transport::bind_local(key).await?;
    println!("BOUND {}", serde_json::to_string(&transport.address())?);
    let roster: Vec<EndpointAddr> =
        serde_json::from_str(&lines.next_line().await?.context("missing roster")?)?;
    let n = roster.len();
    transport.install_local_seeds(&roster)?;
    tch::set_num_threads(1);
    for (case, capacity) in [1., 0., if index == 0 { 100. } else { 1. }]
        .into_iter()
        .enumerate()
    {
        let mut init = LocalProgress::trainer(capacity);
        init.since_sync_tokens = index as u64 + 1;
        let stage = transport.join_stage([11; 32], case as u16, init).await?;
        let store = nn::VarStore::new(Device::Cpu);
        let mut w = store.root().ones("w", &[(PARTITION * 20) as i64]);
        let _ = tch::no_grad(|| w.fill_((index + 1) as f64));
        let mut sparta = Sparta::new(&store, 1337)?;
        ensure!(
            stage.wait_for_peers(n - 1, Duration::from_secs(90)).await == n - 1,
            "missing peers"
        );
        println!("READY {case}");
        ensure!(
            lines.next_line().await?.as_deref() == Some("go"),
            "missing go"
        );
        let start = Instant::now();
        let limits = RoundLimits {
            chunk_elems: 2048,
            max_members: n as u16,
            sender_ms: 30000,
            round_ms: 120000,
        };
        let offer = stage
            .matchmake(
                1,
                sparta.layout_fingerprint(),
                WireCodec::ExpSplitZstd(WirePrecision::Fp32),
                PARTITION,
                limits,
            )
            .await?
            .context("no group")?;
        ensure!(offer.group().ordered_peers.len() == n, "unexpected split");
        let assigned = offer
            .group()
            .chunks_for_reducer(&stage.peer_id())
            .map_or(0, |r| r.len());
        let (accepted, snapshot) = offer.accept(&mut sparta)?;
        let result = accepted.execute(snapshot).await?;
        let expected = (2 * n + 1) as f32 / 3.;
        ensure!(
            result
                .means()
                .iter()
                .all(|m| m.as_ref().is_some_and(|v| v.iter().all(|&x| x == expected))),
            "wrong mean"
        );
        let stats = result.stats().clone();
        ensure!(
            stats.retired_senders + stats.retired_reducers == 0,
            "healthy timeout"
        );
        assert_eq!(result.apply(&mut sparta)?, PARTITION);
        let (live, peak, jobs) = transport.budget_metrics();
        ensure!(peak <= 33554432 && jobs <= 2 && live == 0, "bad budget");
        println!(
            "RESULT {} peer={index} case={case} chunks={assigned} peak={peak} jobs={jobs} payload={} bytes_per_second={:.1} timeouts=0 partial=0",
            start.elapsed().as_millis(),
            stats.payload_bytes,
            stats.payload_bytes as f64 / start.elapsed().as_secs_f64()
        );
        ensure!(
            lines.next_line().await?.as_deref() == Some("close"),
            "missing close"
        );
        stage.close().await?;
    }
    transport.shutdown().await
}
struct Process {
    child: tokio::process::Child,
    stdin: tokio::process::ChildStdin,
    lines: tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
}
impl Process {
    async fn expect(&mut self, key: &str) -> Result<String> {
        while let Some(line) = self.lines.next_line().await? {
            if let Some((_, payload)) = line.split_once(key) {
                return Ok(payload.to_string());
            }
        }
        anyhow::bail!("child stopped before {key}")
    }
    async fn send(&mut self, msg: &str) -> Result<()> {
        self.stdin.write_all(format!("{msg}\n").as_bytes()).await?;
        Ok(())
    }
}
async fn rss_kib(ids: &str, n: usize) -> Result<Vec<usize>> {
    let sample = Command::new("ps")
        .args(["-o", "pid=,rss=", "-p", ids])
        .output()
        .await?;
    ensure!(sample.status.success(), "RSS sampling failed");
    let raw = String::from_utf8(sample.stdout)?;
    let mut by_pid = std::collections::HashMap::new();
    for line in raw.lines() {
        let mut fields = line.split_whitespace();
        let pid = fields.next().context("missing process")?;
        let rss = fields.next().context("missing RSS")?.parse::<usize>()?;
        by_pid.insert(pid, rss);
    }
    ensure!(by_pid.len() == n, "scale peer disappeared");
    ids.split(',')
        .map(|id| by_pid.remove(id).context("missing peer"))
        .collect()
}
async fn cohort(n: usize) -> Result<()> {
    let key = serde_json::to_string(&iroh::SecretKey::generate().to_bytes())?;
    let mut children = vec![];
    let result = timeout(Duration::from_secs(1200), async {
        for i in 0..n {
            let mut child = Command::new(std::env::current_exe()?)
                .args(["--ignored", "--nocapture", "--exact", "transport_scale"])
                .env("AGORA_SCALE_CHILD", i.to_string())
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .kill_on_drop(true)
                .spawn()?;
            let stdin = child.stdin.take().unwrap();
            let lines = BufReader::new(child.stdout.take().unwrap()).lines();
            children.push(Process {
                child,
                stdin,
                lines,
            });
            children[i].send(&key).await?;
        }
        let mut roster = vec![];
        for p in &mut children {
            roster.push(serde_json::from_str::<EndpointAddr>(
                &p.expect("BOUND ").await?,
            )?);
        }
        let roster = serde_json::to_string(&roster)?;
        for p in &mut children {
            p.send(&roster).await?;
        }
        for case in 0..3 {
            try_join_all(children.iter_mut().map(|p| p.expect("READY "))).await?;
            let ids = children
                .iter()
                .filter_map(|p| p.child.id())
                .map(|id| id.to_string())
                .collect::<Vec<_>>()
                .join(",");
            let rss = rss_kib(&ids, n).await?;
            println!("peers={n} case={case} ready_rss_kib={rss:?}");
            for p in &mut children {
                p.send("go").await?;
            }
            let mut peak = rss.clone();
            let mut durations = vec![];
            let reports = {
                let collect = try_join_all(children.iter_mut().map(|p| p.expect("RESULT ")));
                tokio::pin!(collect);
                let mut interval = tokio::time::interval(Duration::from_millis(100));
                loop {
                    tokio::select! {
                        result = &mut collect => break result?,
                        _ = interval.tick() => {
                            for (max, sample) in peak.iter_mut().zip(rss_kib(&ids, n).await?) {
                                *max = (*max).max(sample);
                            }
                        }
                    }
                }
            };
            for msg in reports {
                println!("peers={n} ms={msg}");
                durations.push(msg.split_whitespace().next().unwrap().parse::<usize>()?);
            }
            let growth: Vec<_> = peak.iter().zip(&rss).map(|(p, r)| p - r).collect();
            println!("peers={n} case={case} peak_rss_kib={peak:?} active_growth_kib={growth:?}");
            durations.sort();
            println!(
                "peers={n} case={case} p50_ms={} p95_ms={}",
                durations[n / 2],
                durations[(n * 95).div_ceil(100) - 1]
            );
            for p in &mut children {
                p.send("close").await?;
            }
        }
        for p in &mut children {
            ensure!(p.child.wait().await?.success(), "scale child failed");
        }
        Ok::<_, anyhow::Error>(())
    })
    .await;
    if !matches!(result, Ok(Ok(()))) {
        for p in &mut children {
            let _ = p.child.start_kill();
        }
        for p in &mut children {
            let _ = p.child.wait().await;
        }
    }
    result?
}
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "release loopback scale job with one process per peer"]
async fn transport_scale() -> Result<()> {
    if let Ok(index) = std::env::var("AGORA_SCALE_CHILD") {
        return child(index.parse()?).await;
    }
    for n in [2, 3, 8, 32] {
        cohort(n).await?;
    }
    Ok(())
}
