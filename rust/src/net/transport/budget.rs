//! Independent, process-wide byte lanes summing to 32 MiB (`32,768 KiB`).
//! Storage owns its reservation through blocking execution and the last async user.
use anyhow::{Result, ensure};
use std::future::Future;
use std::sync::{
    Arc, LazyLock,
    atomic::{AtomicUsize, Ordering::SeqCst},
};
use tokio::{
    sync::{OwnedSemaphorePermit, Semaphore},
    time::Instant,
};
use tokio_util::{sync::CancellationToken, task::TaskTracker};

use super::boundary::BulkAdmission;

const K: usize = 1 << 10;
const M: usize = 1 << 20;
const WORKSPACE: usize = 3 * M / 2;
const LANE_COUNT: usize = 14;
/// Fixed per-direction scratch slot size for one `agora/pipeline/1` stream end (8 KiB).
pub(crate) const PIPELINE_SLOT_BYTES: usize = 8 * K;
/// Default process-wide aggregate pipeline tensor egress ceiling (32 MiB/s).
pub(crate) const DEFAULT_PIPELINE_BYTES_PER_SEC: u64 = 32 * 1024 * 1024;
/// Token bucket burst size for pipeline tensor egress (64 KiB).
const PIPELINE_BURST_BYTES: u64 = 64 * 1024;

// All dispatchers share admission, pressure counters, bulk admission, pipeline pacing,
// and the single outbound boundary fetch gate process-wide, while retaining endpoint-specific teardown.
static LANES: LazyLock<[Arc<Semaphore>; LANE_COUNT]> =
    LazyLock::new(|| CAPS.map(|n| Arc::new(Semaphore::new(n))));
static SHARED_COUNTS: LazyLock<Arc<Counts>> = LazyLock::new(Arc::default);
static SHARED_BULK_ADMISSION: LazyLock<Arc<BulkAdmission>> = LazyLock::new(Arc::default);
static SHARED_BOUNDARY_FETCH: LazyLock<Arc<Semaphore>> =
    LazyLock::new(|| Arc::new(Semaphore::new(1)));
static SHARED_PIPELINE_PACER: LazyLock<Arc<PipelinePacer>> = LazyLock::new(Arc::default);

/// Exercise the exact single-shot contexts at the maximum exponent count
/// before enabling the network codec. Never silently reduce an admission.
pub(super) fn verify_workspace() -> Result<()> {
    use crate::core::all_reduce::partition::DEFAULT_CHUNK_ELEMS;
    static FITS: LazyLock<bool> = LazyLock::new(|| {
        let mut src = vec![1u8; DEFAULT_CHUNK_ELEMS];
        let mut frame = vec![0u8; src.len()];
        let Ok(mut c) = zstd::bulk::Compressor::new(1) else {
            return false;
        };
        let Ok(n) = c.compress_to_buffer(&src, &mut frame[..]) else {
            return false;
        };
        if c.context_mut().sizeof() > WORKSPACE {
            return false;
        }
        drop(c);
        let mut d = zstd::zstd_safe::DCtx::create();
        let expected = src.len();
        d.decompress(&mut src[..], &frame[..n]) == Ok(expected) && d.sizeof() <= WORKSPACE
    });
    ensure!(*FITS, "native Zstd workspace exceeds network limit");
    Ok(())
}

/// Exact 14-lane byte caps summing to 32,768 KiB (32 MiB).
const CAPS: [usize; LANE_COUNT] = [
    4096 * K, // Accumulator
    9728 * K, // Contribution
    5632 * K, // Reply
    5632 * K, // Write (carved 512 KiB into PipelineTx + PipelineRx)
    3072 * K, // Broadcast
    3072 * K, // Workspace
    512 * K,  // Control (8 x 64 KiB)
    128 * K,  // FollowTx (8 x 16 KiB)
    128 * K,  // FollowRx (8 x 16 KiB)
    128 * K,  // BoundaryTx (2 x 64 KiB)
    64 * K,   // BoundaryRx (1 x 64 KiB)
    64 * K,   // BoundaryBuild (1 x 64 KiB)
    256 * K,  // PipelineTx (32 x 8 KiB)
    256 * K,  // PipelineRx (32 x 8 KiB)
];

/// Independent accounting lanes within the 32 MiB process-wide byte budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lane {
    /// Reducer weighted FP32 accumulator (4 MiB).
    Accumulator = 0,
    /// Inbound sender contribution decode buffers (9.5 MiB).
    Contribution = 1,
    /// Reducer reply read buffers (5.5 MiB).
    Reply = 2,
    /// Outbound wire serialization buffers (5.5 MiB).
    Write = 3,
    /// Reducer broadcast frames (3 MiB).
    Broadcast = 4,
    /// Native Zstd compression/decompression workspace (3 MiB).
    Workspace = 5,
    /// Matchmaking and stream opening control messages (512 KiB).
    Control = 6,
    /// Optional Observer follower pull transmit buffers (128 KiB).
    FollowTx = 7,
    /// Optional Observer follower pull receive buffers (128 KiB).
    FollowRx = 8,
    /// `agora/boundary/2` checkpoint server transmit buffers (128 KiB).
    BoundaryTx = 9,
    /// `agora/boundary/2` checkpoint client receive buffers (64 KiB).
    BoundaryRx = 10,
    /// `agora/boundary/2` frozen artifact spool builder (64 KiB).
    BoundaryBuild = 11,
    /// `agora/pipeline/1` outbound tensor/control scratch slots (256 KiB = 32 x 8 KiB).
    PipelineTx = 12,
    /// `agora/pipeline/1` inbound tensor/control scratch slots (256 KiB = 32 x 8 KiB).
    PipelineRx = 13,
}

/// Process-shared token bucket throttling `agora/pipeline/1` tensor egress bytes.
///
/// Uses the minimum positive configured rate across active services sharing the budget,
/// defaulting to [`DEFAULT_PIPELINE_BYTES_PER_SEC`] (32 MiB/s) with a 64 KiB burst.
/// Serves waiting callers in FIFO arrival order with monotonic refill timestamps and
/// immediate wakeups when the effective rate increases (P1-33).
pub(crate) struct PipelinePacer {
    inner: std::sync::Mutex<PacerState>,
    notify: tokio::sync::Notify,
}

struct PacerState {
    next_id: u64,
    next_waiter: u64,
    waiters: std::collections::VecDeque<u64>,
    service_rates: std::collections::BTreeMap<u64, u64>,
    tokens: f64,
    last_refill: Option<Instant>,
}

impl Default for PipelinePacer {
    fn default() -> Self {
        Self {
            inner: std::sync::Mutex::new(PacerState {
                next_id: 1,
                next_waiter: 1,
                waiters: std::collections::VecDeque::new(),
                service_rates: std::collections::BTreeMap::new(),
                tokens: PIPELINE_BURST_BYTES as f64,
                last_refill: None,
            }),
            notify: tokio::sync::Notify::new(),
        }
    }
}

/// Registration guard keeping one service's configured pipeline rate active.
pub(crate) struct PipelineRateRegistration {
    pacer: Arc<PipelinePacer>,
    id: u64,
}

impl PacerState {
    fn effective_rate_f64(&self) -> f64 {
        self.service_rates
            .values()
            .copied()
            .min()
            .unwrap_or(DEFAULT_PIPELINE_BYTES_PER_SEC) as f64
    }

    /// Settles elapsed tokens at the CURRENT effective rate before any rate change or consumption
    /// so removing a slow service never retroactively credits the previous interval at a faster rate.
    fn refill_locked(&mut self, raw_now: Instant) -> Instant {
        let now = match self.last_refill {
            Some(prev) if prev > raw_now => prev,
            _ => raw_now,
        };
        let rate = self.effective_rate_f64();
        if let Some(prev) = self.last_refill {
            let elapsed = now.saturating_duration_since(prev).as_secs_f64();
            self.tokens = (self.tokens + elapsed * rate).min(PIPELINE_BURST_BYTES as f64);
        }
        self.last_refill = Some(now);
        now
    }
}

impl Drop for PipelineRateRegistration {
    fn drop(&mut self) {
        {
            let mut st = self.pacer.inner.lock().unwrap_or_else(|e| e.into_inner());
            st.refill_locked(Instant::now());
            st.service_rates.remove(&self.id);
        }
        self.pacer.notify.notify_waiters();
    }
}

struct PacerWaiterGuard<'a> {
    pacer: &'a PipelinePacer,
    ticket: u64,
}

impl Drop for PacerWaiterGuard<'_> {
    fn drop(&mut self) {
        {
            let mut st = self.pacer.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = st.waiters.iter().position(|&t| t == self.ticket) {
                st.waiters.remove(pos);
            }
        }
        self.pacer.notify.notify_waiters();
    }
}

impl PipelinePacer {
    /// Computes the pipeline egress rate (bytes/sec) from optional advertised `bandwidth_mbps`:
    /// half the advertised link rate (`max(1, floor(mbps * 1_000_000 / 16))`), or 32 MiB/s default.
    pub(crate) fn bytes_per_sec_for_bandwidth(bandwidth_mbps: Option<f64>) -> u64 {
        match bandwidth_mbps {
            Some(mbps) if mbps.is_finite() && mbps > 0.0 => {
                ((mbps * 1_000_000.0 / 16.0).floor() as u64).max(1)
            }
            _ => DEFAULT_PIPELINE_BYTES_PER_SEC,
        }
    }

    /// Registers an active pipeline service's egress rate until the returned guard drops.
    /// Settles elapsed tokens under the prior rate BEFORE modifying active registrations.
    pub(crate) fn register(self: &Arc<Self>, bytes_per_sec: u64) -> PipelineRateRegistration {
        let id = {
            let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            st.refill_locked(Instant::now());
            let id = st.next_id;
            st.next_id = st.next_id.saturating_add(1);
            st.service_rates.insert(id, bytes_per_sec.max(1));
            id
        };
        self.notify.notify_waiters();
        PipelineRateRegistration {
            pacer: self.clone(),
            id,
        }
    }

    /// Current effective aggregate bytes/sec cap (minimum across active services).
    #[cfg(test)]
    pub(crate) fn effective_rate(&self) -> u64 {
        let st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.service_rates
            .values()
            .copied()
            .min()
            .unwrap_or(DEFAULT_PIPELINE_BYTES_PER_SEC)
    }

    /// Consumes `bytes` from the token bucket in FIFO order, sleeping bounded by `deadline`
    /// and `stop` if needed. Refill timestamps are sampled strictly under the lock so time
    /// can never move backwards or double-credit tokens (P1-33).
    pub(crate) async fn pace(
        &self,
        bytes: usize,
        deadline: Instant,
        stop: &CancellationToken,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let need = bytes as f64;
        let ticket = {
            let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let t = st.next_waiter;
            st.next_waiter = st.next_waiter.saturating_add(1);
            st.waiters.push_back(t);
            t
        };
        let _guard = PacerWaiterGuard {
            pacer: self,
            ticket,
        };

        loop {
            if stop.is_cancelled() {
                anyhow::bail!("pipeline pacing cancelled");
            }
            let notified = self.notify.notified();
            let outcome = {
                let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                let now = st.refill_locked(Instant::now());
                if now >= deadline {
                    Err(anyhow::anyhow!("pipeline pacing deadline expired"))
                } else {
                    let rate = st.effective_rate_f64();
                    let is_front = st.waiters.front().copied() == Some(ticket);
                    if is_front && st.tokens >= need {
                        st.tokens -= need;
                        Ok(None)
                    } else if is_front {
                        let deficit = need - st.tokens;
                        let secs = (deficit / rate).max(0.0001);
                        let wake = now
                            .checked_add(std::time::Duration::from_secs_f64(secs))
                            .unwrap_or(deadline)
                            .min(deadline);
                        Ok(Some(wake))
                    } else {
                        Ok(Some(deadline))
                    }
                }
            }?;
            match outcome {
                None => return Ok(()),
                Some(wake) => {
                    tokio::select! {
                        biased;
                        _ = stop.cancelled() => anyhow::bail!("pipeline pacing cancelled"),
                        _ = notified => {}
                        _ = tokio::time::sleep_until(wake) => {}
                    }
                }
            }
        }
    }
}

struct Counts {
    live: AtomicUsize,
    peak: AtomicUsize,
    lane_live: [AtomicUsize; LANE_COUNT],
    lane_peak: [AtomicUsize; LANE_COUNT],
    running: AtomicUsize,
    jobs: AtomicUsize,
    /// Number of accumulator acquisitions that had to queue.
    accumulator_waits: AtomicUsize,
    /// Currently queued SPARTA accumulator or write acquisitions (throttles bulk boundary egress).
    sparta_queued: AtomicUsize,
}

impl Default for Counts {
    fn default() -> Self {
        Self {
            live: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            lane_live: std::array::from_fn(|_| AtomicUsize::new(0)),
            lane_peak: std::array::from_fn(|_| AtomicUsize::new(0)),
            running: AtomicUsize::new(0),
            jobs: AtomicUsize::new(0),
            accumulator_waits: AtomicUsize::new(0),
            sparta_queued: AtomicUsize::new(0),
        }
    }
}

pub(crate) struct Lease {
    _permit: OwnedSemaphorePermit,
    counters: Arc<Counts>,
    lane: usize,
    bytes: usize,
}
impl Drop for Lease {
    fn drop(&mut self) {
        self.counters.lane_live[self.lane].fetch_sub(self.bytes, SeqCst);
        self.counters.live.fetch_sub(self.bytes, SeqCst);
    }
}
pub(crate) struct Leased<T> {
    pub data: T,
    pub lease: Lease,
}
pub(crate) struct ByteBudget {
    lanes: [Arc<Semaphore>; LANE_COUNT],
    counts: Arc<Counts>,
    bulk_admission: Arc<BulkAdmission>,
    boundary_fetch_gate: Arc<Semaphore>,
    pipeline_pacer: Arc<PipelinePacer>,
    tracker: TaskTracker,
    closed: CancellationToken,
}
impl Default for ByteBudget {
    fn default() -> Self {
        Self {
            lanes: LANES.clone(),
            counts: SHARED_COUNTS.clone(),
            bulk_admission: SHARED_BULK_ADMISSION.clone(),
            boundary_fetch_gate: SHARED_BOUNDARY_FETCH.clone(),
            pipeline_pacer: SHARED_PIPELINE_PACER.clone(),
            tracker: TaskTracker::new(),
            closed: CancellationToken::new(),
        }
    }
}
impl ByteBudget {
    /// Creates an isolated 32 MiB 14-lane budget for deterministic simulation nodes.
    pub(crate) fn isolated() -> Self {
        Self {
            lanes: CAPS.map(|n| Arc::new(Semaphore::new(n))),
            counts: Arc::default(),
            bulk_admission: Arc::default(),
            boundary_fetch_gate: Arc::new(Semaphore::new(1)),
            pipeline_pacer: Arc::default(),
            tracker: TaskTracker::new(),
            closed: CancellationToken::new(),
        }
    }
    /// Shares process capacity, pressure counters, bulk admission, pipeline pacing, and metrics
    /// while retaining endpoint-local shutdown.
    pub(crate) fn shared_endpoint(&self) -> Self {
        Self {
            lanes: self.lanes.clone(),
            counts: self.counts.clone(),
            bulk_admission: self.bulk_admission.clone(),
            boundary_fetch_gate: self.boundary_fetch_gate.clone(),
            pipeline_pacer: self.pipeline_pacer.clone(),
            tracker: TaskTracker::new(),
            closed: CancellationToken::new(),
        }
    }

    /// Process-shared pipeline egress pacer.
    pub(crate) fn pipeline_pacer(&self) -> &Arc<PipelinePacer> {
        &self.pipeline_pacer
    }

    /// Atomically try-reserves both 8 KiB `PipelineTx` and `PipelineRx` scratch slots for one
    /// pipeline stream end. Rejects immediately under SPARTA pressure (P1-28/31) and releases
    /// both immediately if either lane is full.
    pub(crate) fn try_reserve_pipeline_pair(&self) -> Result<Option<(Lease, Lease)>> {
        if self.has_sparta_pressure() {
            return Ok(None);
        }
        let Some(tx) = self.try_reserve(Lane::PipelineTx, PIPELINE_SLOT_BYTES)? else {
            return Ok(None);
        };
        let Some(rx) = self.try_reserve(Lane::PipelineRx, PIPELINE_SLOT_BYTES)? else {
            drop(tx);
            return Ok(None);
        };
        Ok(Some((tx, rx)))
    }

    /// Currently live reserved bytes on a specific lane.
    pub(crate) fn lane_live(&self, lane: Lane) -> usize {
        self.counts.lane_live[lane as usize].load(SeqCst)
    }

    /// Shared process-wide bulk checkpoint server admission & aggregate rate limiter.
    pub(crate) fn bulk_admission(&self) -> &Arc<BulkAdmission> {
        &self.bulk_admission
    }

    /// Process-wide single-flight gate bounding concurrent outbound boundary downloads to 1.
    pub(crate) fn boundary_fetch_gate(&self) -> &Arc<Semaphore> {
        &self.boundary_fetch_gate
    }

    /// Spawns a tracked background maintenance task awaited by [`Self::close`].
    pub(crate) fn spawn_tracked<F>(&self, fut: F)
    where
        F: Future<Output = ()> + Send + 'static,
    {
        self.tracker.spawn(fut);
    }

    /// Counts queued accumulator acquisitions, including cancelled requests.
    pub(crate) fn accumulator_waits(&self) -> usize {
        self.counts.accumulator_waits.load(SeqCst)
    }

    /// Returns `true` while any SPARTA reducer or sender write is queued on trainer lanes.
    pub(crate) fn has_sparta_pressure(&self) -> bool {
        self.counts.sparta_queued.load(SeqCst) > 0
    }

    /// Peak reserved bytes recorded on a specific lane.
    pub(crate) fn lane_peak(&self, lane: Lane) -> usize {
        self.counts.lane_peak[lane as usize].load(SeqCst)
    }

    /// Reserves `bytes` on `lane` bounded by `deadline` and `stop`.
    pub async fn reserve_bounded(
        &self,
        lane: Lane,
        bytes: usize,
        deadline: Instant,
        stop: &CancellationToken,
    ) -> Result<Lease> {
        tokio::select! {
            biased;
            _ = stop.cancelled() => anyhow::bail!("reservation cancelled"),
            _ = tokio::time::sleep_until(deadline) => anyhow::bail!("reservation deadline expired"),
            res = self.reserve(lane, bytes) => res,
        }
    }

    pub async fn reserve(&self, lane: Lane, bytes: usize) -> Result<Lease> {
        let i = lane as usize;
        ensure!(bytes <= CAPS[i], "byte reservation exceeds lane");
        ensure!(!self.closed.is_cancelled(), "byte budget closed");
        let lane_sem = self.lanes[i].clone();
        let permit = match lane_sem.clone().try_acquire_many_owned(bytes as u32) {
            Ok(permit) => permit,
            Err(_) => {
                struct QueuedGuard<'a>(&'a AtomicUsize, bool);
                impl Drop for QueuedGuard<'_> {
                    fn drop(&mut self) {
                        if self.1 {
                            self.0.fetch_sub(1, SeqCst);
                        }
                    }
                }
                let is_acc = matches!(lane, Lane::Accumulator);
                let is_pressure = matches!(lane, Lane::Accumulator | Lane::Write);
                if is_acc {
                    self.counts.accumulator_waits.fetch_add(1, SeqCst);
                }
                if is_pressure {
                    self.counts.sparta_queued.fetch_add(1, SeqCst);
                }
                let _guard = QueuedGuard(&self.counts.sparta_queued, is_pressure);
                tokio::select! {
                    biased;
                    _ = self.closed.cancelled() => anyhow::bail!("byte budget closed"),
                    permit = lane_sem.acquire_many_owned(bytes as u32) => permit?,
                }
            }
        };
        ensure!(!self.closed.is_cancelled(), "byte budget closed");
        let lane_live = self.counts.lane_live[i].fetch_add(bytes, SeqCst) + bytes;
        self.counts.lane_peak[i].fetch_max(lane_live, SeqCst);
        let live = self.counts.live.fetch_add(bytes, SeqCst) + bytes;
        self.counts.peak.fetch_max(live, SeqCst);
        Ok(Lease {
            _permit: permit,
            counters: self.counts.clone(),
            lane: i,
            bytes,
        })
    }

    /// Non-blocking lane reservation (used by non-queuing boundary admission).
    pub fn try_reserve(&self, lane: Lane, bytes: usize) -> Result<Option<Lease>> {
        let i = lane as usize;
        ensure!(bytes <= CAPS[i], "byte reservation exceeds lane");
        if self.closed.is_cancelled() {
            anyhow::bail!("byte budget closed");
        }
        let Ok(permit) = self.lanes[i].clone().try_acquire_many_owned(bytes as u32) else {
            return Ok(None);
        };
        let lane_live = self.counts.lane_live[i].fetch_add(bytes, SeqCst) + bytes;
        self.counts.lane_peak[i].fetch_max(lane_live, SeqCst);
        let live = self.counts.live.fetch_add(bytes, SeqCst) + bytes;
        self.counts.peak.fetch_max(live, SeqCst);
        Ok(Some(Lease {
            _permit: permit,
            counters: self.counts.clone(),
            lane: i,
            bytes,
        }))
    }

    pub fn metrics(&self) -> (usize, usize, usize) {
        (
            self.counts.live.load(SeqCst),
            self.counts.peak.load(SeqCst),
            self.counts.jobs.load(SeqCst),
        )
    }

    pub async fn cpu<T: Send + 'static>(
        &self,
        f: impl FnOnce() -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let workspace = self.reserve(Lane::Workspace, WORKSPACE).await?;
        // Register before checking cancellation so close() cannot miss a job.
        let _admission = self.tracker.token();
        ensure!(!self.closed.is_cancelled(), "byte budget closed");
        let counts = self.counts.clone();
        let job = tokio::task::spawn_blocking(move || {
            let _token = _admission;
            let _workspace = workspace;
            struct Active(Arc<Counts>);
            impl Drop for Active {
                fn drop(&mut self) {
                    self.0.running.fetch_sub(1, SeqCst);
                }
            }
            let _active = Active(counts.clone());
            let n = counts.running.fetch_add(1, SeqCst) + 1;
            counts.jobs.fetch_max(n, SeqCst);
            f()
        });
        job.await?
    }

    /// Executes a pure CPU closure in-thread under the workspace lease (for deterministic sim).
    pub async fn cpu_inline<T: Send + 'static>(
        &self,
        f: impl FnOnce() -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let _workspace = self.reserve(Lane::Workspace, WORKSPACE).await?;
        // Register before checking cancellation so close() cannot miss a job.
        let _admission = self.tracker.token();
        ensure!(!self.closed.is_cancelled(), "byte budget closed");
        struct Active(Arc<Counts>);
        impl Drop for Active {
            fn drop(&mut self) {
                self.0.running.fetch_sub(1, SeqCst);
            }
        }
        let _active = Active(self.counts.clone());
        let n = self.counts.running.fetch_add(1, SeqCst) + 1;
        self.counts.jobs.fetch_max(n, SeqCst);
        f()
    }

    /// Tracks a blocking I/O job on this endpoint's TaskTracker without claiming Zstd workspace.
    pub async fn blocking_io<T: Send + 'static>(
        &self,
        f: impl FnOnce() -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let _admission = self.tracker.token();
        ensure!(!self.closed.is_cancelled(), "byte budget closed");
        let job = tokio::task::spawn_blocking(move || {
            let _token = _admission;
            f()
        });
        job.await?
    }

    /// Shut the endpoint's submission path before scheduling asynchronous drain.
    pub(crate) fn stop_admission(&self) {
        self.closed.cancel();
        self.tracker.close();
    }

    pub async fn close(&self) {
        self.stop_admission();
        self.tracker.wait().await;
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    /// Closing one endpoint wakes queued work without closing sibling lanes.
    #[tokio::test]
    async fn closed_budget_rejects_queued_and_new_jobs() -> Result<()> {
        let a = ByteBudget::isolated();
        let b = a.shared_endpoint();
        let lease = a.reserve(Lane::Accumulator, 4 * M).await?;
        let queued = b.reserve(Lane::Accumulator, 4 * M);
        tokio::pin!(queued);
        assert!(futures_util::poll!(&mut queued).is_pending());
        assert!(a.has_sparta_pressure());
        b.close().await;
        assert!(queued.await.is_err());
        assert!(!a.has_sparta_pressure());
        assert!(b.cpu(|| Ok(())).await.is_err());
        assert!(b.cpu_inline(|| Ok(())).await.is_err());
        drop(lease);
        a.cpu_inline(|| Ok(())).await?;
        assert_eq!(a.metrics().0, 0);
        Ok(())
    }

    #[tokio::test]
    async fn running_job_retains_permits() {
        verify_workspace().unwrap();
        assert_eq!(CAPS.iter().sum::<usize>(), 32 * M);
        // ADR 008 §10 lane invariants: two max SPARTA writes and contributions still fit after
        // carving 512 KiB from Write into PipelineTx/PipelineRx.
        let n = crate::core::all_reduce::partition::DEFAULT_CHUNK_ELEMS;
        assert_eq!(8 * n, CAPS[Lane::Accumulator as usize]);
        assert!(2 * (9 + 5 * n) <= CAPS[Lane::Write as usize]);
        assert!(2 * (9 + 9 * n) <= CAPS[Lane::Contribution as usize]);
        assert_eq!(32 * PIPELINE_SLOT_BYTES, CAPS[Lane::PipelineTx as usize]);
        assert_eq!(32 * PIPELINE_SLOT_BYTES, CAPS[Lane::PipelineRx as usize]);

        let budget = Arc::new(ByteBudget::default());
        let pacer = budget.pipeline_pacer().clone();
        let g1 = pacer.register(10_000_000);
        let g2 = pacer.register(4_000_000);
        assert_eq!(pacer.effective_rate(), 4_000_000);
        drop(g2);
        assert_eq!(pacer.effective_rate(), 10_000_000);
        drop(g1);
        let pair = budget.try_reserve_pipeline_pair().unwrap().unwrap();
        assert_eq!(budget.lane_live(Lane::PipelineTx), PIPELINE_SLOT_BYTES);
        assert_eq!(budget.lane_live(Lane::PipelineRx), PIPELINE_SLOT_BYTES);
        drop(pair);
        assert_eq!(budget.lane_live(Lane::PipelineTx), 0);
        assert_eq!(budget.lane_live(Lane::PipelineRx), 0);
        let b = budget.clone();
        let (start, rx) = tokio::sync::oneshot::channel();
        let (end, wait) = std::sync::mpsc::channel();
        let task = tokio::spawn(async move {
            let lease = b.reserve(Lane::Write, M).await?;
            b.cpu(move || {
                let _lease = lease;
                start.send(()).unwrap();
                wait.recv()?;
                Ok(())
            })
            .await
        });
        rx.await.unwrap();
        task.abort();
        let _ = task.await;
        assert_eq!(budget.metrics().0, 5 * M / 2);
        end.send(()).unwrap();
        budget.close().await;
        assert_eq!(budget.metrics().0, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn pacer_settles_old_rate_before_transition() {
        let pacer = Arc::new(PipelinePacer::default());
        let stop = CancellationToken::new();
        let slow = pacer.register(1_000); // 1 KB/s
        let dl = Instant::now() + std::time::Duration::from_secs(10);
        // Drain the full 64 KiB burst at t=0.
        pacer
            .pace(PIPELINE_BURST_BYTES as usize, dl, &stop)
            .await
            .unwrap();
        // Advance 1s at the slow 1 KB/s rate -> should earn only ~1,000 bytes.
        tokio::time::advance(std::time::Duration::from_secs(1)).await;
        // Dropping slow restores default 32 MiB/s AFTER settling the 1s slow interval!
        drop(slow);
        let tokens_after_drop = pacer.inner.lock().unwrap().tokens;
        assert!(
            tokens_after_drop <= 1_500.0,
            "dropping slow service must NOT retroactively credit prior 1s at 32 MiB/s: got {tokens_after_drop}"
        );
    }
}
