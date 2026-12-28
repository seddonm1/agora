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
const LANE_COUNT: usize = 12;

// All dispatchers share admission, pressure counters, bulk admission, and the single
// outbound boundary fetch gate process-wide, while retaining endpoint-specific teardown.
static LANES: LazyLock<[Arc<Semaphore>; LANE_COUNT]> =
    LazyLock::new(|| CAPS.map(|n| Arc::new(Semaphore::new(n))));
static SHARED_COUNTS: LazyLock<Arc<Counts>> = LazyLock::new(Arc::default);
static SHARED_BULK_ADMISSION: LazyLock<Arc<BulkAdmission>> = LazyLock::new(Arc::default);
static SHARED_BOUNDARY_FETCH: LazyLock<Arc<Semaphore>> =
    LazyLock::new(|| Arc::new(Semaphore::new(1)));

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

/// Exact 12-lane byte caps summing to 32,768 KiB (32 MiB).
const CAPS: [usize; LANE_COUNT] = [
    4096 * K, // Accumulator
    9728 * K, // Contribution
    5632 * K, // Reply
    6144 * K, // Write
    3072 * K, // Broadcast
    3072 * K, // Workspace
    512 * K,  // Control (8 x 64 KiB)
    128 * K,  // FollowTx (8 x 16 KiB)
    128 * K,  // FollowRx (8 x 16 KiB)
    128 * K,  // BoundaryTx (2 x 64 KiB)
    64 * K,   // BoundaryRx (1 x 64 KiB)
    64 * K,   // BoundaryBuild (1 x 64 KiB)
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
    /// Outbound wire serialization buffers (6 MiB).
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
            tracker: TaskTracker::new(),
            closed: CancellationToken::new(),
        }
    }
}
impl ByteBudget {
    /// Creates an isolated 32 MiB 12-lane budget for deterministic simulation nodes.
    pub(crate) fn isolated() -> Self {
        Self {
            lanes: CAPS.map(|n| Arc::new(Semaphore::new(n))),
            counts: Arc::default(),
            bulk_admission: Arc::default(),
            boundary_fetch_gate: Arc::new(Semaphore::new(1)),
            tracker: TaskTracker::new(),
            closed: CancellationToken::new(),
        }
    }
    /// Shares process capacity, pressure counters, bulk admission, and metrics while
    /// retaining endpoint-local shutdown.
    pub(crate) fn shared_endpoint(&self) -> Self {
        Self {
            lanes: self.lanes.clone(),
            counts: self.counts.clone(),
            bulk_admission: self.bulk_admission.clone(),
            boundary_fetch_gate: self.boundary_fetch_gate.clone(),
            tracker: TaskTracker::new(),
            closed: CancellationToken::new(),
        }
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
        let budget = Arc::new(ByteBudget::default());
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
}
