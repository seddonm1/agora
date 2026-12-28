//! Independent, process-wide byte lanes. Storage owns its reservation through
//! blocking execution and the last asynchronous user.
use anyhow::{Result, ensure};
use std::sync::{
    Arc, LazyLock,
    atomic::{AtomicUsize, Ordering::SeqCst},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio_util::{sync::CancellationToken, task::TaskTracker};
const M: usize = 1 << 20;
const WORKSPACE: usize = 3 * M / 2;
// All dispatchers share admission, even when tests or embedders host more
// than one endpoint. Job supervision and teardown remain endpoint-specific.
static LANES: LazyLock<[Arc<Semaphore>; 7]> =
    LazyLock::new(|| CAPS.map(|n| Arc::new(Semaphore::new(n))));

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
const CAPS: [usize; 7] = [4 * M, 19 * M / 2, 11 * M / 2, 6 * M, 3 * M, 3 * M, M];
#[derive(Clone, Copy)]
pub(crate) enum Lane {
    Accumulator,
    Contribution,
    Reply,
    Write,
    Broadcast,
    Workspace,
    Control,
}
#[derive(Default)]
struct Counts {
    live: AtomicUsize,
    peak: AtomicUsize,
    running: AtomicUsize,
    jobs: AtomicUsize,
    /// Number of accumulator acquisitions that had to queue.
    accumulator_waits: AtomicUsize,
}
pub(crate) struct Lease {
    _permit: OwnedSemaphorePermit,
    counters: Arc<Counts>,
    bytes: usize,
}
impl Drop for Lease {
    fn drop(&mut self) {
        self.counters.live.fetch_sub(self.bytes, SeqCst);
    }
}
pub(crate) struct Leased<T> {
    pub data: T,
    pub lease: Lease,
}
pub(crate) struct ByteBudget {
    lanes: [Arc<Semaphore>; 7],
    counts: Arc<Counts>,
    tracker: TaskTracker,
    closed: CancellationToken,
}
impl Default for ByteBudget {
    fn default() -> Self {
        Self {
            lanes: LANES.clone(),
            counts: Arc::default(),
            tracker: TaskTracker::new(),
            closed: CancellationToken::new(),
        }
    }
}
impl ByteBudget {
    /// Creates an isolated 32 MiB 7-lane budget for deterministic simulation nodes.
    pub(crate) fn isolated() -> Self {
        Self {
            lanes: CAPS.map(|n| Arc::new(Semaphore::new(n))),
            counts: Arc::default(),
            tracker: TaskTracker::new(),
            closed: CancellationToken::new(),
        }
    }
    /// Shares process capacity and metrics, retaining endpoint-local shutdown.
    pub(crate) fn shared_endpoint(&self) -> Self {
        Self {
            lanes: self.lanes.clone(),
            counts: self.counts.clone(),
            tracker: TaskTracker::new(),
            closed: CancellationToken::new(),
        }
    }

    /// Counts queued accumulator acquisitions, including cancelled requests.
    pub(crate) fn accumulator_waits(&self) -> usize {
        self.counts.accumulator_waits.load(SeqCst)
    }

    pub async fn reserve(&self, lane: Lane, bytes: usize) -> Result<Lease> {
        let i = lane as usize;
        ensure!(bytes <= CAPS[i], "byte reservation exceeds lane");
        ensure!(!self.closed.is_cancelled(), "byte budget closed");
        let lane_sem = self.lanes[i].clone();
        let permit = match lane_sem.clone().try_acquire_many_owned(bytes as u32) {
            Ok(permit) => permit,
            Err(_) => {
                if matches!(lane, Lane::Accumulator) {
                    self.counts.accumulator_waits.fetch_add(1, SeqCst);
                }
                tokio::select! {
                    biased;
                    _ = self.closed.cancelled() => anyhow::bail!("byte budget closed"),
                    permit = lane_sem.acquire_many_owned(bytes as u32) => permit?,
                }
            }
        };
        ensure!(!self.closed.is_cancelled(), "byte budget closed");
        let live = self.counts.live.fetch_add(bytes, SeqCst) + bytes;
        self.counts.peak.fetch_max(live, SeqCst);
        Ok(Lease {
            _permit: permit,
            counters: self.counts.clone(),
            bytes,
        })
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
        b.close().await;
        assert!(queued.await.is_err());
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
