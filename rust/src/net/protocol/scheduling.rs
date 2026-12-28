//! One synchronous owner of local token credit, seeking and attempt watermarks.
use super::{
    AveragingMode, GroupId, PeerId, RunId,
    progress::{LocalProgress, ProgressTable},
};
use anyhow::{Context, Result, ensure};
use std::{
    collections::BTreeSet,
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::sync::watch;

/// Full attempt identity. A terminal callback must match all four fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct RoundKey {
    /// Compatible run.
    pub run_id: RunId,
    /// Logical stage.
    pub stage_id: u16,
    /// Monotonic selector.
    pub round: u64,
    /// Ephemeral group identifier.
    pub group_id: GroupId,
}
/// Live remote totals, excluding the local watch echo.
#[derive(Default, Debug, Clone)]
pub struct Remotes {
    /// Eligible `Normal` non-ghost trainer IDs.
    pub ids: BTreeSet<PeerId>,
    /// Highest completed or closed round among eligible `Normal` trainers.
    pub floor: u64,
    /// Total unspent tokens across eligible `Normal` trainers.
    pub tokens: u128,
    /// Active seeking announcements from eligible `Normal` trainers.
    pub seeks: BTreeSet<(PeerId, u64)>,
    /// Live compatible non-banned `Observer` receiver IDs.
    pub observers: BTreeSet<PeerId>,
}
impl Remotes {
    /// Identical membership and trigger rules for production and virtual time.
    pub(crate) fn from_table<A>(
        table: &ProgressTable<A>,
        now: Duration,
        banned: impl Fn(&PeerId) -> bool,
    ) -> Self {
        let mut out = Self::default();
        for p in table.live_peers(now).filter(|p| !banned(&p.author)) {
            if p.eligible_normal() {
                out.ids.insert(p.author);
                let peer_floor = p.stage_round.max(p.closed_round);
                if peer_floor < u64::MAX {
                    out.floor = out.floor.max(peer_floor);
                }
                out.tokens += u128::from(p.since_sync_tokens);
                if let Some(r) = p.looking_for_round {
                    out.seeks.insert((p.author, r));
                }
            } else if p.eligible_observer() {
                out.observers.insert(p.author);
            }
        }
        out
    }
}

/// Watermarks and exact local progress between owner safe points.
pub struct StageSchedule {
    local: LocalProgress,
    highest_accepted: u64,
    inflight: Option<(RoundKey, u64)>,
    next_retry_at: Duration,
    backoff: Duration,
    last: Duration,
    previous: Remotes,
}
impl StageSchedule {
    /// Starts a new schedule retaining the supplied closed floor.
    pub fn new(local: LocalProgress) -> Self {
        Self {
            highest_accepted: local.closed_round,
            local,
            inflight: None,
            next_retry_at: Duration::ZERO,
            backoff: Duration::from_millis(250),
            last: Duration::ZERO,
            previous: Remotes::default(),
        }
    }
    /// Immutable local progress, never derived from a delayed announcement.
    pub fn progress(&self) -> &LocalProgress {
        &self.local
    }
    /// Accounts for a successful optimizer step, including work during exchange.
    pub fn record_step(&mut self, tokens: u64) -> Result<()> {
        ensure!(
            self.local.mode == AveragingMode::Normal,
            "non-Normal peer cannot record optimizer steps"
        );
        let next = self
            .local
            .since_sync_tokens
            .checked_add(tokens)
            .context("token overflow")?;
        next.checked_add(self.inflight.map_or(0, |(_, n)| n))
            .context("rollback overflow")?;
        self.local.since_sync_tokens = next;
        Ok(())
    }
    /// Returns only the exact checked successor if a live remote makes a trigger actionable.
    pub fn should_seek_round(
        &mut self,
        now: Duration,
        remote: Remotes,
        threshold: u64,
        interval: Duration,
        drain: bool,
    ) -> Result<Option<u64>> {
        if self.inflight.is_some() || self.local.looking_for_round.is_some() || self.local.ghost {
            return Ok(None);
        }
        let next = self
            .highest_accepted
            .max(self.local.stage_round)
            .max(remote.floor)
            .checked_add(1)
            .context("round overflow")?;
        let requested = remote.seeks.iter().any(|(_, r)| *r == next);
        if !remote.ids.is_subset(&self.previous.ids)
            || !remote.observers.is_subset(&self.previous.observers)
            || remote
                .seeks
                .difference(&self.previous.seeks)
                .any(|(_, r)| *r == next)
        {
            self.next_retry_at = Duration::ZERO;
            self.backoff = Duration::from_millis(250);
        }
        let ready = match self.local.mode {
            AveragingMode::Observer => !drain && now >= self.next_retry_at && requested,
            AveragingMode::Normal | AveragingMode::Client => {
                let n = self.local.since_sync_tokens;
                if !remote.ids.is_empty() {
                    if drain {
                        n > 0
                    } else {
                        now >= self.next_retry_at
                            && (requested
                                || u128::from(n) + remote.tokens >= u128::from(threshold)
                                || (n > 0 && now.saturating_sub(self.last) >= interval))
                    }
                } else if self.local.mode == AveragingMode::Normal && !remote.observers.is_empty() {
                    // One Normal trainer with live Observer receiver(s): trigger only on local positive work.
                    n > 0
                        && (drain
                            || (now >= self.next_retry_at
                                && (n >= threshold || now.saturating_sub(self.last) >= interval)))
                } else {
                    false
                }
            }
        };
        self.previous = remote;
        Ok(ready.then_some(next))
    }
    /// Defers retries without advancing any watermark.
    pub fn note_skipped(&mut self, now: Duration) {
        self.local.looking_for_round = None;
        self.next_retry_at = now.saturating_add(self.backoff);
        self.backoff = (self.backoff * 2).min(Duration::from_secs(5));
    }
    /// Moves credit exactly once at the owner snapshot boundary.
    pub fn accept(&mut self, key: RoundKey) -> Result<u64> {
        ensure!(
            self.inflight.is_none()
                && key.round > self.highest_accepted.max(self.local.stage_round),
            "stale or concurrent round"
        );
        ensure!(
            self.local.mode == AveragingMode::Normal || self.local.since_sync_tokens == 0,
            "non-Normal peer holds nonzero credit"
        );
        self.highest_accepted = key.round;
        self.local.looking_for_round = None;
        let n = std::mem::take(&mut self.local.since_sync_tokens);
        self.inflight = Some((key, n));
        Ok(n)
    }
    /// Consumes frozen tokens on any coverage, or restores them once on failure.
    pub fn finish_round(&mut self, key: RoundKey, applied: bool, now: Duration) -> Result<()> {
        let (expected, n) = self.inflight.context("no active round")?;
        ensure!(key == expected, "stale completion");
        if applied {
            self.local.stage_round = key.round;
            self.last = now;
            self.backoff = Duration::from_millis(250);
            self.next_retry_at = Duration::ZERO;
        } else {
            self.local.since_sync_tokens = self
                .local
                .since_sync_tokens
                .checked_add(n)
                .context("rollback overflow")?;
            self.note_skipped(now);
        }
        self.local.closed_round = key.round;
        self.inflight = None;
        Ok(())
    }
}
/// Stage state shared by the controller, model owner and cancellable network lease.
#[derive(Clone)]
pub struct StageControl {
    state: Arc<Mutex<StageSchedule>>,
    publisher: watch::Sender<LocalProgress>,
}
impl StageControl {
    pub(crate) fn new(local: LocalProgress, publisher: watch::Sender<LocalProgress>) -> Self {
        Self {
            state: Arc::new(Mutex::new(StageSchedule::new(local))),
            publisher,
        }
    }
    /// Reads exact progress including post-freeze steps.
    pub fn progress(&self) -> LocalProgress {
        self.state.lock().unwrap().local.clone()
    }
    /// Returns `(highest_accepted, has_inflight)` for persistence and invariant checks.
    pub fn watermarks(&self) -> (u64, bool) {
        let s = self.state.lock().unwrap();
        (s.highest_accepted, s.inflight.is_some())
    }
    /// Verifies that no seek or accepted round is dangling and watermarks are ordered.
    pub fn assert_clean(&self) -> Result<()> {
        let s = self.state.lock().unwrap();
        ensure!(s.inflight.is_none(), "dangling inflight round");
        ensure!(
            s.local.looking_for_round.is_none(),
            "dangling looking_for_round: {:?}",
            s.local.looking_for_round
        );
        ensure!(
            s.local.stage_round <= s.local.closed_round
                && s.local.closed_round == s.highest_accepted,
            "unordered watermarks: applied={} closed={} accepted={}",
            s.local.stage_round,
            s.local.closed_round,
            s.highest_accepted
        );
        Ok(())
    }
    pub(crate) fn change<T>(&self, f: impl FnOnce(&mut StageSchedule) -> Result<T>) -> Result<T> {
        let mut s = self.state.lock().unwrap();
        let result = f(&mut s)?;
        self.publisher.send_if_modified(|p| {
            if *p == s.local {
                false
            } else {
                *p = s.local.clone();
                true
            }
        });
        Ok(result)
    }
    /// Adds work only after an optimizer step has succeeded.
    pub fn record_step(&self, n: u64) -> Result<()> {
        self.change(|s| s.record_step(n))
    }
    /// Retires the current generation even if an external owner still holds a lease.
    pub(crate) fn cancel_pending(&self, now: Duration) {
        self.change(|s| {
            if let Some((key, _)) = s.inflight {
                s.finish_round(key, false, now)?;
            } else if s.local.looking_for_round.is_some() {
                s.note_skipped(now);
            }
            Ok(())
        })
        .expect("frozen credit was checked at every step");
    }
    pub(crate) fn seeking(&self, r: u64) -> Result<()> {
        self.change(|s| {
            ensure!(
                s.inflight.is_none()
                    && s.local.looking_for_round.is_none()
                    && r > s.highest_accepted,
                "already busy or stale seek"
            );
            s.local.looking_for_round = Some(r);
            Ok(())
        })
    }
}

/// Transport-independent RAII guard clearing `looking_for_round` on drop unless disarmed.
pub(crate) struct SeekingGuard {
    control: StageControl,
    now: Arc<dyn Fn() -> Duration + Send + Sync>,
    on_change: Option<Arc<dyn Fn() + Send + Sync>>,
    armed: bool,
}

impl SeekingGuard {
    /// Arms a seek guard over `control` using monotonic clock `now`.
    pub fn new(
        control: StageControl,
        now: Arc<dyn Fn() -> Duration + Send + Sync>,
        on_change: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Self {
        Self {
            control,
            now,
            on_change,
            armed: true,
        }
    }

    /// Returns the underlying [`StageControl`].
    pub fn control(&self) -> &StageControl {
        &self.control
    }

    /// Disarms the guard once a round has been accepted.
    pub fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for SeekingGuard {
    fn drop(&mut self) {
        if self.armed {
            let now = (self.now)();
            let _ = self.control.change(|s| {
                s.note_skipped(now);
                Ok(())
            });
            if let Some(cb) = &self.on_change {
                cb();
            }
        }
    }
}

/// Transport-independent RAII lease guaranteeing exactly one terminal `finish_round`
/// transition (rolling back frozen tokens on drop/cancel/error).
pub(crate) struct RoundLease {
    control: StageControl,
    now: Arc<dyn Fn() -> Duration + Send + Sync>,
    on_change: Option<Arc<dyn Fn() + Send + Sync>>,
    key: RoundKey,
    armed: bool,
}

impl RoundLease {
    /// Creates an armed lease for an already-accepted `key`.
    pub fn new(
        control: StageControl,
        now: Arc<dyn Fn() -> Duration + Send + Sync>,
        on_change: Option<Arc<dyn Fn() + Send + Sync>>,
        key: RoundKey,
    ) -> Self {
        Self {
            control,
            now,
            on_change,
            key,
            armed: true,
        }
    }

    /// Completes the round with `applied` and disarms rollback.
    pub fn finish(&mut self, applied: bool) -> Result<()> {
        if !self.armed {
            return Ok(());
        }
        let now = (self.now)();
        self.control
            .change(|s| s.finish_round(self.key, applied, now))?;
        self.armed = false;
        if let Some(cb) = &self.on_change {
            cb();
        }
        Ok(())
    }
}

impl Drop for RoundLease {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.finish(false);
        }
    }
}
