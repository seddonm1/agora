//! Single-host trainer and operator signing custody.
//!
//! Directory locks fence one local writer. They cannot fence a second host holding a
//! copy of the entire volume. Keep the startup generation floor on independently
//! monotonic storage and fence the previous host before moving a volume. A torn or
//! ambiguous journal disables this signer. It is never evidence against a peer.

use crate::{
    core::RunPolicy,
    models::spec::Digest,
    net::protocol::{
        PeerId,
        authority::{
            AuthoritySnapshot, AuthorityStore, AuthorityView, Binding, SealedState,
            SignedAuthorityView,
        },
        commitment::{
            ChunkCommitment, CommitmentRole, PROOF3_LEN, Proof3, SignedChunkCommitment,
            SignedSnapshotRoot, VerifiedProof3,
        },
        doc_projection::{AuthorityHead3, CheckpointManifest, PagedCheckpointState},
        matchmaking::GlobalChunkIndex,
    },
};
use anyhow::{Context, Result, bail, ensure};
use iroh::SecretKey;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

const MAX_RECORD: usize = (1 << 20) + 128;
const VETO_LOCK_LEN: u64 = 33;
/// Default maximum permanently vetoed proof targets per run (ADR 012 §11.2).
pub const DEFAULT_MAX_VETO_TARGETS: usize = 8_192;
/// Bounded in-memory hot proof cache size; durable vetoes remain independent (ADR 012 §8.2).
pub const HOT_PROOF_CACHE_CAP: usize = 2_048;

type CommitmentCellKey = (u16, u64, Digest, CommitmentRole, GlobalChunkIndex);

/// Trainer startup request. Fresh runs use create-only state, never open-or-create.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum TrainerStart {
    /// Create a new empty directory for this trainer only.
    Init(PathBuf),
    /// Reopen a previously provisioned signer with its trusted rollback fence.
    Open {
        /// Absolute private directory.
        dir: PathBuf,
        /// Stable public key.
        public_key: PeerId,
        /// External startup generation floor.
        min_generation: u64,
    },
}

impl TrainerStart {
    /// Open the requested binding. An absent journal or unexpected existing state fails.
    pub fn open(&self, binding: Binding) -> Result<TrainerCustodyDir> {
        match self {
            Self::Init(dir) => TrainerCustodyDir::open_or_init(dir, binding, CustodyMode::Init),
            Self::Open {
                dir,
                public_key,
                min_generation,
            } => TrainerCustodyDir::open_or_init(
                dir,
                binding,
                CustodyMode::Open {
                    public_key: *public_key,
                    min_generation: *min_generation,
                },
            ),
        }
    }
}

impl super::descriptor::RunSetup {
    /// Provisions newly allocated experimental keys once, under private sibling
    /// directories. Externally provisioned policies have no local key material.
    pub fn provision(
        &self,
        plan: &super::descriptor::RunPlan,
        base: &Path,
    ) -> Result<Vec<TrainerStart>> {
        let Some(keys) = &self.initial_signers else {
            return Ok(Vec::new());
        };
        plan.verify_invite(&self.invite_key)?;
        // All creator clones share this single-use claim. A partial write retires the allocation.
        let keys = keys
            .lock()
            .unwrap()
            .take()
            .context("signing identities already provisioned")?;
        ensure!(
            plan.policy_digest == self.policy.digest()?
                && plan.incarnation == self.incarnation
                && self.policy.operator_key == *keys.operator.public().as_bytes(),
            "wrong provisioning binding"
        );
        let path = std::path::absolute(base)?;
        let parent = path.parent().context("private state requires a parent")?;
        std::fs::create_dir_all(parent)?;
        let base = parent
            .canonicalize()?
            .join(path.file_name().context("missing private state name")?);
        let binding = Binding::from_plan(plan);
        let operator = base.with_added_extension("operator");
        OperatorSequenceJournal::open_or_init(
            &operator,
            binding,
            CustodyMode::Provision(keys.operator),
        )?;
        keys.cohort
            .into_iter()
            .enumerate()
            .map(|(i, key)| {
                let dir = base.with_added_extension(format!("trainer-{i}"));
                let signer =
                    TrainerCustodyDir::open_or_init(&dir, binding, CustodyMode::Provision(key))?;
                Ok(TrainerStart::Open {
                    dir,
                    public_key: signer.public_key(),
                    min_generation: signer.writer_generation(),
                })
            })
            .collect()
    }
}

/// An explicit initialization or a restart with a previously pinned signer identity.
pub enum CustodyMode {
    /// Provision an empty private directory with a new identity.
    Init,
    /// Provision a new directory with a newly allocated key, before it first signs.
    Provision(SecretKey),
    /// Require an intact key, journal and external generation floor.
    Open {
        /// Expected stable identity.
        public_key: PeerId,
        /// Minimum generation known by the host fence.
        min_generation: u64,
    },
}

/// A single sender root, result or witness obligation. Use one cell per obligation.
#[derive(Default, Debug)]
enum CellState<T> {
    /// No bytes have been installed.
    #[default]
    Empty,
    /// Immutable value available for replay.
    Installed(T),
    /// Permanently closed, even after discarding bytes.
    Closed,
}
/// An immutable live obligation with irreversible close.
#[derive(Debug)]
pub struct SingleAssignmentCell<T>(CellState<T>);
impl<T> Default for SingleAssignmentCell<T> {
    fn default() -> Self {
        Self(CellState::Empty)
    }
}
impl<T: Eq> SingleAssignmentCell<T> {
    /// Installs before publication. Identical retries return the original value.
    pub fn install(&mut self, value: T) -> Result<&T> {
        match &mut self.0 {
            CellState::Empty => self.0 = CellState::Installed(value),
            CellState::Installed(old) => ensure!(*old == value, "conflicting obligation"),
            CellState::Closed => anyhow::bail!("closed obligation"),
        }
        self.replay()
    }
    /// Replays saved bytes only. No retry can ask the cell to recompute a result.
    pub fn replay(&self) -> Result<&T> {
        match &self.0 {
            CellState::Installed(v) => Ok(v),
            _ => anyhow::bail!("obligation unavailable"),
        }
    }
    /// Closes the obligation irreversibly.
    pub fn close(&mut self) {
        self.0 = CellState::Closed;
    }
}

/// Highest durable agreement for a stage. Its selector cannot be reused on restart.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Selector {
    /// Stage number.
    pub stage: u16,
    /// Accepted selector.
    pub round: u64,
    /// Canonical agreement commitment.
    pub agreement_digest: Digest,
    /// Exact signed agreement retained for recovery.
    pub agreement_bytes: Vec<u8>,
}

#[derive(Serialize, Deserialize)]
enum Record {
    Startup(u64),
    Reserve(Selector),
    StartedOwnership,
    Operator(u64, u64, Option<Digest>),
    TrustedTime(u64),
    FenceLocalKey,
}
#[derive(Default)]
struct State {
    generation: u64,
    floors: BTreeMap<u16, Selector>,
    ownership: bool,
    fenced: bool,
    sequence: Option<(u64, u64)>,
    checkpoint: Option<Digest>,
    utc: u64,
}
impl State {
    fn check(&self, r: &Record, operator: bool) -> Result<()> {
        let ok = match r {
            Record::Startup(n) => self.generation.checked_add(1) == Some(*n),
            _ if self.generation == 0 => false,
            Record::FenceLocalKey => !operator && !self.fenced,
            _ if self.fenced => false,
            Record::Reserve(s) => {
                !operator
                    && s.stage < 16
                    && s.round > 0
                    && !s.agreement_bytes.is_empty()
                    && s.agreement_bytes.len() <= 1 << 20
                    && self
                        .floors
                        .get(&s.stage)
                        .is_none_or(|old| s.round > old.round)
            }
            Record::StartedOwnership => !operator && !self.ownership,
            Record::Operator(v, i, _) => {
                operator
                    && match self.sequence {
                        None => (*v, *i) == (0, 0),
                        Some((a, b)) => {
                            (*v == a || a.checked_add(1) == Some(*v))
                                && b.checked_add(1) == Some(*i)
                        }
                    }
            }
            Record::TrustedTime(t) => *t >= self.utc,
        };
        ensure!(ok, "invalid, stale or duplicate signer reservation");
        Ok(())
    }
    fn apply(&mut self, r: Record) {
        match r {
            Record::Startup(n) => self.generation = n,
            Record::Reserve(s) => {
                self.floors.insert(s.stage, s);
            }
            Record::StartedOwnership => self.ownership = true,
            Record::FenceLocalKey => self.fenced = true,
            Record::Operator(v, i, digest) => {
                self.sequence = Some((v, i));
                self.checkpoint = digest;
            }
            Record::TrustedTime(t) => self.utc = t,
        }
    }
}

/// One append-only record chain. LOCK also carries the independently synced chain tip
/// so truncation to a previous valid record boundary cannot silently undo a reservation.
struct Journal {
    binding: Binding,
    lock: File,
    journal: File,
    key: SecretKey,
    tip: Digest,
    state: State,
    operator: bool,
    failed: bool,
}
impl Journal {
    fn open(path: &Path, binding: Binding, mode: CustodyMode, operator: bool) -> Result<Self> {
        let init = !matches!(mode, CustodyMode::Open { .. });
        let (dir, mut lock, mut key_file, mut journal) = crate::net::signer_files(path, init)?;
        let (key, floor) = match mode {
            CustodyMode::Open {
                public_key,
                min_generation,
            } => {
                ensure!(
                    key_file.metadata()?.len() == 32 && lock.metadata()?.len() == 32,
                    "invalid key or tip"
                );
                let mut secret = [0; 32];
                key_file.read_exact(&mut secret)?;
                let key = SecretKey::from_bytes(&secret);
                ensure!(key.public().as_bytes() == &public_key, "wrong signer");
                (key, min_generation)
            }
            CustodyMode::Init => (SecretKey::generate(), 0),
            CustodyMode::Provision(key) => (key, 0),
        };
        let mut tip = *blake3::Hasher::new_keyed(&key.to_bytes())
            .update(b"agora-custody\0")
            .update(&[operator as u8])
            .update(&binding.org)
            .update(&binding.run_id)
            .update(&binding.policy_digest)
            .update(key.public().as_bytes())
            .finalize()
            .as_bytes();
        let mut state = State::default();
        if init {
            key_file.write_all(&key.to_bytes())?;
            key_file.sync_all()?;
        } else {
            let end = journal.metadata()?.len();
            while journal.stream_position()? < end {
                let mut len = [0; 4];
                journal.read_exact(&mut len)?;
                let n = u32::from_le_bytes(len) as usize;
                ensure!((1..=MAX_RECORD).contains(&n), "invalid journal length");
                let mut bytes = vec![0; n];
                journal.read_exact(&mut bytes)?;
                let mut checksum = [0; 32];
                journal.read_exact(&mut checksum)?;
                tip = *blake3::keyed_hash(&tip, &bytes).as_bytes();
                ensure!(tip == checksum, "invalid signer journal or run binding");
                let record: Record = postcard::from_bytes(&bytes)?;
                ensure!(
                    postcard::to_allocvec(&record)? == bytes,
                    "noncanonical journal record"
                );
                state.check(&record, operator)?;
                state.apply(record);
            }
            let mut pinned = [0; 32];
            lock.read_exact(&mut pinned)?;
            ensure!(
                state.generation > 0 && state.generation >= floor && pinned == tip,
                "missing or rolled-back signer state"
            );
        }
        let generation = state
            .generation
            .checked_add(1)
            .context("writer generation exhausted")?;
        let mut j = Self {
            binding,
            lock,
            journal,
            key,
            tip,
            state,
            operator,
            failed: false,
        };
        j.append(Record::Startup(generation))?;
        dir.sync_all()?;
        Ok(j)
    }

    fn append(&mut self, record: Record) -> Result<()> {
        ensure!(!self.failed, "signer disabled after failed write");
        self.state.check(&record, self.operator)?;
        let body = postcard::to_allocvec(&record)?;
        ensure!(body.len() <= MAX_RECORD, "oversized record");
        let tip = *blake3::keyed_hash(&self.tip, &body).as_bytes();
        let mut bytes = Vec::with_capacity(body.len() + 36);
        bytes.extend((body.len() as u32).to_le_bytes());
        bytes.extend(body);
        bytes.extend(tip);
        // Poison before the first fallible write. Never release a partially synced reservation.
        self.failed = true;
        self.journal.write_all(&bytes)?;
        self.journal.sync_all()?;
        self.lock.seek(SeekFrom::Start(0))?;
        self.lock.write_all(&tip)?;
        self.lock.sync_data()?;
        self.tip = tip;
        self.state.apply(record);
        self.failed = false;
        Ok(())
    }
}

/// Exclusive stable trainer identity and crash fences. The secret never leaves the crate.
pub struct TrainerCustodyDir {
    inner: Journal,
    recovery: bool,
    fenced_local_key: bool,
    active: BTreeMap<u16, (u64, Digest)>,
    draining: BTreeMap<u16, (u64, Digest)>,
    snapshot_cells: BTreeMap<(u16, u64, Digest), SingleAssignmentCell<SignedSnapshotRoot>>,
    commitment_cells: BTreeMap<CommitmentCellKey, SingleAssignmentCell<SignedChunkCommitment>>,
}
impl TrainerCustodyDir {
    /// Initializes or reopens private state and advances the durable writer generation.
    pub fn open_or_init(dir: &Path, binding: Binding, mode: CustodyMode) -> Result<Self> {
        let inner = Journal::open(dir, binding, mode, false)?;
        let recovery = inner.state.ownership;
        let fenced_local_key = inner.state.fenced;
        Ok(Self {
            inner,
            recovery,
            fenced_local_key,
            active: BTreeMap::new(),
            draining: BTreeMap::new(),
            snapshot_cells: BTreeMap::new(),
            commitment_cells: BTreeMap::new(),
        })
    }
    pub(crate) fn binding(&self) -> Binding {
        self.inner.binding
    }
    pub(crate) fn endpoint_key(&self) -> SecretKey {
        self.inner.key.clone()
    }

    pub(crate) fn seal_agreement(
        &mut self,
        g: &crate::net::protocol::matchmaking::GroupInfo,
    ) -> Result<()> {
        ensure!(g.run_id == self.inner.binding.run_id, "wrong signer run");
        ensure!(
            !self.inner.failed
                && !self.fenced_local_key
                && self
                    .selector_floor(g.stage_id)
                    .is_none_or(|s| s.round < g.round),
            "closed selector or disabled signer"
        );
        let digest = g.digest()?;
        let mut bytes = postcard::to_allocvec(g)?;
        bytes.extend(self.inner.key.sign(&digest).to_bytes());
        self.reserve_selector(g.stage_id, g.round, digest, &bytes)
    }

    /// Endpoint, author and result signing identity.
    pub fn public_key(&self) -> PeerId {
        *self.inner.key.public().as_bytes()
    }
    /// Persist this generation in the host fence.
    pub fn writer_generation(&self) -> u64 {
        self.inner.state.generation
    }
    /// Startup clock floor for this signer.
    pub fn last_trusted_utc_ms(&self) -> u64 {
        self.inner.state.utc
    }
    /// Syncs a validated trusted UTC high-water mark.
    pub fn record_trusted_time(&mut self, ms: u64) -> Result<()> {
        ensure!(!self.fenced_local_key, "local signing key is fenced");
        self.inner.append(Record::TrustedTime(ms))
    }
    /// Highest reserved selector, including a reservation interrupted before send.
    pub fn selector_floor(&self, stage: u16) -> Option<&Selector> {
        self.inner.state.floors.get(&stage)
    }
    /// Reserves the entire selector and signed agreement before releasing any work.
    ///
    /// Moves any previously active `(round, agreement)` on `stage` into the single bounded
    /// standby draining slot (ADR 012 §12.4) while retiring older cells on that stage.
    pub fn reserve_selector(
        &mut self,
        stage: u16,
        round: u64,
        agreement_digest: Digest,
        agreement_bytes: &[u8],
    ) -> Result<()> {
        ensure!(!self.fenced_local_key, "local signing key is fenced");
        ensure!(agreement_bytes.len() <= 1 << 20, "oversized agreement");
        self.inner.append(Record::Reserve(Selector {
            stage,
            round,
            agreement_digest,
            agreement_bytes: agreement_bytes.to_vec(),
        }))?;
        if let Some(prev) = self.active.insert(stage, (round, agreement_digest))
            && let Some((evicted_round, _)) = self.draining.insert(stage, prev)
        {
            self.close_stage_round_cells(stage, evicted_round);
        }
        let draining_round = self.draining.get(&stage).map(|&(r, _)| r);
        self.snapshot_cells
            .retain(|&(s, r, _), _| s != stage || r == round || Some(r) == draining_round);
        self.commitment_cells
            .retain(|&(s, r, _, _, _), _| s != stage || r == round || Some(r) == draining_round);
        Ok(())
    }
    /// Checks the live writer and current in-process reservation. All restart floors are closed.
    pub fn is_active(&self, generation: u64, stage: u16, round: u64) -> bool {
        !self.inner.failed
            && !self.fenced_local_key
            && self.writer_generation() == generation
            && self.active.get(&stage).is_some_and(|&(r, _)| r == round)
    }
    /// Checks whether `(stage, round, agreement_digest)` is the single bounded standby draining
    /// selector on this live generation (ADR 012 §12.4).
    pub fn is_draining(
        &self,
        generation: u64,
        stage: u16,
        round: u64,
        agreement_digest: Digest,
    ) -> bool {
        !self.inner.failed
            && !self.fenced_local_key
            && self.writer_generation() == generation
            && self.draining.get(&stage) == Some(&(round, agreement_digest))
    }
    fn close_stage_round_cells(&mut self, stage: u16, round: u64) {
        for (&(s, r, _), cell) in &mut self.snapshot_cells {
            if s == stage && r == round {
                cell.close();
            }
        }
        for (&(s, r, _, _, _), cell) in &mut self.commitment_cells {
            if s == stage && r == round {
                cell.close();
            }
        }
    }
    /// Retires an active selector without erasing the durable floor and closes all live signing
    /// cells for `(stage, round)`.
    pub fn close_selector(&mut self, stage: u16, round: u64) {
        if self.active.get(&stage).is_some_and(|&(r, _)| r == round) {
            self.active.remove(&stage);
        }
        if self.draining.get(&stage).is_some_and(|&(r, _)| r == round) {
            self.draining.remove(&stage);
        }
        self.close_stage_round_cells(stage, round);
    }
    /// Explicitly closes a detached standby draining selector once Backup draining finishes.
    pub fn close_draining(&mut self, stage: u16, round: u64) {
        if self.draining.get(&stage).is_some_and(|&(r, _)| r == round) {
            self.draining.remove(&stage);
            self.close_stage_round_cells(stage, round);
        }
    }
    /// Immediately and durably fences this local signing key (e.g., on verified self-equivocation
    /// `Proof3`), aborting all local signing before persisting `Record::FenceLocalKey` so the
    /// fence survives restarts (ADR 012 §8.2, P0-2).
    pub fn fence_local_key(&mut self) -> Result<()> {
        self.fenced_local_key = true;
        self.active.clear();
        self.draining.clear();
        for cell in self.snapshot_cells.values_mut() {
            cell.close();
        }
        for cell in self.commitment_cells.values_mut() {
            cell.close();
        }
        if !self.inner.state.fenced {
            self.inner.append(Record::FenceLocalKey)?;
        }
        Ok(())
    }
    /// Returns `true` if this local signing key has been permanently fenced.
    pub const fn is_key_fenced(&self) -> bool {
        self.fenced_local_key
    }
    /// Signs a sender `SnapshotMerkleRoot` once for an active durably reserved selector.
    ///
    /// Identical retries replay the exact original [`SignedSnapshotRoot`] without re-signing.
    /// Conflicting declarations/roots, stale generations, closed selectors, or fenced keys fail closed.
    #[allow(clippy::too_many_arguments)]
    pub fn sign_snapshot_root(
        &mut self,
        generation: u64,
        stage: u16,
        round: u64,
        agreement_digest: Digest,
        declared_weight: u64,
        chunk_count: u32,
        root: Digest,
    ) -> Result<SignedSnapshotRoot> {
        ensure!(
            self.is_active(generation, stage, round),
            "cannot sign snapshot root for inactive, closed, or fenced selector"
        );
        let floor = self
            .selector_floor(stage)
            .context("missing durable selector floor")?;
        ensure!(
            floor.round == round && floor.agreement_digest == agreement_digest,
            "snapshot root does not match durable selector agreement"
        );
        let key = (stage, round, agreement_digest);
        if let Some(cell) = self.snapshot_cells.get(&key) {
            let existing = *cell.replay()?;
            ensure!(
                existing.declared_weight == declared_weight
                    && existing.chunk_count == chunk_count
                    && existing.root == root,
                "conflicting snapshot root obligation for active selector"
            );
            return Ok(existing);
        }
        let signed = SignedSnapshotRoot::sign(
            &agreement_digest,
            &self.inner.key,
            declared_weight,
            chunk_count,
            root,
        )?;
        let cell = self.snapshot_cells.entry(key).or_default();
        Ok(*cell.install(signed)?)
    }
    /// Signs a canonical 326-byte [`ChunkCommitment`] once for an active (or detached Backup
    /// draining) durably reserved selector.
    ///
    /// Keyed strictly by `(stage, round, agreement_digest, role, chunk_index)` (ADR 012 §3.2,
    /// P1-4): identical retries replay the exact 390 bytes, while ANY mismatch (precision,
    /// view_digest, group_id, elements, kind, or result fields) fails closed.
    pub fn sign_chunk_commitment(
        &mut self,
        generation: u64,
        commitment: &ChunkCommitment,
    ) -> Result<SignedChunkCommitment> {
        ensure!(
            commitment.org == self.inner.binding.org
                && commitment.run_id == self.inner.binding.run_id
                && commitment.reducer == self.public_key(),
            "ChunkCommitment binding or reducer key disagrees with local custody"
        );
        let allowed_active = self.is_active(generation, commitment.stage, commitment.round)
            && self.selector_floor(commitment.stage).is_some_and(|floor| {
                floor.round == commitment.round
                    && floor.agreement_digest == commitment.agreement_digest
            });
        let allowed_draining = commitment.role == CommitmentRole::Backup
            && self.is_draining(
                generation,
                commitment.stage,
                commitment.round,
                commitment.agreement_digest,
            );
        ensure!(
            allowed_active || allowed_draining,
            "cannot sign ChunkCommitment for inactive, closed, or fenced selector"
        );
        let payload = commitment.encode_bytes()?;
        let cell_key: CommitmentCellKey = (
            commitment.stage,
            commitment.round,
            commitment.agreement_digest,
            commitment.role,
            commitment.chunk_index,
        );
        if let Some(cell) = self.commitment_cells.get(&cell_key) {
            let existing = *cell.replay()?;
            ensure!(
                existing.payload == payload,
                "conflicting ChunkCommitment obligation; refusing unsafe second signature"
            );
            return Ok(existing);
        }
        let signed = SignedChunkCommitment::sign(commitment, &self.inner.key)?;
        let cell = self.commitment_cells.entry(cell_key).or_default();
        Ok(*cell.install(signed)?)
    }
    /// Must complete before first ownership, including an uncertain scatter.
    pub fn mark_ownership_started(&mut self) -> Result<()> {
        ensure!(
            !self.inner.failed && !self.fenced_local_key,
            "signer disabled"
        );
        if !self.inner.state.ownership {
            self.inner.append(Record::StartedOwnership)?
        }
        Ok(())
    }
    /// True if ownership had already started at process entry. Withdraw until Tier 3 succeeds.
    pub fn requires_clustered_recovery(&self) -> bool {
        self.recovery
    }
}

/// Initialization mode for [`LocalVetoStore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VetoStoreMode {
    /// Create a brand-new empty private `0700` directory.
    Init,
    /// Reopen an existing verified veto store, failing closed on missing or rolled-back state.
    Open,
}

/// Outcome of recording a verified [`Proof3`] into [`LocalVetoStore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VetoStatus {
    /// Target was newly durably vetoed and queued in the `fraud3/` publication outbox.
    NewlyVetoed(Box<VerifiedProof3>),
    /// Target was already permanently vetoed; no additional slot was allocated.
    AlreadyVetoed {
        /// Permanently vetoed target public key.
        target: PeerId,
        /// Proof ID of the first durably stored proof for this target.
        existing_proof_id: Digest,
    },
}

#[derive(Serialize, Deserialize)]
enum VetoRecord {
    AdmitMember(PeerId),
    Proof {
        target: PeerId,
        proof_id: Digest,
        proof_bytes: Vec<u8>,
    },
    CheckpointPublished {
        target: PeerId,
        proof_id: Digest,
        checkpoint_seq: u64,
    },
    VoteExclusion(PeerId),
    RetirementFence(PeerId),
}

#[derive(Clone, Copy, Debug)]
struct VetoTargetMeta {
    proof_id: Digest,
    journal_offset: u64,
    published_checkpoint: Option<u64>,
}

/// Durable local monotone veto store and `fraud3/` publication outbox (ADR 012 §8.2).
///
/// Keeps one verified 781-byte [`Proof3`] per admitted target independently of its
/// bounded [`HOT_PROOF_CACHE_CAP`] (2,048-entry) in-memory proof cache, preserves permanent
/// vote exclusions and retirement fences across restarts, reserves target capacity before
/// admission, and poisons a fail-closed `dirty_fence` on any persistence error or capacity
/// exhaustion.
pub struct LocalVetoStore {
    binding: Binding,
    lock: File,
    journal: File,
    tip: Digest,
    max_targets: usize,
    dirty_fence: bool,
    known_members: BTreeSet<PeerId>,
    vetoed_targets: BTreeMap<PeerId, VetoTargetMeta>,
    vote_exclusions: BTreeSet<PeerId>,
    retirement_fences: BTreeSet<PeerId>,
    hot_proofs: BTreeMap<PeerId, Proof3>,
    hot_order: VecDeque<PeerId>,
}

impl LocalVetoStore {
    fn initial_tip(binding: Binding) -> Digest {
        let mut h = blake3::Hasher::new();
        h.update(b"agora-veto-v1\0");
        h.update(&binding.org);
        h.update(&binding.run_id);
        h.update(&binding.policy_digest);
        *h.finalize().as_bytes()
    }

    /// Initializes or reopens a private `0700`/`0600` durable veto store bound to `binding`.
    ///
    /// Fails closed if the persistent dirty fence byte in `LOCK` is set; use
    /// [`Self::reconcile_and_open`] after expanding capacity or restoring storage (P1-3).
    pub fn open_or_init(
        dir: &Path,
        binding: Binding,
        mode: VetoStoreMode,
        max_targets: usize,
    ) -> Result<Self> {
        Self::open_internal(dir, binding, mode, max_targets, false)
    }

    /// Reopens a dirty-fenced veto store after verifying the full hash chain and confirming
    /// expanded headroom (`vetoed_targets.len() < max_targets` and `known_members.len() <= max_targets`),
    /// then clears the persistent dirty fence byte in `LOCK` (ADR 012 §8.2, P1-3).
    pub fn reconcile_and_open(dir: &Path, binding: Binding, max_targets: usize) -> Result<Self> {
        Self::open_internal(dir, binding, VetoStoreMode::Open, max_targets, true)
    }

    fn open_internal(
        dir: &Path,
        binding: Binding,
        mode: VetoStoreMode,
        max_targets: usize,
        allow_reconcile: bool,
    ) -> Result<Self> {
        ensure!(
            (1..=DEFAULT_MAX_VETO_TARGETS).contains(&max_targets),
            "max_targets {max_targets} out of bounds 1..={DEFAULT_MAX_VETO_TARGETS}"
        );
        let init = mode == VetoStoreMode::Init;
        let (dir_file, mut lock, mut journal) = crate::net::veto_files(dir, init)?;
        let mut tip = Self::initial_tip(binding);
        let mut known_members = BTreeSet::new();
        let mut vetoed_targets: BTreeMap<PeerId, VetoTargetMeta> = BTreeMap::new();
        let mut vote_exclusions = BTreeSet::new();
        let mut retirement_fences = BTreeSet::new();
        let mut hot_proofs: BTreeMap<PeerId, Proof3> = BTreeMap::new();
        let mut hot_order: VecDeque<PeerId> = VecDeque::new();

        if init {
            let mut lock_bytes = [0u8; VETO_LOCK_LEN as usize];
            lock_bytes[0..32].copy_from_slice(&tip);
            lock_bytes[32] = 0;
            lock.seek(SeekFrom::Start(0))?;
            lock.write_all(&lock_bytes)?;
            lock.sync_all()?;
            journal.sync_all()?;
            dir_file.sync_all()?;
        } else {
            ensure!(
                lock.metadata()?.len() == VETO_LOCK_LEN,
                "invalid veto store LOCK tip length"
            );
            let end = journal.metadata()?.len();
            journal.seek(SeekFrom::Start(0))?;
            while journal.stream_position()? < end {
                let offset = journal.stream_position()?;
                let mut len = [0u8; 4];
                journal.read_exact(&mut len)?;
                let n = u32::from_le_bytes(len) as usize;
                ensure!((1..=MAX_RECORD).contains(&n), "invalid veto record length");
                let mut bytes = vec![0u8; n];
                journal.read_exact(&mut bytes)?;
                let mut checksum = [0u8; 32];
                journal.read_exact(&mut checksum)?;
                tip = *blake3::keyed_hash(&tip, &bytes).as_bytes();
                ensure!(tip == checksum, "corrupt veto store journal or run binding");
                let record: VetoRecord = postcard::from_bytes(&bytes)?;
                ensure!(
                    postcard::to_allocvec(&record)? == bytes,
                    "noncanonical veto store record"
                );
                match record {
                    VetoRecord::AdmitMember(peer) => {
                        if !known_members.contains(&peer) {
                            ensure!(
                                known_members.len() < max_targets,
                                "persisted admitted members exceed configured capacity {max_targets}"
                            );
                            known_members.insert(peer);
                        }
                    }
                    VetoRecord::Proof {
                        target,
                        proof_id,
                        proof_bytes,
                    } => {
                        ensure!(
                            proof_bytes.len() == PROOF3_LEN,
                            "invalid persisted Proof3 length"
                        );
                        let proof = Proof3::from_bytes(&proof_bytes)?;
                        let verified = proof.verify(&binding.org, &binding.run_id)?;
                        ensure!(
                            verified.target == target && verified.proof_id == proof_id,
                            "persisted Proof3 metadata mismatch"
                        );
                        if !known_members.contains(&target) {
                            ensure!(
                                known_members.len() < max_targets,
                                "persisted members exceed configured capacity {max_targets}"
                            );
                            known_members.insert(target);
                        }
                        if !vetoed_targets.contains_key(&target) {
                            ensure!(
                                vetoed_targets.len() < max_targets,
                                "persisted veto targets exceed configured capacity {max_targets}"
                            );
                            vetoed_targets.insert(
                                target,
                                VetoTargetMeta {
                                    proof_id,
                                    journal_offset: offset,
                                    published_checkpoint: None,
                                },
                            );
                            Self::cache_hot_proof(&mut hot_proofs, &mut hot_order, target, proof);
                        }
                    }
                    VetoRecord::CheckpointPublished {
                        target,
                        proof_id: _,
                        checkpoint_seq,
                    } => {
                        let meta = vetoed_targets
                            .get_mut(&target)
                            .context("checkpoint publication for unvetoed target")?;
                        meta.published_checkpoint = Some(
                            meta.published_checkpoint
                                .map_or(checkpoint_seq, |old| old.max(checkpoint_seq)),
                        );
                    }
                    VetoRecord::VoteExclusion(peer) => {
                        if !vote_exclusions.contains(&peer) {
                            ensure!(
                                vote_exclusions.len() < DEFAULT_MAX_VETO_TARGETS,
                                "persisted vote exclusions exceed capacity"
                            );
                            vote_exclusions.insert(peer);
                        }
                    }
                    VetoRecord::RetirementFence(peer) => {
                        if !retirement_fences.contains(&peer) {
                            ensure!(
                                retirement_fences.len() < DEFAULT_MAX_VETO_TARGETS,
                                "persisted retirement fences exceed capacity"
                            );
                            retirement_fences.insert(peer);
                        }
                    }
                }
            }
            let mut lock_bytes = [0u8; VETO_LOCK_LEN as usize];
            lock.seek(SeekFrom::Start(0))?;
            lock.read_exact(&mut lock_bytes)?;
            let pinned = &lock_bytes[0..32];
            let dirty_flag = lock_bytes[32];
            ensure!(
                pinned == tip.as_slice(),
                "missing or rolled-back local veto store state"
            );
            ensure!(dirty_flag <= 1, "invalid dirty fence flag in veto LOCK");
            if dirty_flag != 0 {
                ensure!(
                    allow_reconcile,
                    "local veto store dirty fence is set; reconcile and expand storage before serving"
                );
                ensure!(
                    vetoed_targets.len() < max_targets && known_members.len() < max_targets,
                    "cannot clear dirty fence without expanded capacity headroom (targets={}, members={}, max={max_targets})",
                    vetoed_targets.len(),
                    known_members.len()
                );
                lock.seek(SeekFrom::Start(32))?;
                lock.write_all(&[0u8])?;
                lock.sync_data()?;
            }
            journal.seek(SeekFrom::End(0))?;
        }

        Ok(Self {
            binding,
            lock,
            journal,
            tip,
            max_targets,
            dirty_fence: false,
            known_members,
            vetoed_targets,
            vote_exclusions,
            retirement_fences,
            hot_proofs,
            hot_order,
        })
    }

    fn persist_dirty_fence(&mut self) {
        self.dirty_fence = true;
        if self.lock.seek(SeekFrom::Start(32)).is_ok() {
            let _ = self.lock.write_all(&[1u8]);
            let _ = self.lock.sync_data();
        }
    }

    fn cache_hot_proof(
        hot_proofs: &mut BTreeMap<PeerId, Proof3>,
        hot_order: &mut VecDeque<PeerId>,
        target: PeerId,
        proof: Proof3,
    ) {
        if hot_proofs.contains_key(&target) {
            return;
        }
        while hot_proofs.len() >= HOT_PROOF_CACHE_CAP {
            if let Some(evicted) = hot_order.pop_front() {
                hot_proofs.remove(&evicted);
            } else {
                break;
            }
        }
        hot_proofs.insert(target, proof);
        hot_order.push_back(target);
    }

    fn append_raw(&mut self, record: &VetoRecord) -> Result<u64> {
        ensure!(
            !self.dirty_fence,
            "local veto store is dirty-fenced; reconcile before resuming admission"
        );
        let body = postcard::to_allocvec(record)?;
        ensure!(body.len() <= MAX_RECORD, "oversized veto record");
        let tip = *blake3::keyed_hash(&self.tip, &body).as_bytes();
        let mut bytes = Vec::with_capacity(body.len() + 36);
        bytes.extend_from_slice(&(body.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&body);
        bytes.extend_from_slice(&tip);
        // Poison dirty_fence BEFORE any fallible disk write; persist dirty byte on error.
        self.dirty_fence = true;
        let write_res: Result<u64> = (|| {
            let offset = self.journal.seek(SeekFrom::End(0))?;
            self.journal.write_all(&bytes)?;
            self.journal.sync_all()?;
            self.lock.seek(SeekFrom::Start(0))?;
            self.lock.write_all(&tip)?;
            self.lock.sync_data()?;
            Ok(offset)
        })();
        match write_res {
            Ok(offset) => {
                self.tip = tip;
                self.dirty_fence = false;
                Ok(offset)
            }
            Err(err) => {
                self.persist_dirty_fence();
                Err(err)
            }
        }
    }

    /// Durably records an admitted (current or historical) run member after pre-reserving
    /// capacity (`known_members.len() < max_targets`), so late proofs survive restarts (P1-3).
    pub fn admit_member(&mut self, peer: PeerId) -> Result<bool> {
        ensure!(!self.dirty_fence, "local veto store is dirty-fenced");
        if self.known_members.contains(&peer) {
            return Ok(false);
        }
        if self.known_members.len() >= self.max_targets {
            self.persist_dirty_fence();
            bail!(
                "local veto store member capacity ({}) exhausted; stop and restore or expand storage",
                self.max_targets
            );
        }
        self.append_raw(&VetoRecord::AdmitMember(peer))?;
        self.known_members.insert(peer);
        Ok(true)
    }

    /// Returns `true` if `peer` is a known current or historical member.
    pub fn is_known_member(&self, peer: &PeerId) -> bool {
        self.known_members.contains(peer)
    }

    /// Verifies and durably records a [`Proof3`] into the local monotone veto set and
    /// `fraud3/` publication outbox before returning (ADR 012 §8.2).
    ///
    /// Rejects unknown keys (`!admitted_now && !is_known_member`), deduplicates repeat proofs
    /// for an already-vetoed target without allocating a new slot, and persists `dirty_fence`
    /// on capacity exhaustion or persistence failure.
    pub fn record_proof(&mut self, proof: &Proof3, admitted_now: bool) -> Result<VetoStatus> {
        ensure!(
            !self.dirty_fence,
            "local veto store is dirty-fenced; reconcile before resuming admission"
        );
        let verified = proof.verify(&self.binding.org, &self.binding.run_id)?;
        ensure!(
            admitted_now || self.known_members.contains(&verified.target),
            "unknown key cannot allocate a permanent veto slot"
        );
        if let Some(existing) = self.vetoed_targets.get(&verified.target) {
            return Ok(VetoStatus::AlreadyVetoed {
                target: verified.target,
                existing_proof_id: existing.proof_id,
            });
        }
        let needs_member_slot = !self.known_members.contains(&verified.target);
        if self.vetoed_targets.len() >= self.max_targets
            || (needs_member_slot && self.known_members.len() >= self.max_targets)
        {
            self.persist_dirty_fence();
            bail!(
                "local veto store target capacity ({}) exhausted; stop and restore or expand storage",
                self.max_targets
            );
        }
        let record = VetoRecord::Proof {
            target: verified.target,
            proof_id: verified.proof_id,
            proof_bytes: proof.to_bytes().to_vec(),
        };
        let offset = self.append_raw(&record)?;
        self.known_members.insert(verified.target);
        self.vetoed_targets.insert(
            verified.target,
            VetoTargetMeta {
                proof_id: verified.proof_id,
                journal_offset: offset,
                published_checkpoint: None,
            },
        );
        Self::cache_hot_proof(
            &mut self.hot_proofs,
            &mut self.hot_order,
            verified.target,
            *proof,
        );
        Ok(VetoStatus::NewlyVetoed(Box::new(verified)))
    }

    /// Verifies, **immediately fences** live `authority` and self `trainer`, and THEN durably
    /// persists a [`Proof3`] (ADR 012 §8.2, P0-1).
    ///
    /// Guarantees that even if durable persistence fails (e.g., `ENOSPC`, capacity exhaustion,
    /// or an active `dirty_fence`), the verified equivocating key is ALREADY fenced in memory
    /// and (if self) durably fenced in [`TrainerCustodyDir`].
    pub fn record_proof_and_enforce(
        &mut self,
        proof: &Proof3,
        admitted_now: bool,
        authority: Option<&mut AuthorityStore>,
        trainer: Option<&mut TrainerCustodyDir>,
    ) -> Result<VetoStatus> {
        let verified = proof.verify(&self.binding.org, &self.binding.run_id)?;
        ensure!(
            admitted_now || self.known_members.contains(&verified.target),
            "unknown key cannot allocate a permanent veto slot"
        );
        if let Some(auth) = authority {
            auth.install_local_veto(verified.target);
        }
        let mut self_fence_err = None;
        if let Some(custody) = trainer
            && custody.public_key() == verified.target
            && let Err(err) = custody.fence_local_key()
        {
            self_fence_err = Some(err);
        }
        let status = self.record_proof(proof, admitted_now)?;
        if let Some(err) = self_fence_err {
            return Err(err);
        }
        Ok(status)
    }

    /// Installs every permanently excluded target (proof targets, vote exclusions, and
    /// retirement fences) into `authority` (ADR 012 §§8.2, 11.3, P0-3).
    pub fn sync_authority(&self, authority: &mut AuthorityStore) {
        for &target in self
            .vetoed_targets
            .keys()
            .chain(&self.vote_exclusions)
            .chain(&self.retirement_fences)
        {
            authority.install_local_veto(target);
        }
    }

    /// Unions all persisted permanent exclusions into `authority` AND durably fences `trainer`
    /// if its local key is in any permanent exclusion set (P0-2, P0-3).
    pub fn sync_custody(
        &self,
        authority: &mut AuthorityStore,
        trainer: Option<&mut TrainerCustodyDir>,
    ) -> Result<()> {
        self.sync_authority(authority);
        if let Some(custody) = trainer {
            let local = custody.public_key();
            if self.is_vetoed(&local) || self.is_vote_excluded(&local) || self.is_retired(&local) {
                custody.fence_local_key()?;
            }
        }
        Ok(())
    }

    /// Retires `target` from the `fraud3/` retry outbox once a verified signed checkpoint
    /// includes a valid proof for `target`, without ever discarding the permanent local veto.
    pub fn mark_checkpoint_published(
        &mut self,
        target: PeerId,
        proof_id: Digest,
        checkpoint_seq: u64,
    ) -> Result<()> {
        ensure!(!self.dirty_fence, "local veto store is dirty-fenced");
        let meta = self
            .vetoed_targets
            .get(&target)
            .context("cannot mark checkpoint publication for unvetoed target")?;
        if meta
            .published_checkpoint
            .is_some_and(|old| old >= checkpoint_seq)
        {
            return Ok(());
        }
        self.append_raw(&VetoRecord::CheckpointPublished {
            target,
            proof_id,
            checkpoint_seq,
        })?;
        if let Some(meta) = self.vetoed_targets.get_mut(&target) {
            meta.published_checkpoint = Some(
                meta.published_checkpoint
                    .map_or(checkpoint_seq, |old| old.max(checkpoint_seq)),
            );
        }
        Ok(())
    }

    /// Durably records a permanent vote exclusion alongside proof targets.
    pub fn record_vote_exclusion(&mut self, target: PeerId) -> Result<bool> {
        ensure!(!self.dirty_fence, "local veto store is dirty-fenced");
        if self.vote_exclusions.contains(&target) {
            return Ok(false);
        }
        if self.vote_exclusions.len() >= DEFAULT_MAX_VETO_TARGETS {
            self.persist_dirty_fence();
            bail!("local vote exclusion capacity exhausted");
        }
        self.append_raw(&VetoRecord::VoteExclusion(target))?;
        self.vote_exclusions.insert(target);
        Ok(true)
    }

    /// Durably records a permanent retirement fence alongside proof targets.
    pub fn record_retirement_fence(&mut self, target: PeerId) -> Result<bool> {
        ensure!(!self.dirty_fence, "local veto store is dirty-fenced");
        if self.retirement_fences.contains(&target) {
            return Ok(false);
        }
        if self.retirement_fences.len() >= DEFAULT_MAX_VETO_TARGETS {
            self.persist_dirty_fence();
            bail!("local retirement fence capacity exhausted");
        }
        self.append_raw(&VetoRecord::RetirementFence(target))?;
        self.retirement_fences.insert(target);
        Ok(true)
    }

    /// Returns `true` if `peer` is permanently vetoed (independent of hot-cache eviction).
    pub fn is_vetoed(&self, peer: &PeerId) -> bool {
        self.vetoed_targets.contains_key(peer)
    }

    /// Returns `true` if `peer` is permanently excluded from voting (explicitly or via `Proof3`).
    pub fn is_vote_excluded(&self, peer: &PeerId) -> bool {
        self.vote_exclusions.contains(peer) || self.vetoed_targets.contains_key(peer)
    }

    /// Returns `true` if `peer` is permanently retired (explicitly or via `Proof3`).
    pub fn is_retired(&self, peer: &PeerId) -> bool {
        self.retirement_fences.contains(peer) || self.vetoed_targets.contains_key(peer)
    }

    /// Returns `true` if the store has tripped its fail-closed dirty fence.
    pub const fn is_dirty_fenced(&self) -> bool {
        self.dirty_fence
    }

    /// Total number of permanently vetoed targets stored durably.
    pub fn vetoed_count(&self) -> usize {
        self.vetoed_targets.len()
    }

    /// Current number of proofs resident in the bounded 2,048-entry hot cache.
    pub fn hot_cache_len(&self) -> usize {
        self.hot_proofs.len()
    }

    /// Returns all `(target, proof_id)` entries still pending `fraud3/` checkpoint inclusion.
    pub fn pending_outbox(&self) -> Vec<(PeerId, Digest)> {
        self.vetoed_targets
            .iter()
            .filter_map(|(&target, meta)| {
                meta.published_checkpoint
                    .is_none()
                    .then_some((target, meta.proof_id))
            })
            .collect()
    }

    /// Retrieves the verified 781-byte [`Proof3`] for `target`, serving from the 2,048-entry
    /// hot cache on hit or transparently reading & re-verifying from durable storage on miss.
    /// Trips and persists `dirty_fence` if cold reload detects corruption (P1-3).
    pub fn proof_for(&mut self, target: &PeerId) -> Result<Option<Proof3>> {
        if let Some(&proof) = self.hot_proofs.get(target) {
            return Ok(Some(proof));
        }
        let Some(&meta) = self.vetoed_targets.get(target) else {
            return Ok(None);
        };
        let read_res = (|| -> Result<Proof3> {
            self.journal.seek(SeekFrom::Start(meta.journal_offset))?;
            let mut len = [0u8; 4];
            self.journal.read_exact(&mut len)?;
            let n = u32::from_le_bytes(len) as usize;
            ensure!((1..=MAX_RECORD).contains(&n), "invalid veto record length");
            let mut bytes = vec![0u8; n];
            self.journal.read_exact(&mut bytes)?;
            let record: VetoRecord = postcard::from_bytes(&bytes)?;
            ensure!(
                postcard::to_allocvec(&record)? == bytes,
                "noncanonical veto record on cold reload"
            );
            let VetoRecord::Proof {
                target: rec_target,
                proof_id,
                proof_bytes,
            } = record
            else {
                bail!("expected Proof record at offset {}", meta.journal_offset);
            };
            let proof = Proof3::from_bytes(&proof_bytes)?;
            let verified = proof.verify(&self.binding.org, &self.binding.run_id)?;
            ensure!(
                rec_target == *target
                    && verified.target == *target
                    && proof_id == meta.proof_id
                    && verified.proof_id == meta.proof_id,
                "stored Proof3 verification mismatch on cold reload"
            );
            Ok(proof)
        })();
        let _ = self.journal.seek(SeekFrom::End(0));
        let proof = match read_res {
            Ok(proof) => proof,
            Err(err) => {
                self.persist_dirty_fence();
                return Err(err);
            }
        };
        Self::cache_hot_proof(&mut self.hot_proofs, &mut self.hot_order, *target, proof);
        Ok(Some(proof))
    }
}

/// Output of sealing a §11.3 paged checkpoint under [`OperatorSequenceJournal`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SealedPagedCheckpoint {
    /// Operator-signed [`AuthoritySnapshot`] whose `state_root == H("state3", manifest_bytes)`.
    pub snapshot: AuthoritySnapshot,
    /// Signed `authority3/<b>` head (`head3` + `checkpoint3` + `view3`).
    pub head: AuthorityHead3,
    /// Canonical page manifest referencing `pages`.
    pub manifest: CheckpointManifest,
    /// Exact serialized manifest bytes (`<= 1,156` B).
    pub manifest_bytes: Vec<u8>,
    /// Ordered checkpoint pages (`1..=32`, each `<= 1 MiB`).
    pub pages: Vec<Vec<u8>>,
    /// Complete recovered [`PagedCheckpointState`].
    pub state: PagedCheckpointState,
}

/// Independent exclusive monotonic sequence reservation for the pinned operator.
pub struct OperatorSequenceJournal(Journal);
impl OperatorSequenceJournal {
    /// Opens an operator journal, refusing trainer records or mismatched credentials.
    pub fn open_or_init(dir: &Path, binding: Binding, mode: CustodyMode) -> Result<Self> {
        Ok(Self(Journal::open(dir, binding, mode, true)?))
    }
    /// Operator public key.
    pub fn public_key(&self) -> PeerId {
        *self.0.key.public().as_bytes()
    }
    /// Durable writer generation.
    pub fn writer_generation(&self) -> u64 {
        self.0.state.generation
    }
    /// Last synced view and checkpoint sequence, if any.
    pub fn sequence(&self) -> Option<(u64, u64)> {
        self.0.state.sequence
    }
    /// Syncs genesis or the next checkpoint before publishing a head.
    pub fn reserve(&mut self, view_seq: u64, checkpoint_seq: u64) -> Result<()> {
        self.0
            .append(Record::Operator(view_seq, checkpoint_seq, None))
    }

    fn publish(&mut self, snapshot: AuthoritySnapshot) -> Result<AuthoritySnapshot> {
        let c = &snapshot.seal.checkpoint;
        self.0.append(Record::Operator(
            snapshot.grant.view.v,
            c.i,
            Some(c.digest()),
        ))?;
        Ok(snapshot)
    }

    /// Signs the genesis grant and checkpoint and syncs their sequence before release.
    pub fn seal_genesis(
        &mut self,
        view: AuthorityView,
        policy: &RunPolicy,
    ) -> Result<AuthoritySnapshot> {
        ensure!(
            !self.0.failed && self.sequence().is_none() && view.binding == self.0.binding,
            "operator disabled, already started or wrong run"
        );
        let snapshot = AuthoritySnapshot::genesis(view, policy, &self.0.key)?;
        self.publish(snapshot)
    }

    /// Signs the genesis §11.3 paged checkpoint (`authority3/0`, manifest, and pages) and
    /// durably syncs `(v=0, i=0, C_0)` in the operator journal BEFORE returning.
    pub fn seal_genesis_paged(
        &mut self,
        view: AuthorityView,
        policy: &RunPolicy,
        page_size: usize,
    ) -> Result<SealedPagedCheckpoint> {
        ensure!(
            !self.0.failed && self.sequence().is_none() && view.binding == self.0.binding,
            "operator disabled, already started or wrong run"
        );
        let signed_view = SignedAuthorityView::sign(view.clone(), policy, &self.0.key)?;
        let paged_state = PagedCheckpointState::genesis(signed_view.clone(), policy)?;
        let (manifest, pages) = paged_state.split_into_pages(policy, page_size)?;
        let manifest_bytes = manifest.canonical_bytes()?;
        let state_root = manifest.state_root()?;
        let snapshot =
            AuthoritySnapshot::genesis_with_state_root(view, policy, &self.0.key, state_root)?;
        let head = AuthorityHead3::sign(
            snapshot.seal.clone(),
            &signed_view,
            &manifest,
            policy,
            &self.0.key,
        )?;
        let snapshot = self.publish(snapshot)?;
        Ok(SealedPagedCheckpoint {
            snapshot,
            head,
            manifest,
            manifest_bytes,
            pages,
            state: paged_state,
        })
    }

    /// Extends exactly the last synced certificate. An interrupted publication cannot
    /// be replaced by another child of the same parent, even after process loss.
    pub fn seal_next(
        &mut self,
        parent: &AuthoritySnapshot,
        view: AuthorityView,
        policy: &RunPolicy,
        closed_hours: u64,
        inputs: Vec<u8>,
        state: SealedState,
    ) -> Result<AuthoritySnapshot> {
        let c = &parent.seal.checkpoint;
        ensure!(
            !self.0.failed
                && view.binding == self.0.binding
                && self.0.state.checkpoint == Some(parent.verify(policy, self.0.binding)?),
            "wrong operator head or disabled signer"
        );
        let next =
            c.i.checked_add(1)
                .context("checkpoint sequence exhausted")?;
        self.0
            .state
            .check(&Record::Operator(view.v, next, None), true)?;
        ensure!(
            if view.v == parent.grant.view.v {
                view == parent.grant.view
            } else {
                view.parent_v == c.v_digest
            },
            "conflicting grant"
        );
        let snapshot = parent.successor(view, policy, &self.0.key, closed_hours, inputs, state)?;
        self.publish(snapshot)
    }

    /// Extends the exact last synced paged certificate, signing `view3`, `checkpoint3`,
    /// paged manifest (`state3`), and `head3`, and durably syncing `(v, i, C_i)` BEFORE release.
    #[allow(clippy::too_many_arguments)]
    pub fn seal_next_paged(
        &mut self,
        parent: &SealedPagedCheckpoint,
        view: AuthorityView,
        policy: &RunPolicy,
        closed_hours: u64,
        inputs: Vec<u8>,
        mut next_state: PagedCheckpointState,
        page_size: usize,
    ) -> Result<SealedPagedCheckpoint> {
        let parent_snap = &parent.snapshot;
        let c = &parent_snap.seal.checkpoint;
        let parent_state_root = parent.manifest.state_root()?;
        ensure!(
            !self.0.failed
                && view.binding == self.0.binding
                && self.0.state.checkpoint
                    == Some(parent_snap.verify_with_state_root(
                        policy,
                        self.0.binding,
                        Some(parent_state_root),
                        false,
                    )?),
            "wrong operator paged head or disabled signer"
        );
        let next =
            c.i.checked_add(1)
                .context("checkpoint sequence exhausted")?;
        self.0
            .state
            .check(&Record::Operator(view.v, next, None), true)?;
        ensure!(
            if view.v == parent_snap.grant.view.v {
                view == parent_snap.grant.view
            } else {
                view.parent_v == c.v_digest
            },
            "conflicting grant"
        );

        let delta = closed_hours
            .checked_sub(c.closed_hours)
            .context("closed_hours regressed")?;
        if !inputs.is_empty() {
            ensure!(delta <= 1, "non-empty cut cannot skip multiple hours");
        }
        // Compute exact post-aging and mid-hour view-transition state purely without signing
        // any throwaway checkpoint under the operator key.
        let raw_sealed = next_state.to_sealed_state();
        let (projected_sealed, empty_cuts) = parent_snap.project_successor_state(
            &view,
            policy,
            closed_hours,
            &inputs,
            raw_sealed.clone(),
        )?;
        let signed_view = SignedAuthorityView::sign(view.clone(), policy, &self.0.key)?;
        next_state.signed_view = signed_view;
        next_state.scores = projected_sealed.scores;
        next_state.writers = projected_sealed.writers;
        next_state.writer_epoch = projected_sealed.writer_epoch;
        next_state.genesis_v = projected_sealed.genesis_v;
        next_state.empty_cuts = empty_cuts;

        let (manifest, pages) = next_state.split_into_pages(policy, page_size)?;
        let manifest_bytes = manifest.canonical_bytes()?;
        let state_root = manifest.state_root()?;
        let snapshot = parent_snap.successor_with_state_root(
            view,
            policy,
            &self.0.key,
            closed_hours,
            inputs,
            raw_sealed,
            state_root,
        )?;
        ensure!(
            snapshot.state == next_state.to_sealed_state(),
            "sealed paged checkpoint state diverged from AuthoritySnapshot"
        );
        let head = AuthorityHead3::sign(
            snapshot.seal.clone(),
            &snapshot.grant,
            &manifest,
            policy,
            &self.0.key,
        )?;
        let snapshot = self.publish(snapshot)?;
        Ok(SealedPagedCheckpoint {
            snapshot,
            head,
            manifest,
            manifest_bytes,
            pages,
            state: next_state,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs,
        os::unix::fs::{PermissionsExt, symlink},
    };

    fn binding() -> Binding {
        Binding {
            org: [1; 32],
            run_id: [2; 32],
            policy_digest: [3; 32],
        }
    }
    fn reopen(public_key: PeerId) -> CustodyMode {
        CustodyMode::Open {
            public_key,
            min_generation: 1,
        }
    }

    /// Scenario: Crash after the selector sync before signing, after signing, or before sending.
    /// Guarantees: Restart closes the entire selector, preserves the agreement and forces recovery.
    #[test]
    fn restart_fences_writer_and_interrupted_selectors() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path().canonicalize()?.join("identity");
        let mut a = TrainerCustodyDir::open_or_init(&dir, binding(), CustodyMode::Init)?;
        let key = a.public_key();
        assert_eq!(a.writer_generation(), 1);
        assert!(!a.requires_clustered_recovery());
        assert!(TrainerCustodyDir::open_or_init(&dir, binding(), reopen(key)).is_err());
        assert_eq!(fs::metadata(&dir)?.permissions().mode() & 0o777, 0o700);
        for name in ["key", "journal", "LOCK"] {
            assert_eq!(
                fs::metadata(dir.join(name))?.permissions().mode() & 0o777,
                0o600
            );
        }
        a.mark_ownership_started()?;
        a.record_trusted_time(12345)?;
        for stage in 0..3 {
            a.reserve_selector(stage, 7, [4; 32], b"agreement")?;
            if stage > 0 {
                let _signature = a.inner.key.sign(b"result");
            }
            if stage == 2 {
                a.close_selector(stage, 7);
            }
        }
        assert!(a.is_active(1, 0, 7));
        drop(a);
        let mut b = TrainerCustodyDir::open_or_init(&dir, binding(), reopen(key))?;
        assert!(b.requires_clustered_recovery());
        assert_eq!(b.last_trusted_utc_ms(), 12345);
        assert!(b.record_trusted_time(12344).is_err());
        assert_eq!(b.writer_generation(), 2);
        for stage in 0..3 {
            assert_eq!(
                b.selector_floor(stage).unwrap().agreement_bytes,
                b"agreement"
            );
            assert!(!b.is_active(2, stage, 7));
            for r in [6, 7] {
                assert!(b.reserve_selector(stage, r, [4; 32], b"agreement").is_err());
            }
            b.reserve_selector(stage, 8, [5; 32], b"other")?;
            assert!(!b.is_active(1, stage, 8));
        }
        drop(b);
        assert!(TrainerCustodyDir::open_or_init(&dir, binding(), CustodyMode::Init).is_err());
        let fresh = TrainerCustodyDir::open_or_init(
            &dir.with_file_name("new"),
            binding(),
            CustodyMode::Init,
        )?;
        assert_ne!(key, fresh.public_key());
        assert!(fresh.selector_floor(0).is_none() && !fresh.requires_clustered_recovery());
        Ok(())
    }

    /// Scenario: Replace or corrupt the key, namespace, journal, writer generation or path.
    /// Guarantees: A missing signer or even a valid truncated prefix fails closed without rekeying.
    #[test]
    fn damaged_or_rolled_back_state_is_disabled() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        for fault in 0..12 {
            let dir = root.join(fault.to_string());
            let mut t = TrainerCustodyDir::open_or_init(&dir, binding(), CustodyMode::Init)?;
            let key = t.public_key();
            let journal = dir.join("journal");
            let prefix = fs::read(&journal)?;
            t.reserve_selector(1, 10, [1; 32], b"bytes")?;
            drop(t);
            let mut b = binding();
            let mut mode = reopen(key);
            match fault {
                0 => fs::remove_file(&journal)?,
                1 => fs::write(&journal, [7; 33])?,
                2 => fs::write(&journal, prefix)?,
                3 => fs::remove_file(dir.join("key"))?,
                4 => fs::hard_link(dir.join("key"), root.join("alias"))?,
                5 => {
                    fs::rename(&journal, root.join("outside"))?;
                    symlink(root.join("outside"), &journal)?;
                }
                6 => fs::set_permissions(&dir, fs::Permissions::from_mode(0o755))?,
                7 => b.run_id[1] ^= 1,
                8 => b.org[2] ^= 1,
                9 => b.policy_digest[0] ^= 1,
                10 => {
                    mode = CustodyMode::Open {
                        public_key: key,
                        min_generation: 2,
                    }
                }
                _ => {
                    fs::rename(&dir, root.join("real"))?;
                    symlink(root.join("real"), &dir)?;
                }
            }
            assert!(
                TrainerCustodyDir::open_or_init(&dir, b, mode).is_err(),
                "fault {fault}"
            );
        }
        Ok(())
    }

    /// Scenario: Retry an immutable result and reopen the operator journal across an event.
    /// Guarantees: Only identical live bytes replay and no operator sequence can be published twice.
    #[test]
    fn replay_and_operator_sequences() -> Result<()> {
        let mut cell = SingleAssignmentCell::default();
        assert_eq!(*cell.install([1; 64])?, [1; 64]);
        cell.install([1; 64])?;
        assert!(cell.install([2; 64]).is_err());
        cell.close();
        assert!(cell.replay().is_err() && cell.install([1; 64]).is_err());
        let temp = tempfile::tempdir()?;
        let dir = temp.path().canonicalize()?.join("operator");
        let mut j = OperatorSequenceJournal::open_or_init(&dir, binding(), CustodyMode::Init)?;
        let key = j.public_key();
        assert!(OperatorSequenceJournal::open_or_init(&dir, binding(), reopen(key)).is_err());
        j.reserve(0, 0)?;
        j.reserve(0, 1)?;
        j.reserve(1, 2)?;
        drop(j);
        let mut j = OperatorSequenceJournal::open_or_init(&dir, binding(), reopen(key))?;
        assert_eq!(j.sequence(), Some((1, 2)));
        for (v, i) in [(1, 2), (0, 3), (3, 3), (1, 4)] {
            assert!(j.reserve(v, i).is_err());
        }
        j.reserve(2, 3)
    }

    /// Scenario: Reopen an operator after sealing a grant and try publishing a second child.
    /// Guarantees: The signing key remains in custody and only the exact durable head extends.
    #[test]
    fn durable_certificate_parent() -> Result<()> {
        use crate::core::{RunMode, StagePolicy};
        let temp = tempfile::tempdir()?;
        let dir = temp.path().canonicalize()?.join("operator");
        let key = SecretKey::generate();
        let public = *key.public().as_bytes();
        let p = RunPolicy::new(
            RunMode::Small,
            public,
            10_000,
            vec![StagePolicy {
                seed_keys: vec![[1; 32], [2; 32]],
                small_pins: Some([[1; 32], [2; 32]]),
            }],
            std::time::Duration::from_secs(60),
        )?;
        let b = Binding {
            policy_digest: p.digest()?,
            ..binding()
        };
        let view = AuthorityView::genesis(b, &p, [8; 32])?;
        let mut j = OperatorSequenceJournal::open_or_init(&dir, b, CustodyMode::Provision(key))?;
        let g = j.seal_genesis(view.clone(), &p)?;
        assert!(j.seal_genesis(view.clone(), &p).is_err());
        let h = j.seal_next(&g, view.clone(), &p, 1, vec![], g.state.clone())?;
        drop(j);
        let mut j = OperatorSequenceJournal::open_or_init(&dir, b, reopen(public))?;
        assert!(
            j.seal_next(&g, view.clone(), &p, 1, vec![1], g.state.clone())
                .is_err()
        );
        let successor = view.successor(&p, 4_000_000)?;
        let next = j.seal_next(&h, successor, &p, 1, vec![], h.state.clone())?;
        assert_eq!(j.sequence(), Some((1, 2)));
        next.verify(&p, b)?;
        Ok(())
    }

    fn make_commitment(
        b: Binding,
        reducer: PeerId,
        agreement: Digest,
        stage: u16,
        round: u64,
        role: crate::net::protocol::commitment::CommitmentRole,
        mean_byte: u8,
    ) -> ChunkCommitment {
        use crate::net::protocol::{
            commitment::{CommitmentKind, CommitmentPrecision},
            matchmaking::GlobalChunkIndex,
        };
        let mut bitmap = [0u8; 32];
        bitmap[0] = 0x01;
        ChunkCommitment {
            role,
            kind: CommitmentKind::Mean,
            precision: CommitmentPrecision::Fp24,
            org: b.org,
            run_id: b.run_id,
            view_digest: [0x33; 32],
            agreement_digest: agreement,
            stage,
            round,
            group_id: [0x55; 16],
            chunk_index: GlobalChunkIndex(0),
            reducer,
            elements: 3,
            positive_bitmap: bitmap,
            weight_sum: 1024,
            input_digest: [0x66; 32],
            mean_hash: [mean_byte; 32],
        }
    }

    fn make_proof_for_key(b: Binding, key: &SecretKey, round: u64) -> Result<Proof3> {
        use crate::net::protocol::commitment::CommitmentRole;
        let peer = *key.public().as_bytes();
        let c1 = make_commitment(b, peer, [0x44; 32], 0, round, CommitmentRole::Primary, 0x11);
        let c2 = make_commitment(b, peer, [0x44; 32], 0, round, CommitmentRole::Primary, 0x22);
        let s1 = SignedChunkCommitment::sign(&c1, key)?;
        let s2 = SignedChunkCommitment::sign(&c2, key)?;
        Ok(Proof3::from_pair(s1, s2, &b.org, &b.run_id)?.proof)
    }

    /// Scenario: Exercise single-obligation signing on `TrainerCustodyDir` across active
    /// reservations, identical retries, conflicting second claims, role separation, selector
    /// close, process restart, and verified self-equivocation fencing (ADR 012 §§3.2, 8.1–8.2).
    /// Guarantees: No unsafe second signature can be produced for the same obligation, retries
    /// replay identical bytes, independent roles stay separate, restart closes prior selectors,
    /// and a verified self-Proof3 immediately fences local signing.
    #[test]
    fn safe_single_obligation_signing_replays_blocks_conflicts_and_fences_restart() -> Result<()> {
        use crate::net::protocol::commitment::{CommitmentPrecision, CommitmentRole};
        use crate::net::protocol::matchmaking::GlobalChunkIndex;

        let temp = tempfile::tempdir()?;
        let dir = temp.path().canonicalize()?.join("trainer");
        let veto_dir = temp.path().canonicalize()?.join("veto");
        let b = binding();
        let agreement = [0x44; 32];

        let mut signer = TrainerCustodyDir::open_or_init(&dir, b, CustodyMode::Init)?;
        let key_pub = signer.public_key();
        let gen1 = signer.writer_generation();

        // Cannot sign before durable selector reservation.
        let primary_c = make_commitment(b, key_pub, agreement, 0, 5, CommitmentRole::Primary, 0xaa);
        assert!(signer.sign_chunk_commitment(gen1, &primary_c).is_err());
        assert!(
            signer
                .sign_snapshot_root(gen1, 0, 5, agreement, 10, 4, [0x77; 32])
                .is_err()
        );

        // Reserve selector durably, then sign snapshot root and chunk commitment.
        signer.reserve_selector(0, 5, agreement, b"signed-agreement")?;
        let root1 = signer.sign_snapshot_root(gen1, 0, 5, agreement, 10, 4, [0x77; 32])?;
        // Identical retry replays exact signed root.
        let root1_replay = signer.sign_snapshot_root(gen1, 0, 5, agreement, 10, 4, [0x77; 32])?;
        assert_eq!(root1, root1_replay);
        // Conflicting root or weight is refused.
        assert!(
            signer
                .sign_snapshot_root(gen1, 0, 5, agreement, 10, 4, [0x78; 32])
                .is_err()
        );
        assert!(
            signer
                .sign_snapshot_root(gen1, 0, 5, agreement, 11, 4, [0x77; 32])
                .is_err()
        );

        // Sign Primary chunk commitment; identical retry replays exact bytes.
        let sig_primary = signer.sign_chunk_commitment(gen1, &primary_c)?;
        let sig_primary_replay = signer.sign_chunk_commitment(gen1, &primary_c)?;
        assert_eq!(sig_primary.to_bytes(), sig_primary_replay.to_bytes());

        // Conflicting Mean, ZeroDenominator, or mutated view/group/elements on SAME
        // `(stage, round, A, role, k)` cell MUST fail closed (P1-4)!
        let conflict_mean =
            make_commitment(b, key_pub, agreement, 0, 5, CommitmentRole::Primary, 0xbb);
        assert!(signer.sign_chunk_commitment(gen1, &conflict_mean).is_err());
        let mut conflict_group = primary_c;
        conflict_group.group_id = [0x99; 16];
        assert!(signer.sign_chunk_commitment(gen1, &conflict_group).is_err());
        let mut conflict_view = primary_c;
        conflict_view.view_digest = [0x88; 32];
        assert!(signer.sign_chunk_commitment(gen1, &conflict_view).is_err());
        let conflict_zero = ChunkCommitment::zero_denominator(
            CommitmentRole::Primary,
            CommitmentPrecision::Fp24,
            b.org,
            b.run_id,
            [0x33; 32],
            agreement,
            0,
            5,
            [0x55; 16],
            GlobalChunkIndex(0),
            key_pub,
            3,
        )?;
        assert!(signer.sign_chunk_commitment(gen1, &conflict_zero).is_err());

        // Different role (Audit) on same chunk is a separate obligation and cannot form Proof3.
        let audit_c = make_commitment(b, key_pub, agreement, 0, 5, CommitmentRole::Audit, 0xcc);
        let sig_audit = signer.sign_chunk_commitment(gen1, &audit_c)?;
        assert!(Proof3::from_pair(sig_primary, sig_audit, &b.org, &b.run_id).is_err());

        // Detached standby draining (P2-2): advancing to round 6 keeps round 5 Backup draining
        // alive until `close_draining`, while Primary on round 5 is no longer allowed.
        let agreement6 = [0x46; 32];
        signer.reserve_selector(0, 6, agreement6, b"round-6-agreement")?;
        let mut draining_backup =
            make_commitment(b, key_pub, agreement, 0, 5, CommitmentRole::Backup, 0xcd);
        draining_backup.positive_bitmap[0] = 0x03;
        draining_backup.weight_sum = 2048;
        let sig_drain = signer.sign_chunk_commitment(gen1, &draining_backup)?;
        assert_eq!(
            signer
                .sign_chunk_commitment(gen1, &draining_backup)?
                .to_bytes(),
            sig_drain.to_bytes()
        );
        // Primary on draining round 5 is refused.
        let mut r5_p2 = primary_c;
        r5_p2.chunk_index = GlobalChunkIndex(1);
        assert!(signer.sign_chunk_commitment(gen1, &r5_p2).is_err());
        signer.close_draining(0, 5);
        assert!(
            signer
                .sign_chunk_commitment(gen1, &draining_backup)
                .is_err()
        );

        // Closing selector permanently prevents further signing on round 6.
        signer.close_selector(0, 6);
        let r6_c_early =
            make_commitment(b, key_pub, agreement6, 0, 6, CommitmentRole::Primary, 0xdd);
        assert!(signer.sign_chunk_commitment(gen1, &r6_c_early).is_err());
        drop(signer);

        // Restart closes round 6 floor and fences stale generation.
        let mut signer = TrainerCustodyDir::open_or_init(&dir, b, reopen(key_pub))?;
        let gen2 = signer.writer_generation();
        assert_eq!(gen2, gen1 + 1);
        assert!(signer.sign_chunk_commitment(gen1, &primary_c).is_err());
        assert!(signer.sign_chunk_commitment(gen2, &primary_c).is_err());
        assert!(signer.reserve_selector(0, 6, agreement6, b"again").is_err());

        // Reserve round 7, then verify a self-Proof3 immediately AND durably fences local signing
        // across restart (P0-2)!
        let agreement7 = [0x47; 32];
        signer.reserve_selector(0, 7, agreement7, b"round-7")?;
        let self_secret = signer.endpoint_key();
        let self_proof = make_proof_for_key(b, &self_secret, 7)?;
        let mut veto = LocalVetoStore::open_or_init(&veto_dir, b, VetoStoreMode::Init, 16)?;
        let status = veto.record_proof_and_enforce(&self_proof, true, None, Some(&mut signer))?;
        assert!(matches!(status, VetoStatus::NewlyVetoed(_)));
        assert!(signer.is_key_fenced());
        let r7_c = make_commitment(b, key_pub, agreement7, 0, 7, CommitmentRole::Primary, 0xdd);
        assert!(signer.sign_chunk_commitment(gen2, &r7_c).is_err());
        assert!(
            signer
                .reserve_selector(0, 8, agreement7, b"round-8")
                .is_err()
        );
        drop(signer);

        // Reopen fenced trainer after restart: local key MUST remain fenced (P0-2)!
        let mut reopened_signer = TrainerCustodyDir::open_or_init(&dir, b, reopen(key_pub))?;
        assert!(reopened_signer.is_key_fenced());
        assert!(
            reopened_signer
                .reserve_selector(0, 8, agreement7, b"round-8")
                .is_err()
        );
        assert!(reopened_signer.record_trusted_time(999).is_err());
        Ok(())
    }

    /// Scenario: Record 2,049 distinct `Proof3` targets (exceeding the 2,048-entry hot cache),
    /// reject unknown keys, accept a late proof against a historical member after restart,
    /// retire a published proof from the `fraud3/` outbox without losing the veto, preserve
    /// permanent vote exclusions & retirement fences, and inject capacity-exhaustion and
    /// disk-corruption faults (ADR 012 §§8.2, 14, P0-02, P0-11, Carbon P1-6).
    /// Guarantees: All 2,049 targets remain excluded through cache eviction and restart, cold
    /// proofs reload & verify from disk, unknown keys allocate zero slots, capacity exhaustion
    /// trips `dirty_fence` until expanded, and truncated/corrupt veto journals fail closed.
    #[test]
    fn local_veto_store_2049_targets_cache_eviction_restart_historical_and_faults() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        let dir = root.join("veto");
        let b = binding();

        // Use a dedicated batch of 2,049 targets (> HOT_PROOF_CACHE_CAP == 2,048).
        let target_count = HOT_PROOF_CACHE_CAP + 1;
        let mut store =
            LocalVetoStore::open_or_init(&dir, b, VetoStoreMode::Init, DEFAULT_MAX_VETO_TARGETS)?;

        // Historical voter admitted now; will be revoked by a late proof AFTER restart.
        let hist_key = SecretKey::from_bytes(&[0xfe; 32]);
        let hist_peer = *hist_key.public().as_bytes();
        assert!(store.admit_member(hist_peer)?);

        // Unknown key cannot allocate a permanent slot.
        let unknown_key = SecretKey::from_bytes(&[0xfd; 32]);
        let unknown_proof = make_proof_for_key(b, &unknown_key, 1)?;
        assert!(store.record_proof(&unknown_proof, false).is_err());
        assert_eq!(store.vetoed_count(), 0);

        // Permanent vote exclusion and retirement fence stored alongside proof targets.
        let vote_excl = [0xaa; 32];
        let retired_peer = [0xbb; 32];
        assert!(store.record_vote_exclusion(vote_excl)?);
        assert!(store.record_retirement_fence(retired_peer)?);

        // Insert 2,049 distinct admitted targets.
        let mut first_target = [0u8; 32];
        let mut first_proof_id = [0u8; 32];
        let mut first_key_opt = None;
        for i in 0..target_count {
            let mut seed = [0u8; 32];
            seed[0..4].copy_from_slice(&((i as u32) + 1).to_le_bytes());
            let key = SecretKey::from_bytes(&seed);
            let proof = make_proof_for_key(b, &key, 1)?;
            let status = store.record_proof(&proof, true)?;
            let VetoStatus::NewlyVetoed(v) = status else {
                bail!("expected NewlyVetoed for target {i}");
            };
            if i == 0 {
                first_target = v.target;
                first_proof_id = v.proof_id;
                first_key_opt = Some(key);
            }
        }
        assert_eq!(store.vetoed_count(), target_count);
        assert_eq!(store.hot_cache_len(), HOT_PROOF_CACHE_CAP);
        // Target 0 was evicted from hot cache, yet stays permanently vetoed & cold-reloadable!
        assert!(store.is_vetoed(&first_target));
        assert!(store.is_vote_excluded(&first_target));
        assert!(store.is_retired(&first_target));
        let reloaded = store
            .proof_for(&first_target)?
            .expect("evicted target 0 proof must reload from disk");
        assert_eq!(reloaded.proof_id(), first_proof_id);

        // Second distinct valid proof for target 0 deduplicates without consuming another slot.
        let alt_proof = make_proof_for_key(b, first_key_opt.as_ref().unwrap(), 99)?;
        assert_ne!(alt_proof.proof_id(), first_proof_id);
        let dup = store.record_proof(&alt_proof, true)?;
        assert_eq!(
            dup,
            VetoStatus::AlreadyVetoed {
                target: first_target,
                existing_proof_id: first_proof_id
            }
        );
        assert_eq!(store.vetoed_count(), target_count);

        // Mark target 0 published in a verified signed checkpoint -> leaves outbox, KEEPS veto!
        assert_eq!(store.pending_outbox().len(), target_count);
        store.mark_checkpoint_published(first_target, alt_proof.proof_id(), 7)?;
        assert_eq!(store.pending_outbox().len(), target_count - 1);
        assert!(store.is_vetoed(&first_target));
        drop(store);

        // Reopen after restart: all 2,049 targets, outbox state, vote exclusions, retirement
        // fences, and historical membership survive intact!
        let mut reopened =
            LocalVetoStore::open_or_init(&dir, b, VetoStoreMode::Open, DEFAULT_MAX_VETO_TARGETS)?;
        assert_eq!(reopened.vetoed_count(), target_count);
        assert_eq!(reopened.hot_cache_len(), HOT_PROOF_CACHE_CAP);
        assert_eq!(reopened.pending_outbox().len(), target_count - 1);
        assert!(reopened.is_vetoed(&first_target));
        assert!(reopened.is_vote_excluded(&vote_excl));
        assert!(reopened.is_retired(&retired_peer));
        assert!(reopened.is_known_member(&hist_peer));
        // Late proof against historical member succeeds even with `admitted_now = false`.
        let late_proof = make_proof_for_key(b, &hist_key, 3)?;
        assert!(matches!(
            reopened.record_proof(&late_proof, false)?,
            VetoStatus::NewlyVetoed(_)
        ));
        assert!(reopened.is_vetoed(&hist_peer));
        drop(reopened);

        // Capacity exhaustion trips persistent dirty_fence AND record_proof_and_enforce STILL
        // fences the live trainer BEFORE persistence fails (P0-1, P1-3)!
        let cap_dir = root.join("cap");
        let mut capped = LocalVetoStore::open_or_init(&cap_dir, b, VetoStoreMode::Init, 1)?;
        let k1 = SecretKey::from_bytes(&[0xa1; 32]);
        let k2 = SecretKey::from_bytes(&[0xa2; 32]);
        capped.record_proof(&make_proof_for_key(b, &k1, 1)?, true)?;
        // Deduplicated checkpoint publication does not append redundant bytes.
        let j_before = fs::metadata(cap_dir.join("veto.journal"))?.len();
        capped.mark_checkpoint_published(*k1.public().as_bytes(), [1; 32], 5)?;
        let j_after_1 = fs::metadata(cap_dir.join("veto.journal"))?.len();
        capped.mark_checkpoint_published(*k1.public().as_bytes(), [1; 32], 5)?;
        assert_eq!(fs::metadata(cap_dir.join("veto.journal"))?.len(), j_after_1);
        assert!(j_after_1 > j_before);

        // Enforce-before-persist (P0-1): capacity is full (1/1), so record_proof_and_enforce
        // MUST fail persistence while STILL fencing `self_trainer` durably!
        let self_t_dir = root.join("self-t");
        let mut self_trainer =
            TrainerCustodyDir::open_or_init(&self_t_dir, b, CustodyMode::Provision(k2.clone()))?;
        let k2_proof = make_proof_for_key(b, &k2, 1)?;
        assert!(
            capped
                .record_proof_and_enforce(&k2_proof, true, None, Some(&mut self_trainer))
                .is_err()
        );
        assert!(self_trainer.is_key_fenced());
        assert!(capped.is_dirty_fenced());
        assert!(capped.admit_member([0xcc; 32]).is_err());
        drop(capped);

        // Persistent dirty_fence (P1-3): normal Open fails even with expanded max_targets=2,
        // reconcile_and_open with unchanged max_targets=1 fails, and reconcile_and_open(2) recovers!
        assert!(LocalVetoStore::open_or_init(&cap_dir, b, VetoStoreMode::Open, 1).is_err());
        assert!(LocalVetoStore::open_or_init(&cap_dir, b, VetoStoreMode::Open, 2).is_err());
        assert!(LocalVetoStore::reconcile_and_open(&cap_dir, b, 1).is_err());
        let mut expanded = LocalVetoStore::reconcile_and_open(&cap_dir, b, 2)?;
        assert!(!expanded.is_dirty_fenced());
        expanded.record_proof(&k2_proof, true)?;
        assert_eq!(expanded.vetoed_count(), 2);
        drop(expanded);

        // Pre-admission capacity reservation in admit_member (P1-3).
        let adm_dir = root.join("adm-cap");
        let mut adm = LocalVetoStore::open_or_init(&adm_dir, b, VetoStoreMode::Init, 1)?;
        assert!(adm.admit_member([0xd1; 32])?);
        assert!(adm.admit_member([0xd2; 32]).is_err());
        assert!(adm.is_dirty_fenced());
        drop(adm);
        assert!(LocalVetoStore::open_or_init(&adm_dir, b, VetoStoreMode::Open, 1).is_err());

        // Cold-reload corruption in `proof_for` trips and persists dirty_fence (P1-3).
        let cold_dir = root.join("cold-corrupt");
        let mut cold = LocalVetoStore::open_or_init(&cold_dir, b, VetoStoreMode::Init, 4)?;
        cold.record_proof(&make_proof_for_key(b, &k1, 1)?, true)?;
        // Force k1 out of hot cache cleanly by clearing hot_proofs directly in unit test, then corrupt file!
        cold.hot_proofs.clear();
        cold.hot_order.clear();
        fs::write(cold_dir.join("veto.journal"), [0xee; 16])?;
        assert!(cold.proof_for(k1.public().as_bytes()).is_err());
        assert!(cold.is_dirty_fenced());
        drop(cold);
        assert!(LocalVetoStore::open_or_init(&cold_dir, b, VetoStoreMode::Open, 4).is_err());

        // Disk corruption, truncation, torn trailing record, wrong policy_digest, hardlink,
        // symlink, extra file, missing/ephemeral dir, and bad perms fail closed (Carbon P1-6).
        for fault in 0..12 {
            let fdir = root.join(format!("veto-fault-{fault}"));
            let mut s = LocalVetoStore::open_or_init(&fdir, b, VetoStoreMode::Init, 4)?;
            let prefix = fs::read(fdir.join("veto.journal"))?;
            s.record_proof(&make_proof_for_key(b, &k1, 1)?, true)?;
            drop(s);
            let mut check_b = b;
            match fault {
                0 => fs::write(fdir.join("veto.journal"), prefix)?,
                1 => fs::write(fdir.join("veto.journal"), [0xee; 40])?,
                2 => fs::remove_file(fdir.join("veto.journal"))?,
                3 => check_b.org[0] ^= 1,
                4 => check_b.run_id[0] ^= 1,
                5 => check_b.policy_digest[0] ^= 1,
                6 => {
                    // Torn trailing bytes appended to journal.
                    let mut raw = fs::read(fdir.join("veto.journal"))?;
                    raw.extend_from_slice(&[0x05, 0x00, 0x00, 0x00, 0xaa]);
                    fs::write(fdir.join("veto.journal"), raw)?;
                }
                7 => fs::hard_link(fdir.join("veto.journal"), root.join("veto-alias"))?,
                8 => {
                    fs::rename(fdir.join("veto.journal"), root.join("veto-outside"))?;
                    symlink(root.join("veto-outside"), fdir.join("veto.journal"))?;
                }
                9 => fs::write(fdir.join("extra"), b"unexpected")?,
                10 => {
                    // Ephemeral/wiped directory replacement on Open.
                    fs::remove_dir_all(&fdir)?;
                    fs::create_dir(&fdir)?;
                    fs::set_permissions(&fdir, fs::Permissions::from_mode(0o700))?;
                }
                _ => fs::set_permissions(&fdir, fs::Permissions::from_mode(0o755))?,
            }
            assert!(
                LocalVetoStore::open_or_init(&fdir, check_b, VetoStoreMode::Open, 4).is_err(),
                "veto fault {fault} must fail closed"
            );
        }
        Ok(())
    }
}
