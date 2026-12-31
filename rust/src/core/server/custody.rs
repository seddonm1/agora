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
        authority::{AuthoritySnapshot, AuthorityView, Binding, SealedState},
    },
};
use anyhow::{Context, Result, ensure};
use iroh::SecretKey;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

const MAX_RECORD: usize = (1 << 20) + 128;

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
}
#[derive(Default)]
struct State {
    generation: u64,
    floors: BTreeMap<u16, Selector>,
    ownership: bool,
    sequence: Option<(u64, u64)>,
    checkpoint: Option<Digest>,
    utc: u64,
}
impl State {
    fn check(&self, r: &Record, operator: bool) -> Result<()> {
        let ok = match r {
            Record::Startup(n) => self.generation.checked_add(1) == Some(*n),
            _ if self.generation == 0 => false,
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
    active: BTreeMap<u16, u64>,
}
impl TrainerCustodyDir {
    /// Initializes or reopens private state and advances the durable writer generation.
    pub fn open_or_init(dir: &Path, binding: Binding, mode: CustodyMode) -> Result<Self> {
        let inner = Journal::open(dir, binding, mode, false)?;
        let recovery = inner.state.ownership;
        Ok(Self {
            inner,
            recovery,
            active: BTreeMap::new(),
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
        self.inner.append(Record::TrustedTime(ms))
    }
    /// Highest reserved selector, including a reservation interrupted before send.
    pub fn selector_floor(&self, stage: u16) -> Option<&Selector> {
        self.inner.state.floors.get(&stage)
    }
    /// Reserves the entire selector and signed agreement before releasing any work.
    pub fn reserve_selector(
        &mut self,
        stage: u16,
        round: u64,
        agreement_digest: Digest,
        agreement_bytes: &[u8],
    ) -> Result<()> {
        ensure!(agreement_bytes.len() <= 1 << 20, "oversized agreement");
        self.inner.append(Record::Reserve(Selector {
            stage,
            round,
            agreement_digest,
            agreement_bytes: agreement_bytes.to_vec(),
        }))?;
        self.active.insert(stage, round);
        Ok(())
    }
    /// Checks the live writer and current in-process reservation. All restart floors are closed.
    pub fn is_active(&self, generation: u64, stage: u16, round: u64) -> bool {
        !self.inner.failed
            && self.writer_generation() == generation
            && self.active.get(&stage) == Some(&round)
    }
    /// Retires a selector without erasing the durable floor.
    pub fn close_selector(&mut self, stage: u16, round: u64) {
        if self.active.get(&stage) == Some(&round) {
            self.active.remove(&stage);
        }
    }
    /// Must complete before first ownership, including an uncertain scatter.
    pub fn mark_ownership_started(&mut self) -> Result<()> {
        ensure!(!self.inner.failed, "signer disabled");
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
}
