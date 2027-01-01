//! Hardened persistent storage guard, identity/manifest management, disk quota
//! checks, and offline `docs.redb` verification for long-running Full Observers (ADR 010).
//!
//! Enforces:
//! - Descriptor-relative no-follow path traversal on macOS and Linux (`openat` +
//!   `O_NOFOLLOW | O_DIRECTORY`),
//! - Trusted ancestor ownership (`0` or `euid`) and writability (rejecting group- or
//!   world-writable non-sticky ancestors),
//! - `0700` directory / `0600` file permissions consistently at startup, live checks, and reopen,
//!   current-UID ownership, no symlinks, no special files, no hard links (`nlink == 1`),
//!   local filesystem checks, and no nested mounts (`st_dev` + root inode retention),
//! - Permanent `DIR/LOCK` exclusive OS lock via `File::try_lock` with inode re-verification,
//!   retained by an `Arc<StateLockHandle>` across offline blocking hydration and shutdown,
//! - Stable `endpoint.key` (32 raw bytes), creator-only `seed.key` (32 raw bytes), and
//!   strict version-1 `manifest.json` (string-only `"create"`/`"join"` origin) published
//!   atomically after both stores flush,
//! - Streaming offline `SignedEntry::verify` + capability/author validation before spawning
//!   `Docs::persistent`,
//! - Defensible disk quota / row-count guards (warn at 80%, stop admission at 90% or
//!   `>= 262,144` rows).

use std::{
    fs::{self, File},
    io::{ErrorKind, Read, Write},
    path::{Component, Path, PathBuf},
    str::FromStr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use anyhow::{Context, Result, bail, ensure};
use iroh::SecretKey;
use iroh_docs::{
    Author, AuthorId, CapabilityKind, Entry, NamespaceId, NamespaceSecret,
    store::{Query, Store as DocsStore},
};
use serde::{Deserialize, Deserializer, Serialize, de};
use tokio::sync::mpsc;

use crate::{
    core::server::descriptor::{format_hex_digest, parse_hex_digest},
    net::protocol::PeerId,
};

/// Legal physical document row envelope for `/3` runs (ADR 012 §11.3):
/// `3*2*8192 + 2*8192 + 8192 + 2 = 73,730`.
pub(crate) const LEGAL_ROW_ENVELOPE: usize =
    crate::net::protocol::doc_projection::LEGAL_ROW_ENVELOPE;
/// Maximum document rows (including deletion markers) permitted; reaching this count stops
/// admission, sync, and GC (ADR 010 / ADR 012 §11.3).
pub(crate) const MAX_DOC_ROWS: usize = 262_144;
/// Maximum serialized byte length of `DIR/manifest.json`.
pub(crate) const MAX_MANIFEST_BYTES: usize = 4 * 1024;
/// Maximum serialized byte length of `DIR/authority.state` (latest 2 signed heads & manifests).
pub(crate) const MAX_AUTHORITY_STATE_BYTES: usize = 16 * 1024;
/// Maximum byte length of `docs/default-author`.
const MAX_DEFAULT_AUTHOR_BYTES: usize = 256;
/// Minimum free filesystem headroom required on a real volume before triggering 90% stop.
const MIN_FREE_HEADROOM_BYTES: u64 = 1024 * 1024;
const MANIFEST_VERSION: u8 = 1;
const LOCK_NAME: &str = "LOCK";
const MANIFEST_NAME: &str = "manifest.json";
const AUTHORITY_STATE_NAME: &str = "authority.state";
const AUTHORITY_STATE_TMP_PREFIX: &str = ".tmp.authority.state.";
const ENDPOINT_KEY_NAME: &str = "endpoint.key";
const SEED_KEY_NAME: &str = "seed.key";
const DOCS_SUBDIR: &str = "docs";
const BLOBS_SUBDIR: &str = "blobs";

/// Origin mode bound into `DIR/manifest.json`.
///
/// Strictly serialized and deserialized as lowercase JSON strings `"create"` or `"join"` —
/// externally tagged object forms such as `{"create": null}` are rejected.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum StateOrigin {
    /// Observer created a new seed group (`Create(1)`) and persists `seed.key`.
    Create,
    /// Observer joined an operator-supplied invite (`Join(invite)`), never storing `seed.key`.
    Join,
}

impl<'de> Deserialize<'de> for StateOrigin {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct OriginVisitor;
        impl de::Visitor<'_> for OriginVisitor {
            type Value = StateOrigin;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(r#"string "create" or "join""#)
            }

            fn visit_str<E>(self, value: &str) -> std::result::Result<Self::Value, E>
            where
                E: de::Error,
            {
                match value {
                    "create" => Ok(StateOrigin::Create),
                    "join" => Ok(StateOrigin::Join),
                    other => Err(E::invalid_value(de::Unexpected::Str(other), &self)),
                }
            }
        }
        deserializer.deserialize_str(OriginVisitor)
    }
}

/// Strict version-1 persistent state manifest stored at `DIR/manifest.json`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StateManifestV1 {
    pub(crate) version: u8,
    pub(crate) origin: StateOrigin,
    pub(crate) namespace_id: String,
    pub(crate) peer_id: String,
}

impl StateManifestV1 {
    fn build(origin: StateOrigin, namespace_id: NamespaceId, peer_id: PeerId) -> Self {
        Self {
            version: MANIFEST_VERSION,
            origin,
            namespace_id: format_hex_digest(namespace_id.as_bytes()),
            peer_id: format_hex_digest(&peer_id),
        }
    }
}

/// Measured disk usage for a persistent state directory relative to its quota/volume budget.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct DiskUsage {
    /// Total allocated/logical bytes across `DIR` (both databases, data, temp, keys, manifest, lock).
    pub(crate) used_bytes: u64,
    /// Enforced quota or effective volume budget in bytes.
    pub(crate) budget_bytes: u64,
    /// True at or above 80% of `budget_bytes`.
    pub(crate) warn_80: bool,
    /// True at or above 90% of `budget_bytes` (or when remaining free volume headroom is exhausted).
    pub(crate) stop_90: bool,
}

/// One streamed verified row yielded from offline `docs/docs.redb` verification.
pub(crate) enum OfflineDocRow {
    /// Verified non-empty entry belonging to the expected namespace.
    Entry(Entry),
    /// Verified deletion marker (`is_empty() && validate_empty().is_ok()`).
    DeletionMarker,
}

/// Shared OS lock handle ensuring `DIR/LOCK` stays held across any blocking hydration task
/// or shutdown teardown until every holder drops it (or leaks it until exit on unconfirmed close).
#[derive(Debug)]
pub(crate) struct StateLockHandle {
    file: Mutex<Option<File>>,
}

impl StateLockHandle {
    fn new(file: File) -> Self {
        Self {
            file: Mutex::new(Some(file)),
        }
    }

    /// Leaks the underlying OS lock descriptor for the remainder of process lifetime so
    /// no second process can open `DIR` after unconfirmed store closure.
    pub(crate) fn leak_until_exit(&self) {
        if let Some(f) = self.file.lock().unwrap().take() {
            std::mem::forget(f);
        }
    }
}

/// Streaming handle for offline `docs/docs.redb` verification that owns a cancellation flag
/// and joins its blocking producer cleanly on normal completion OR early error/drop.
pub(crate) struct OfflineDocStream {
    rx: Option<mpsc::Receiver<Result<OfflineDocRow>>>,
    cancel: Arc<AtomicBool>,
    producer: Option<tokio::task::JoinHandle<Result<()>>>,
}

impl OfflineDocStream {
    /// Receives the next verified row from the bounded offline channel.
    pub(crate) async fn next_row(&mut self) -> Option<Result<OfflineDocRow>> {
        self.rx.as_mut()?.recv().await
    }

    /// Cancels if not yet finished, drops the receiver so any blocked send unblocks immediately,
    /// and awaits the blocking producer to guarantee `DocsStore` has been dropped cleanly.
    pub(crate) async fn finish(mut self, abort: bool) -> Result<()> {
        if abort {
            self.cancel.store(true, Ordering::Release);
        }
        drop(self.rx.take());
        if let Some(h) = self.producer.take() {
            h.await.context("offline docs hydration task panicked")??;
        }
        Ok(())
    }
}

impl Drop for OfflineDocStream {
    fn drop(&mut self) {
        // Ensure a cancelled/dropped async caller signals the blocking task to exit immediately;
        // the blocking task still holds its clone of `Arc<StateLockHandle>` until `DocsStore` drops!
        self.cancel.store(true, Ordering::Release);
        drop(self.rx.take());
    }
}

/// Validates `--state-dir` / `org_state_dir` path syntax and disjointness against
/// `forbidden` paths (`model_dir`, `weights`, `out`) BEFORE opening files or allocating tensors.
pub(crate) fn validate_state_dir_path(dir: &Path, forbidden: &[&Path]) -> Result<()> {
    ensure!(
        !dir.as_os_str().is_empty(),
        "org_state_dir must not be empty"
    );
    ensure!(
        dir.is_absolute(),
        "org_state_dir '{}' must be an absolute path",
        dir.display()
    );
    for comp in dir.components() {
        ensure!(
            !matches!(comp, Component::ParentDir),
            "org_state_dir '{}' must not contain '..'",
            dir.display()
        );
    }
    let dir_norm = resolve_alias_path(dir, 0)
        .with_context(|| format!("resolving org_state_dir '{}'", dir.display()))?;
    for &other in forbidden {
        if other.as_os_str().is_empty() {
            continue;
        }
        let other_abs = if other.is_absolute() {
            other.to_path_buf()
        } else {
            std::env::current_dir()
                .context("resolving current working directory")?
                .join(other)
        };
        let other_lex = lexical_normalize(&other_abs)?;
        let other_norm = resolve_alias_path(&other_abs, 0)
            .with_context(|| format!("resolving sibling path '{}'", other.display()))?;
        ensure!(
            !paths_overlap(dir, &other_lex)
                && !paths_overlap(&dir_norm, &other_lex)
                && !paths_overlap(&dir_norm, &other_norm),
            "org_state_dir '{}' must be disjoint from '{}'",
            dir.display(),
            other.display()
        );
    }
    Ok(())
}

fn lexical_normalize(path: &Path) -> Result<PathBuf> {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::Normal(seg) => out.push(seg),
            Component::ParentDir => {
                if !out.pop() {
                    bail!("path '{}' traverses above root", path.display());
                }
            }
        }
    }
    Ok(out)
}

fn paths_overlap(a: &Path, b: &Path) -> bool {
    if a == b || a.starts_with(b) || b.starts_with(a) {
        return true;
    }
    // On macOS default APFS/HFS+ volumes are case-insensitive; reject ASCII case-folded overlaps.
    #[cfg(target_os = "macos")]
    {
        let a_low = PathBuf::from(a.to_string_lossy().to_ascii_lowercase());
        let b_low = PathBuf::from(b.to_string_lossy().to_ascii_lowercase());
        if a_low == b_low || a_low.starts_with(&b_low) || b_low.starts_with(&a_low) {
            return true;
        }
    }
    false
}

/// Resolves symlinks (including dangling symlinks!) and existing prefixes so an alias
/// pointing to a not-yet-created `state_dir` cannot bypass disjointness validation.
fn resolve_alias_path(path: &Path, depth: u8) -> Result<PathBuf> {
    ensure!(
        depth < 40,
        "symlink loop detected while normalizing '{}'",
        path.display()
    );
    let mut resolved = PathBuf::new();
    let comps: Vec<Component<'_>> = path.components().collect();
    for (idx, comp) in comps.iter().enumerate() {
        match comp {
            Component::Prefix(p) => resolved.push(p.as_os_str()),
            Component::RootDir => resolved.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if !resolved.pop() {
                    bail!("path '{}' traverses above root", path.display());
                }
            }
            Component::Normal(seg) => {
                resolved.push(seg);
                match fs::symlink_metadata(&resolved) {
                    Ok(meta) if meta.file_type().is_symlink() => {
                        let target = fs::read_link(&resolved)
                            .with_context(|| format!("reading symlink '{}'", resolved.display()))?;
                        let mut combined = if target.is_absolute() {
                            target
                        } else {
                            resolved.parent().unwrap_or(Path::new("/")).join(target)
                        };
                        for rem in &comps[idx + 1..] {
                            combined.push(rem.as_os_str());
                        }
                        return resolve_alias_path(&combined, depth + 1);
                    }
                    Ok(_) => {
                        // Canonicalize existing non-symlink prefixes so OS-level aliases
                        // (e.g. macOS APFS case-insensitivity and Unicode NFC/NFD normalization)
                        // collapse to one canonical path before disjointness comparison.
                        if let Ok(canon) = fs::canonicalize(&resolved) {
                            resolved = canon;
                        }
                    }
                    Err(e) if e.kind() == ErrorKind::NotFound => {
                        // Append remaining normalized suffix lexically without swallowing `..`.
                        for rem in &comps[idx + 1..] {
                            match rem {
                                Component::CurDir => {}
                                Component::Normal(s) => resolved.push(s),
                                Component::ParentDir => {
                                    if !resolved.pop() {
                                        bail!("path '{}' traverses above root", path.display());
                                    }
                                }
                                Component::RootDir | Component::Prefix(_) => {
                                    resolved.push(rem.as_os_str());
                                }
                            }
                        }
                        return Ok(resolved);
                    }
                    Err(e) => {
                        return Err(anyhow::Error::from(e).context(format!(
                            "inspecting path component '{}'",
                            resolved.display()
                        )));
                    }
                }
            }
        }
    }
    Ok(resolved)
}

/// Derives the deterministic `iroh-docs` namespace secret and ID from an Agora `invite.key`.
pub(crate) fn derive_namespace_secret(invite_key: &[u8; 32]) -> NamespaceSecret {
    let ns_bytes = blake3::derive_key("agora-v4 org-doc-namespace", invite_key);
    NamespaceSecret::from_bytes(&ns_bytes)
}

/// Holds the exclusive `DIR/LOCK` file descriptor and verified metadata for a persistent
/// Observer state directory until after the last store closes.
pub(crate) struct OrgStateGuard {
    root: PathBuf,
    docs_dir: PathBuf,
    blobs_dir: PathBuf,
    lock: Arc<StateLockHandle>,
    root_dev: u64,
    root_ino: u64,
    docs_ino: u64,
    is_new: bool,
    origin: StateOrigin,
    endpoint_secret: [u8; 32],
    invite_key: [u8; 32],
    namespace_id: NamespaceId,
    peer_id: PeerId,
    budget_override: Option<u64>,
    initial_usage: DiskUsage,
}

impl OrgStateGuard {
    /// Opens or initializes a persistent Observer state directory under exclusive OS lock,
    /// enforcing descriptor-relative safety checks, strict modes, and manifest validation.
    pub(crate) fn open(
        dir: &Path,
        forbidden: &[&Path],
        origin: StateOrigin,
        join_invite_key: Option<[u8; 32]>,
        budget_override: Option<u64>,
    ) -> Result<Self> {
        Self::open_with_endpoint_secret(
            dir,
            forbidden,
            origin,
            join_invite_key,
            None,
            budget_override,
        )
    }

    /// Opens or initializes a persistent `/3` state directory bound to an explicit stable
    /// endpoint/author secret key (e.g., from `TrainerCustodyDir` or `OperatorSequenceJournal`).
    ///
    /// On reopen, requires `endpoint.key` to match `explicit_endpoint_secret` byte-for-byte.
    pub(crate) fn open_with_endpoint_secret(
        dir: &Path,
        forbidden: &[&Path],
        origin: StateOrigin,
        join_invite_key: Option<[u8; 32]>,
        explicit_endpoint_secret: Option<[u8; 32]>,
        budget_override: Option<u64>,
    ) -> Result<Self> {
        validate_state_dir_path(dir, forbidden)?;
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            let _ = (
                origin,
                join_invite_key,
                explicit_endpoint_secret,
                budget_override,
            );
            bail!("persistent org_state_dir is only supported on macOS and Linux");
        }
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            unix_impl::open_guarded(
                dir,
                origin,
                join_invite_key,
                explicit_endpoint_secret,
                budget_override,
            )
        }
    }

    pub(crate) fn is_new(&self) -> bool {
        self.is_new
    }

    pub(crate) fn docs_dir(&self) -> &Path {
        &self.docs_dir
    }

    pub(crate) fn blobs_dir(&self) -> &Path {
        &self.blobs_dir
    }

    pub(crate) fn endpoint_secret(&self) -> [u8; 32] {
        self.endpoint_secret
    }

    pub(crate) fn invite_key(&self) -> [u8; 32] {
        self.invite_key
    }

    pub(crate) fn namespace_id(&self) -> NamespaceId {
        self.namespace_id
    }

    pub(crate) fn peer_id(&self) -> PeerId {
        self.peer_id
    }

    pub(crate) fn initial_usage(&self) -> DiskUsage {
        self.initial_usage
    }

    /// Atomically writes `docs/default-author` with mode `0600` and imports the local
    /// endpoint author into `docs/docs.redb` before spawning `Docs::persistent` on a fresh root.
    pub(crate) fn init_fresh_docs_author(&self) -> Result<()> {
        ensure!(self.is_new, "init_fresh_docs_author called on reopened dir");
        let author = Author::from_bytes(&self.endpoint_secret);
        let author_str = author.id().to_string();
        let docs_db = self.docs_dir.join("docs.redb");
        {
            let mut store = DocsStore::persistent(&docs_db)
                .with_context(|| format!("initializing fresh docs store {}", docs_db.display()))?;
            store.import_author(author)?;
        }
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            let docs_fd = unix_impl::open_existing_verified_dir_path(
                &self.docs_dir,
                self.root_dev,
                self.docs_ino,
            )?;
            unix_impl::write_file_atomic_noclobber(
                &docs_fd,
                &self.docs_dir,
                "default-author",
                author_str.as_bytes(),
            )?;
            unix_impl::sync_fd(&docs_fd, &self.docs_dir)?;
            Ok(())
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            bail!("persistent org_state_dir is only supported on macOS and Linux");
        }
    }

    /// Atomically writes, syncs, self-verifies, and installs `DIR/manifest.json` after both
    /// stores have been initialized and flushed, then syncs `DIR`.
    pub(crate) fn commit_manifest(&self) -> Result<()> {
        let manifest = StateManifestV1::build(self.origin, self.namespace_id, self.peer_id);
        let bytes = serde_json::to_vec_pretty(&manifest)?;
        let mut with_nl = bytes;
        with_nl.push(b'\n');
        ensure!(
            with_nl.len() <= MAX_MANIFEST_BYTES,
            "serialized state manifest exceeds {MAX_MANIFEST_BYTES} bytes"
        );
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            let dir_fd = unix_impl::open_existing_verified_dir_path(
                &self.root,
                self.root_dev,
                self.root_ino,
            )?;
            unix_impl::write_file_atomic_noclobber(&dir_fd, &self.root, MANIFEST_NAME, &with_nl)?;
            let reparsed = parse_manifest_object(
                &unix_impl::read_regular_file_at(
                    &dir_fd,
                    MANIFEST_NAME,
                    MAX_MANIFEST_BYTES + 1,
                    self.root_dev,
                )?,
                "committed manifest.json",
            )?;
            ensure!(
                reparsed == manifest,
                "reopened manifest.json failed self-verification"
            );
            unix_impl::sync_fd(&dir_fd, &self.root)?;
            Ok(())
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            bail!("persistent org_state_dir is only supported on macOS and Linux");
        }
    }

    /// Validates all existing files/dirs in `DIR` strictly (consistent `0700`/`0600` modes,
    /// owner, nlink, root inode, same device, no symlinks/special files) and computes current
    /// allocated/logical disk usage against the configured quota or live available volume budget.
    pub(crate) fn check_disk_usage(&self) -> Result<DiskUsage> {
        Ok(self.check_disk_usage_with_free()?.0)
    }

    /// Validates the directory tree and returns `(DiskUsage, free_headroom_bytes)` for
    /// preflight indirect-fetch reservations (ADR 012 §11.3).
    pub(crate) fn check_disk_usage_with_free(&self) -> Result<(DiskUsage, u64)> {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            let dir_fd = unix_impl::open_existing_verified_dir_path(
                &self.root,
                self.root_dev,
                self.root_ino,
            )?;
            let used_bytes = unix_impl::measure_and_verify_tree(
                &dir_fd,
                &self.root,
                self.root_dev,
                self.root_ino,
            )?;
            unix_impl::compute_live_disk_usage_with_free(
                &dir_fd,
                &self.root,
                used_bytes,
                self.budget_override,
            )
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            bail!("persistent org_state_dir is only supported on macOS and Linux");
        }
    }

    /// Atomically installs the signed checkpoint snapshot state file (`DIR/authority.state`):
    /// writes a private `0600` temporary file, calls `flush` + `sync_all`, performs atomic
    /// `renameat`, calls parent directory `fsync`, and rereads to verify exact byte equality
    /// before returning (ADR 012 §11.3).
    pub(crate) fn install_authority_state(&self, data: &[u8]) -> Result<()> {
        ensure!(
            !data.is_empty() && data.len() <= MAX_AUTHORITY_STATE_BYTES,
            "authority.state length {} out of bounds 1..={MAX_AUTHORITY_STATE_BYTES}",
            data.len()
        );
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            let dir_fd = unix_impl::open_existing_verified_dir_path(
                &self.root,
                self.root_dev,
                self.root_ino,
            )?;
            unix_impl::write_file_atomic_replace(&dir_fd, &self.root, AUTHORITY_STATE_NAME, data)?;
            let readback = unix_impl::read_regular_file_at(
                &dir_fd,
                AUTHORITY_STATE_NAME,
                MAX_AUTHORITY_STATE_BYTES + 1,
                self.root_dev,
            )?;
            ensure!(
                readback.as_slice() == data,
                "reopened authority.state failed readback self-verification"
            );
            Ok(())
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            bail!("persistent org_state_dir is only supported on macOS and Linux");
        }
    }

    /// Loads `DIR/authority.state` if present (strictly verifying `0600` mode, owner, `nlink==1`,
    /// same device, no symlinks) and removes any stale `.tmp.authority.state.*` staging files
    /// left behind by a prior crash before `renameat`, without touching any store or veto files.
    pub(crate) fn load_authority_state(&self) -> Result<Option<Vec<u8>>> {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            let dir_fd = unix_impl::open_existing_verified_dir_path(
                &self.root,
                self.root_dev,
                self.root_ino,
            )?;
            let data = unix_impl::read_optional_regular_file_at(
                &dir_fd,
                AUTHORITY_STATE_NAME,
                MAX_AUTHORITY_STATE_BYTES + 1,
                self.root_dev,
            )?;
            if let Some(ref b) = data {
                ensure!(
                    !b.is_empty() && b.len() <= MAX_AUTHORITY_STATE_BYTES,
                    "persisted authority.state length {} out of bounds",
                    b.len()
                );
            }
            unix_impl::cleanup_stale_authority_temps(&dir_fd, &self.root)?;
            Ok(data)
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            bail!("persistent org_state_dir is only supported on macOS and Linux");
        }
    }

    /// Retains the exclusive `LOCK` descriptor until process exit when store closure cannot
    /// be confirmed during shutdown (ADR 010 §Shutdown step 5).
    pub(crate) fn leak_lock_until_exit(self) {
        self.lock.leak_until_exit();
    }

    /// Streams verified rows from `docs/docs.redb` on reopen before opening `Docs::persistent`
    /// or binding any network socket (ADR 010 §Startup barrier step 1).
    ///
    /// The blocking producer holds a clone of `self.lock` (`Arc<StateLockHandle>`) until
    /// `DocsStore` is dropped, preventing `DIR/LOCK` from being released while `docs.redb` is
    /// still open even if the async caller is cancelled or times out.
    pub(crate) fn stream_docs_offline(&self) -> Result<OfflineDocStream> {
        let cancel = Arc::new(AtomicBool::new(false));
        if self.is_new {
            return Ok(OfflineDocStream {
                rx: None,
                cancel,
                producer: None,
            });
        }

        // Read `docs/default-author` boundedly via descriptor-relative open BEFORE spawning blocking task.
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        let default_author_id = {
            let docs_fd = unix_impl::open_existing_verified_dir_path(
                &self.docs_dir,
                self.root_dev,
                self.docs_ino,
            )?;
            let raw = unix_impl::read_regular_file_at(
                &docs_fd,
                "default-author",
                MAX_DEFAULT_AUTHOR_BYTES + 1,
                self.root_dev,
            )
            .context("reading docs/default-author")?;
            ensure!(
                !raw.is_empty() && raw.len() <= MAX_DEFAULT_AUTHOR_BYTES,
                "docs/default-author has invalid length {}",
                raw.len()
            );
            let s = std::str::from_utf8(&raw).context("docs/default-author is not valid UTF-8")?;
            // Match iroh-docs 0.101.0 directly without trimming whitespace!
            AuthorId::from_str(s).context("parsing docs/default-author ID")?
        };
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        let default_author_id: AuthorId =
            bail!("persistent org_state_dir is only supported on macOS and Linux");

        let docs_db = self.docs_dir.join("docs.redb");
        let expected_ns = self.namespace_id;
        let expected_secret = self.endpoint_secret;
        let expected_author = Author::from_bytes(&expected_secret);
        let expected_author_id = expected_author.id();
        let lock_hold = self.lock.clone();
        let cancel_prod = cancel.clone();

        let (tx, rx) = mpsc::channel::<Result<OfflineDocRow>>(128);
        let producer = tokio::task::spawn_blocking(move || -> Result<()> {
            // Retain OS lock for the entire lifetime of `store`, even on async cancellation!
            let _lock_guard = lock_hold;
            let mut store = DocsStore::persistent(&docs_db)
                .with_context(|| format!("opening persisted docs store {}", docs_db.display()))?;

            // 1. Check list_namespaces for EXACTLY ONE write capability matching expected_ns.
            let mut found_ns = false;
            for item in store.list_namespaces()? {
                let (ns_id, kind) = item?;
                ensure!(
                    ns_id == expected_ns,
                    "persisted docs store contains unexpected replica namespace {}",
                    format_hex_digest(ns_id.as_bytes())
                );
                ensure!(
                    matches!(kind, CapabilityKind::Write),
                    "persisted docs replica namespace lacks write capability"
                );
                ensure!(!found_ns, "duplicate replica namespace in docs store");
                found_ns = true;
            }
            ensure!(
                found_ns,
                "persisted docs store missing expected namespace {}",
                format_hex_digest(expected_ns.as_bytes())
            );

            // 2. Confirm get_author reconstructs the exact endpoint secret key.
            let stored_author = store
                .get_author(&expected_author_id)?
                .context("persisted docs store missing local endpoint author")?;
            ensure!(
                stored_author.to_bytes() == expected_secret,
                "persisted docs author secret disagrees with endpoint.key"
            );

            // 3. Confirm recorded default-author exists in the docs store.
            ensure!(
                store.get_author(&default_author_id)?.is_some(),
                "docs/default-author ID not found in persisted docs store"
            );

            // 4. Stream Query::all().include_empty() verifying SignedEntry::verify(&()) and
            //    empty-record consistency on every row before yielding it.
            let mut total_rows = 0usize;
            for item in store.get_many(expected_ns, Query::all().include_empty())? {
                if cancel_prod.load(Ordering::Acquire) {
                    drop(store);
                    return Ok(());
                }
                let signed = match item {
                    Ok(s) => s,
                    Err(e) => {
                        let err = anyhow::anyhow!("reading persisted docs entry failed: {e}");
                        let _ = tx.blocking_send(Err(anyhow::anyhow!("{err}")));
                        drop(store);
                        return Err(err);
                    }
                };
                total_rows += 1;
                if total_rows >= MAX_DOC_ROWS {
                    let err = anyhow::anyhow!(
                        "persisted docs store reached row limit ({MAX_DOC_ROWS} rows)"
                    );
                    let _ = tx.blocking_send(Err(anyhow::anyhow!("{err}")));
                    drop(store);
                    return Err(err);
                }
                if signed.namespace() != expected_ns {
                    let err = anyhow::anyhow!("persisted entry belongs to unexpected namespace");
                    let _ = tx.blocking_send(Err(anyhow::anyhow!("{err}")));
                    drop(store);
                    return Err(err);
                }
                if let Err(e) = signed.verify(&()) {
                    let err = anyhow::anyhow!(
                        "persisted entry failed signature verification (author={}, key={}): {e}",
                        format_hex_digest(signed.author().as_bytes()),
                        String::from_utf8_lossy(signed.key())
                    );
                    let _ = tx.blocking_send(Err(anyhow::anyhow!("{err}")));
                    drop(store);
                    return Err(err);
                }
                if signed.is_empty() || signed.entry().content_len() == 0 {
                    if let Err(e) = signed.validate_empty() {
                        let err = anyhow::anyhow!(
                            "persisted empty/zero-length entry failed validation (author={}, key={}): {e}",
                            format_hex_digest(signed.author().as_bytes()),
                            String::from_utf8_lossy(signed.key())
                        );
                        let _ = tx.blocking_send(Err(anyhow::anyhow!("{err}")));
                        drop(store);
                        return Err(err);
                    }
                    if tx.blocking_send(Ok(OfflineDocRow::DeletionMarker)).is_err() {
                        drop(store);
                        return Ok(());
                    }
                } else {
                    let entry = signed.entry().clone();
                    if tx.blocking_send(Ok(OfflineDocRow::Entry(entry))).is_err() {
                        drop(store);
                        return Ok(());
                    }
                }
            }
            // Drop low-level Store BEFORE returning so redb lock is released cleanly!
            drop(store);
            Ok(())
        });

        Ok(OfflineDocStream {
            rx: Some(rx),
            cancel,
            producer: Some(producer),
        })
    }
}

fn compute_disk_usage(used_bytes: u64, budget_bytes: u64, force_stop: bool) -> DiskUsage {
    let used128 = u128::from(used_bytes);
    let budget128 = u128::from(budget_bytes.max(1));
    let warn_80 = force_stop || used128.saturating_mul(100) >= budget128.saturating_mul(80);
    let stop_90 = force_stop || used128.saturating_mul(100) >= budget128.saturating_mul(90);
    DiskUsage {
        used_bytes,
        budget_bytes,
        warn_80,
        stop_90,
    }
}

fn parse_manifest_object(raw: &[u8], label: &str) -> Result<StateManifestV1> {
    ensure!(
        raw.len() <= MAX_MANIFEST_BYTES,
        "{label} exceeds {MAX_MANIFEST_BYTES} bytes"
    );
    ensure!(
        raw.iter().copied().find(|b| !b.is_ascii_whitespace()) == Some(b'{'),
        "{label} must be a JSON object"
    );
    let parsed: StateManifestV1 =
        serde_json::from_slice(raw).with_context(|| format!("parsing {label}"))?;
    ensure!(
        parsed.version == MANIFEST_VERSION,
        "{label} unsupported version {}",
        parsed.version
    );
    let _ = parse_hex_digest(&parsed.namespace_id)
        .with_context(|| format!("{label} has invalid namespace_id"))?;
    let _ = parse_hex_digest(&parsed.peer_id)
        .with_context(|| format!("{label} has invalid peer_id"))?;
    Ok(parsed)
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(crate) mod unix_impl {
    use super::*;
    use std::{
        ffi::{CString, OsStr},
        os::unix::{
            ffi::OsStrExt,
            io::{AsRawFd, FromRawFd, OwnedFd, RawFd},
        },
    };

    use crate::net::Invite;

    fn cstring_from_os(s: &OsStr) -> Result<CString> {
        CString::new(s.as_bytes()).context("path component contains NUL byte")
    }

    fn fstat_fd(fd: RawFd) -> Result<libc::stat> {
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::fstat(fd, &mut st) };
        if rc != 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(st)
    }

    fn fstatat_nofollow(dir_fd: RawFd, name: &CString) -> std::io::Result<libc::stat> {
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        let rc =
            unsafe { libc::fstatat(dir_fd, name.as_ptr(), &mut st, libc::AT_SYMLINK_NOFOLLOW) };
        if rc != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(st)
    }

    pub(super) fn sync_fd(fd: &OwnedFd, path: &Path) -> Result<()> {
        let rc = unsafe { libc::fsync(fd.as_raw_fd()) };
        if rc != 0 {
            return Err(
                anyhow::Error::from(std::io::Error::last_os_error()).context(format!(
                    "directory sync failed for {} (durability uncertain)",
                    path.display()
                )),
            );
        }
        Ok(())
    }

    fn current_euid() -> u32 {
        unsafe { libc::geteuid() }
    }

    fn is_dir_mode(mode: libc::mode_t) -> bool {
        (mode & libc::S_IFMT) == libc::S_IFDIR
    }

    fn is_reg_mode(mode: libc::mode_t) -> bool {
        (mode & libc::S_IFMT) == libc::S_IFREG
    }

    fn open_root_fd() -> Result<OwnedFd> {
        let root = CString::new("/").unwrap();
        let fd = unsafe {
            libc::open(
                root.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(anyhow::Error::from(std::io::Error::last_os_error())
                .context("opening root directory '/'"));
        }
        Ok(unsafe { OwnedFd::from_raw_fd(fd) })
    }

    fn openat_dir_nofollow(parent_fd: RawFd, name: &CString) -> std::io::Result<OwnedFd> {
        let fd = unsafe {
            libc::openat(
                parent_fd,
                name.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(unsafe { OwnedFd::from_raw_fd(fd) })
    }

    fn openat_ancestor_nofollow(parent_fd: RawFd, name: &CString) -> std::io::Result<OwnedFd> {
        #[cfg(target_os = "macos")]
        let flags = libc::O_SEARCH | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
        #[cfg(target_os = "linux")]
        let flags = libc::O_PATH | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
        let fd = unsafe { libc::openat(parent_fd, name.as_ptr(), flags) };
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(unsafe { OwnedFd::from_raw_fd(fd) })
    }

    fn check_ancestor_safe(st: &libc::stat, path: &Path) -> Result<()> {
        ensure!(
            is_dir_mode(st.st_mode),
            "ancestor '{}' is not a directory",
            path.display()
        );
        let euid = current_euid();
        ensure!(
            st.st_uid == 0 || st.st_uid == euid,
            "ancestor directory '{}' is owned by untrusted uid {} (expected 0 or {})",
            path.display(),
            st.st_uid,
            euid
        );
        let perm = st.st_mode & 0o7777;
        // Reject world- or group-writable ancestor directories without the sticky bit (0o1000).
        ensure!(
            (perm & 0o002) == 0 || (perm & 0o1000) != 0,
            "ancestor directory '{}' is world-writable without sticky bit (mode {:o})",
            path.display(),
            perm
        );
        ensure!(
            (perm & 0o020) == 0 || (perm & 0o1000) != 0,
            "ancestor directory '{}' is group-writable without sticky bit (mode {:o})",
            path.display(),
            perm
        );
        Ok(())
    }

    fn check_private_dir_stat(
        st: &libc::stat,
        path: &Path,
        expected_dev: Option<u64>,
    ) -> Result<()> {
        let euid = current_euid();
        ensure!(
            is_dir_mode(st.st_mode),
            "state directory '{}' is not a directory",
            path.display()
        );
        ensure!(
            st.st_uid == euid,
            "state directory '{}' is owned by uid {}, expected {}",
            path.display(),
            st.st_uid,
            euid
        );
        let perm = st.st_mode & 0o7777;
        ensure!(
            (perm & 0o7077) == 0,
            "state directory '{}' has unsafe mode {:o} (require 0700 without special bits)",
            path.display(),
            perm
        );
        if let Some(dev) = expected_dev {
            ensure!(
                st.st_dev as u64 == dev,
                "nested mount detected at '{}' (device {} != {})",
                path.display(),
                st.st_dev,
                dev
            );
        }
        Ok(())
    }

    fn check_private_file_stat(st: &libc::stat, path: &Path, expected_dev: u64) -> Result<()> {
        let euid = current_euid();
        ensure!(
            is_reg_mode(st.st_mode),
            "state entry '{}' is not a regular file",
            path.display()
        );
        ensure!(
            st.st_uid == euid,
            "state file '{}' is owned by uid {}, expected {}",
            path.display(),
            st.st_uid,
            euid
        );
        ensure!(
            st.st_nlink == 1,
            "state file '{}' has {} hard links (expected 1)",
            path.display(),
            st.st_nlink
        );
        ensure!(
            st.st_dev as u64 == expected_dev,
            "nested mount detected at '{}' (device {} != {})",
            path.display(),
            st.st_dev,
            expected_dev
        );
        let perm = st.st_mode & 0o7777;
        ensure!(
            (perm & 0o7177) == 0,
            "state file '{}' has unsafe mode {:o} (require 0600 without execute/special bits)",
            path.display(),
            perm
        );
        Ok(())
    }

    /// Rejects known network filesystems where `flock`/atomic durability semantics are unsafe.
    fn check_local_filesystem(dir_fd: &OwnedFd, dir_path: &Path) -> Result<()> {
        let mut sfs: libc::statfs = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::fstatfs(dir_fd.as_raw_fd(), &mut sfs) };
        if rc != 0 {
            return Err(
                anyhow::Error::from(std::io::Error::last_os_error()).context(format!(
                    "querying filesystem type for '{}'",
                    dir_path.display()
                )),
            );
        }
        #[cfg(target_os = "macos")]
        {
            let fs_name = unsafe { std::ffi::CStr::from_ptr(sfs.f_fstypename.as_ptr()) }
                .to_string_lossy()
                .to_ascii_lowercase();
            let unsupported = matches!(
                fs_name.as_str(),
                "nfs" | "smbfs" | "afpfs" | "webdav" | "cifs" | "ftp"
            );
            ensure!(
                !unsupported,
                "unsupported network filesystem '{fs_name}' for state directory '{}'",
                dir_path.display()
            );
        }
        #[cfg(target_os = "linux")]
        {
            const NFS_SUPER_MAGIC: i64 = 0x6969;
            const SMB_SUPER_MAGIC: i64 = 0x517B;
            const CIFS_MAGIC_NUMBER: i64 = 0xFF53_4D42u32 as i64;
            const SMB2_MAGIC_NUMBER: i64 = 0xFE53_4D42u32 as i64;
            let ty = sfs.f_type as i64;
            ensure!(
                !matches!(
                    ty,
                    NFS_SUPER_MAGIC | SMB_SUPER_MAGIC | CIFS_MAGIC_NUMBER | SMB2_MAGIC_NUMBER
                ),
                "unsupported network filesystem (magic 0x{ty:x}) for state directory '{}'",
                dir_path.display()
            );
        }
        Ok(())
    }

    /// Walks `dir` from `/` using descriptor-relative `openat(..., O_NOFOLLOW | O_DIRECTORY)`.
    /// When `allow_create_leaf` is true, creates only the final component (`0700`) if absent;
    /// when false, strictly opens an existing directory and verifies `(dev, ino)` match.
    fn walk_verified_dir(dir: &Path, allow_create_leaf: bool) -> Result<(OwnedFd, u64, u64)> {
        let comps: Vec<&OsStr> = dir
            .components()
            .filter_map(|c| match c {
                Component::Normal(s) => Some(s),
                Component::RootDir | Component::CurDir => None,
                Component::ParentDir | Component::Prefix(_) => None,
            })
            .collect();
        ensure!(
            !comps.is_empty(),
            "org_state_dir '{}' cannot be filesystem root",
            dir.display()
        );

        let mut cur_fd = open_root_fd()?;
        let mut cur_path = PathBuf::from("/");

        for (idx, comp) in comps.iter().enumerate() {
            let is_last = idx + 1 == comps.len();
            let is_parent = idx + 2 == comps.len();
            let c_name = cstring_from_os(comp)?;
            cur_path.push(comp);
            let open_res = if is_last || is_parent {
                openat_dir_nofollow(cur_fd.as_raw_fd(), &c_name)
            } else {
                openat_ancestor_nofollow(cur_fd.as_raw_fd(), &c_name)
            };
            match open_res {
                Ok(next_fd) => {
                    let st = fstat_fd(next_fd.as_raw_fd())?;
                    if is_last {
                        check_private_dir_stat(&st, &cur_path, None)?;
                        return Ok((next_fd, st.st_dev as u64, st.st_ino as u64));
                    }
                    check_ancestor_safe(&st, &cur_path)?;
                    cur_fd = next_fd;
                }
                Err(e) if e.kind() == ErrorKind::NotFound && is_last && allow_create_leaf => {
                    let rc = unsafe { libc::mkdirat(cur_fd.as_raw_fd(), c_name.as_ptr(), 0o700) };
                    if rc != 0 {
                        let mk_err = std::io::Error::last_os_error();
                        if mk_err.kind() != ErrorKind::AlreadyExists {
                            return Err(anyhow::Error::from(mk_err).context(format!(
                                "creating state directory '{}'",
                                cur_path.display()
                            )));
                        }
                    }
                    let next_fd =
                        openat_dir_nofollow(cur_fd.as_raw_fd(), &c_name).with_context(|| {
                            format!("opening created state directory '{}'", cur_path.display())
                        })?;
                    let st = fstat_fd(next_fd.as_raw_fd())?;
                    check_private_dir_stat(&st, &cur_path, None)?;
                    sync_fd(&cur_fd, cur_path.parent().unwrap_or(Path::new("/")))?;
                    return Ok((next_fd, st.st_dev as u64, st.st_ino as u64));
                }
                Err(e) => {
                    return Err(anyhow::Error::from(e).context(format!(
                        "refusing unsafe, symlinked, or missing path component '{}'",
                        cur_path.display()
                    )));
                }
            }
        }
        unreachable!("comps is non-empty")
    }

    /// Open-only descriptor-relative walk verifying the directory still has the exact same
    /// `(st_dev, st_ino)` captured when `OrgStateGuard` acquired `DIR/LOCK`.
    pub(super) fn open_existing_verified_dir_path(
        dir: &Path,
        expected_dev: u64,
        expected_ino: u64,
    ) -> Result<OwnedFd> {
        let (fd, dev, ino) = walk_verified_dir(dir, false)?;
        ensure!(
            dev == expected_dev && ino == expected_ino,
            "state directory '{}' was replaced (dev/ino {}:{} != {}:{})",
            dir.display(),
            dev,
            ino,
            expected_dev,
            expected_ino
        );
        Ok(fd)
    }

    fn open_or_create_subdir(
        parent_fd: &OwnedFd,
        parent_path: &Path,
        name: &str,
        expected_dev: u64,
    ) -> Result<(OwnedFd, u64)> {
        let c_name = CString::new(name)?;
        let sub_path = parent_path.join(name);
        match openat_dir_nofollow(parent_fd.as_raw_fd(), &c_name) {
            Ok(fd) => {
                let st = fstat_fd(fd.as_raw_fd())?;
                check_private_dir_stat(&st, &sub_path, Some(expected_dev))?;
                Ok((fd, st.st_ino as u64))
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {
                let rc = unsafe { libc::mkdirat(parent_fd.as_raw_fd(), c_name.as_ptr(), 0o700) };
                if rc != 0 {
                    let mk_err = std::io::Error::last_os_error();
                    if mk_err.kind() != ErrorKind::AlreadyExists {
                        return Err(anyhow::Error::from(mk_err)
                            .context(format!("creating subdirectory '{}'", sub_path.display())));
                    }
                }
                let fd = openat_dir_nofollow(parent_fd.as_raw_fd(), &c_name)?;
                let st = fstat_fd(fd.as_raw_fd())?;
                check_private_dir_stat(&st, &sub_path, Some(expected_dev))?;
                sync_fd(parent_fd, parent_path)?;
                Ok((fd, st.st_ino as u64))
            }
            Err(e) => Err(anyhow::Error::from(e).context(format!(
                "refusing unsafe or symlinked subdirectory '{}'",
                sub_path.display()
            ))),
        }
    }

    fn open_existing_subdir(
        parent_fd: &OwnedFd,
        parent_path: &Path,
        name: &str,
        expected_dev: u64,
    ) -> Result<(OwnedFd, u64)> {
        let c_name = CString::new(name)?;
        let sub_path = parent_path.join(name);
        let fd = openat_dir_nofollow(parent_fd.as_raw_fd(), &c_name).with_context(|| {
            format!(
                "missing or unsafe subdirectory '{}' in reopened state directory",
                sub_path.display()
            )
        })?;
        let st = fstat_fd(fd.as_raw_fd())?;
        check_private_dir_stat(&st, &sub_path, Some(expected_dev))?;
        Ok((fd, st.st_ino as u64))
    }

    /// Probes the process's file-creation mask without mutating global `umask` by creating and
    /// immediately unlinking a 0-byte `0666` probe file inside the private `0700` `DIR`.
    fn warn_if_creation_mask_broad(dir_fd: &OwnedFd, dir_path: &Path) {
        let rand_suffix = format_hex_digest(&SecretKey::generate().to_bytes())[..16].to_string();
        let probe_name = format!(".umask-probe.{rand_suffix}");
        let Ok(c_probe) = CString::new(probe_name.as_str()) else {
            return;
        };
        let fd = unsafe {
            libc::openat(
                dir_fd.as_raw_fd(),
                c_probe.as_ptr(),
                libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o666 as libc::c_uint,
            )
        };
        if fd < 0 {
            return;
        }
        let mode_opt = fstat_fd(fd).ok().map(|st| st.st_mode & 0o777);
        unsafe {
            libc::close(fd);
            libc::unlinkat(dir_fd.as_raw_fd(), c_probe.as_ptr(), 0);
        }
        if let Some(mode) = mode_opt
            && (mode & 0o077) != 0
        {
            eprintln!(
                "warning: persistent state directory '{}' opened with non-private umask \
                 (default new file mode {:04o}); run with `umask 077` so external blob files \
                 remain 0600",
                dir_path.display(),
                mode
            );
        }
    }

    /// Opens or creates `DIR/LOCK` read/write (`0600`, `O_NOFOLLOW`, no truncate), verifies
    /// owner/type/nlink/mode/dev, acquires an exclusive OS lock via `File::try_lock`, and
    /// rechecks that the locked descriptor still matches `DIR/LOCK`'s inode.
    fn acquire_exclusive_lock(
        dir_fd: &OwnedFd,
        dir_path: &Path,
        expected_dev: u64,
    ) -> Result<File> {
        let c_lock = CString::new(LOCK_NAME)?;
        let lock_path = dir_path.join(LOCK_NAME);
        let fd = unsafe {
            libc::openat(
                dir_fd.as_raw_fd(),
                c_lock.as_ptr(),
                libc::O_RDWR | libc::O_CREAT | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o600 as libc::c_uint,
            )
        };
        if fd < 0 {
            return Err(anyhow::Error::from(std::io::Error::last_os_error())
                .context(format!("opening state lock '{}'", lock_path.display())));
        }
        let file = unsafe { File::from_raw_fd(fd) };
        let st_open = fstat_fd(file.as_raw_fd())?;
        check_private_file_stat(&st_open, &lock_path, expected_dev)?;

        // Sync parent directory in case LOCK was freshly created.
        sync_fd(dir_fd, dir_path)?;

        file.try_lock().map_err(|e| match e {
            std::fs::TryLockError::WouldBlock => anyhow::anyhow!(
                "state directory '{}' is already locked by another running process",
                dir_path.display()
            ),
            std::fs::TryLockError::Error(ioe) => anyhow::Error::from(ioe).context(format!(
                "acquiring exclusive OS lock on '{}'",
                lock_path.display()
            )),
        })?;

        // Recheck locked inode against current directory entry to defeat pre-lock replacement.
        let st_dir = fstatat_nofollow(dir_fd.as_raw_fd(), &c_lock)
            .with_context(|| format!("rechecking lock inode '{}'", lock_path.display()))?;
        ensure!(
            st_dir.st_dev == st_open.st_dev && st_dir.st_ino == st_open.st_ino,
            "state lock '{}' was replaced while locking",
            lock_path.display()
        );
        check_private_file_stat(&st_dir, &lock_path, expected_dev)?;
        Ok(file)
    }

    pub(super) fn read_regular_file_at(
        dir_fd: &OwnedFd,
        name: &str,
        max_bytes: usize,
        expected_dev: u64,
    ) -> Result<Vec<u8>> {
        let c_name = CString::new(name)?;
        let fd = unsafe {
            libc::openat(
                dir_fd.as_raw_fd(),
                c_name.as_ptr(),
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(anyhow::Error::from(std::io::Error::last_os_error())
                .context(format!("opening state file '{name}'")));
        }
        let mut file = unsafe { File::from_raw_fd(fd) };
        let st = fstat_fd(file.as_raw_fd())?;
        check_private_file_stat(&st, Path::new(name), expected_dev)?;
        let mut buf = Vec::new();
        std::io::Read::by_ref(&mut file)
            .take(max_bytes as u64)
            .read_to_end(&mut buf)?;
        Ok(buf)
    }

    pub(super) fn read_optional_regular_file_at(
        dir_fd: &OwnedFd,
        name: &str,
        max_bytes: usize,
        expected_dev: u64,
    ) -> Result<Option<Vec<u8>>> {
        let c_name = CString::new(name)?;
        let fd = unsafe {
            libc::openat(
                dir_fd.as_raw_fd(),
                c_name.as_ptr(),
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == ErrorKind::NotFound {
                return Ok(None);
            }
            return Err(anyhow::Error::from(err).context(format!("opening state file '{name}'")));
        }
        let mut file = unsafe { File::from_raw_fd(fd) };
        let st = fstat_fd(file.as_raw_fd())?;
        check_private_file_stat(&st, Path::new(name), expected_dev)?;
        let mut buf = Vec::new();
        std::io::Read::by_ref(&mut file)
            .take(max_bytes as u64)
            .read_to_end(&mut buf)?;
        Ok(Some(buf))
    }

    /// Removes orphaned `.tmp.authority.state.*` staging files left by a crash prior to
    /// `renameat`, syncing the parent directory if any stale staging file was removed.
    pub(super) fn cleanup_stale_authority_temps(dir_fd: &OwnedFd, dir_path: &Path) -> Result<()> {
        let names = list_top_level_names(dir_fd)?;
        let mut cleaned = false;
        for name in names {
            if name.starts_with(AUTHORITY_STATE_TMP_PREFIX) {
                let c_name = CString::new(name.as_str())?;
                let rc = unsafe { libc::unlinkat(dir_fd.as_raw_fd(), c_name.as_ptr(), 0) };
                if rc == 0 {
                    cleaned = true;
                }
            }
        }
        if cleaned {
            sync_fd(dir_fd, dir_path)?;
        }
        Ok(())
    }

    /// Stages a private `0600` temporary file inside `dir_fd`, writes `data`, flushes,
    /// `sync_all`, atomically replaces `target_name` via `renameat`, syncs `dir_fd`, and
    /// verifies final inode, single link count, and private mode (ADR 012 §11.3).
    pub(super) fn write_file_atomic_replace(
        dir_fd: &OwnedFd,
        dir_path: &Path,
        target_name: &str,
        data: &[u8],
    ) -> Result<()> {
        let rand_suffix = format_hex_digest(&SecretKey::generate().to_bytes())[..16].to_string();
        let tmp_name = format!(".tmp.{target_name}.{rand_suffix}");
        let c_tmp = CString::new(tmp_name.as_str())?;
        let c_target = CString::new(target_name)?;

        let fd = unsafe {
            libc::openat(
                dir_fd.as_raw_fd(),
                c_tmp.as_ptr(),
                libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o600 as libc::c_uint,
            )
        };
        if fd < 0 {
            return Err(anyhow::Error::from(std::io::Error::last_os_error())
                .context(format!("creating staging temp for '{target_name}'")));
        }
        let mut file = unsafe { File::from_raw_fd(fd) };
        let staged_ino = match (|| -> Result<u64> {
            let st = fstat_fd(file.as_raw_fd())?;
            ensure!(
                (st.st_mode & 0o077) == 0,
                "staged file '{target_name}' has overly permissive mode {:o}",
                st.st_mode & 0o7777
            );
            file.write_all(data)?;
            file.flush()?;
            file.sync_all()?;
            Ok(st.st_ino as u64)
        })() {
            Ok(ino) => ino,
            Err(e) => {
                drop(file);
                unsafe { libc::unlinkat(dir_fd.as_raw_fd(), c_tmp.as_ptr(), 0) };
                return Err(e);
            }
        };
        drop(file);

        let rename_rc = unsafe {
            libc::renameat(
                dir_fd.as_raw_fd(),
                c_tmp.as_ptr(),
                dir_fd.as_raw_fd(),
                c_target.as_ptr(),
            )
        };
        if rename_rc != 0 {
            let err = std::io::Error::last_os_error();
            unsafe { libc::unlinkat(dir_fd.as_raw_fd(), c_tmp.as_ptr(), 0) };
            return Err(anyhow::Error::from(err).context(format!(
                "atomically replacing '{target_name}' in '{}'",
                dir_path.display()
            )));
        }
        sync_fd(dir_fd, dir_path)?;

        let final_st = fstatat_nofollow(dir_fd.as_raw_fd(), &c_target)
            .with_context(|| format!("verifying atomically installed '{target_name}'"))?;
        ensure!(
            final_st.st_ino as u64 == staged_ino
                && final_st.st_nlink == 1
                && (final_st.st_mode & 0o077) == 0,
            "installed '{target_name}' failed post-install verification (ino={}, nlink={}, mode={:o})",
            final_st.st_ino,
            final_st.st_nlink,
            final_st.st_mode & 0o7777
        );
        Ok(())
    }

    /// Stages a private `0600` temporary file inside `dir_fd`, writes `data`, flushes,
    /// `sync_all`, installs via `linkat` (no-clobber!), checks `unlinkat`, syncs `dir_fd`,
    /// and verifies final inode/link-count/mode.
    pub(super) fn write_file_atomic_noclobber(
        dir_fd: &OwnedFd,
        dir_path: &Path,
        target_name: &str,
        data: &[u8],
    ) -> Result<()> {
        let rand_suffix = format_hex_digest(&SecretKey::generate().to_bytes())[..16].to_string();
        let tmp_name = format!(".tmp.{target_name}.{rand_suffix}");
        let c_tmp = CString::new(tmp_name.as_str())?;
        let c_target = CString::new(target_name)?;

        let fd = unsafe {
            libc::openat(
                dir_fd.as_raw_fd(),
                c_tmp.as_ptr(),
                libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o600 as libc::c_uint,
            )
        };
        if fd < 0 {
            return Err(anyhow::Error::from(std::io::Error::last_os_error())
                .context(format!("creating staging temp for '{target_name}'")));
        }
        let mut file = unsafe { File::from_raw_fd(fd) };
        let staged_ino = match (|| -> Result<u64> {
            let st = fstat_fd(file.as_raw_fd())?;
            ensure!(
                (st.st_mode & 0o077) == 0,
                "staged file '{target_name}' has overly permissive mode {:o}",
                st.st_mode & 0o7777
            );
            file.write_all(data)?;
            file.flush()?;
            file.sync_all()?;
            Ok(st.st_ino as u64)
        })() {
            Ok(ino) => ino,
            Err(e) => {
                drop(file);
                unsafe { libc::unlinkat(dir_fd.as_raw_fd(), c_tmp.as_ptr(), 0) };
                return Err(e);
            }
        };
        drop(file);

        // No-clobber link into final target name, then unlink temp name and check BOTH errors.
        let link_rc = unsafe {
            libc::linkat(
                dir_fd.as_raw_fd(),
                c_tmp.as_ptr(),
                dir_fd.as_raw_fd(),
                c_target.as_ptr(),
                0,
            )
        };
        let link_err = if link_rc != 0 {
            Some(std::io::Error::last_os_error())
        } else {
            None
        };
        let unlink_rc = unsafe { libc::unlinkat(dir_fd.as_raw_fd(), c_tmp.as_ptr(), 0) };
        let unlink_err = if unlink_rc != 0 {
            Some(std::io::Error::last_os_error())
        } else {
            None
        };
        if let Some(e) = link_err {
            return Err(anyhow::Error::from(e).context(format!(
                "installing '{target_name}' in '{}' without replacement",
                dir_path.display()
            )));
        }
        if let Some(e) = unlink_err {
            return Err(anyhow::Error::from(e).context(format!(
                "removing staging temp '{tmp_name}' after installing '{target_name}'"
            )));
        }
        sync_fd(dir_fd, dir_path)?;

        // Verify final installed inode, single link count, and private mode.
        let final_st = fstatat_nofollow(dir_fd.as_raw_fd(), &c_target)
            .with_context(|| format!("verifying installed '{target_name}'"))?;
        ensure!(
            final_st.st_ino as u64 == staged_ino
                && final_st.st_nlink == 1
                && (final_st.st_mode & 0o077) == 0,
            "installed '{target_name}' failed post-install verification (ino={}, nlink={}, mode={:o})",
            final_st.st_ino,
            final_st.st_nlink,
            final_st.st_mode & 0o7777
        );
        Ok(())
    }

    fn open_independent_dir_stream(dir_fd: &OwnedFd) -> Result<*mut libc::DIR> {
        let dot = CString::new(".").unwrap();
        let fresh_fd = unsafe {
            libc::openat(
                dir_fd.as_raw_fd(),
                dot.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
            )
        };
        if fresh_fd < 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        let dir_ptr = unsafe { libc::fdopendir(fresh_fd) };
        if dir_ptr.is_null() {
            let err = std::io::Error::last_os_error();
            unsafe { libc::close(fresh_fd) };
            return Err(err.into());
        }
        Ok(dir_ptr)
    }

    /// Recursively walks `dir_fd` using descriptor-relative `openat(..., O_NOFOLLOW)`,
    /// rejecting symlinks, special files, hard links, foreign owners, nested mounts
    /// (including same-device bind mounts via `..` parent-inode verification), and
    /// permissive modes (`& 0o077 != 0`), returning total allocated/logical bytes across the tree.
    pub(super) fn measure_and_verify_tree(
        dir_fd: &OwnedFd,
        dir_path: &Path,
        expected_dev: u64,
        expected_self_ino: u64,
    ) -> Result<u64> {
        let st_self = fstat_fd(dir_fd.as_raw_fd())?;
        check_private_dir_stat(&st_self, dir_path, Some(expected_dev))?;
        ensure!(
            st_self.st_ino as u64 == expected_self_ino,
            "directory '{}' inode changed ({} != {})",
            dir_path.display(),
            st_self.st_ino,
            expected_self_ino
        );

        let dir_ptr = open_independent_dir_stream(dir_fd)?;
        struct DirDrop(*mut libc::DIR);
        impl Drop for DirDrop {
            fn drop(&mut self) {
                unsafe { libc::closedir(self.0) };
            }
        }
        let _guard = DirDrop(dir_ptr);

        let dotdot = CString::new("..").unwrap();
        let mut total_bytes = 0u64;
        loop {
            let ent = unsafe {
                *errno_ptr() = 0;
                libc::readdir(dir_ptr)
            };
            if ent.is_null() {
                let err = unsafe { *errno_ptr() };
                if err != 0 {
                    return Err(std::io::Error::from_raw_os_error(err).into());
                }
                break;
            }
            let c_name = unsafe { std::ffi::CStr::from_ptr((*ent).d_name.as_ptr()) };
            let name_bytes = c_name.to_bytes();
            if name_bytes == b"." || name_bytes == b".." {
                continue;
            }
            let child_name = OsStr::from_bytes(name_bytes);
            let child_path = dir_path.join(child_name);
            let c_owned = CString::new(name_bytes)?;
            let st = fstatat_nofollow(dir_fd.as_raw_fd(), &c_owned)
                .with_context(|| format!("inspecting '{}'", child_path.display()))?;
            if is_dir_mode(st.st_mode) {
                let child_fd = openat_dir_nofollow(dir_fd.as_raw_fd(), &c_owned)
                    .with_context(|| format!("opening '{}'", child_path.display()))?;
                // Verify child's `..` points back to `(expected_dev, expected_self_ino)`.
                let dd_st = fstatat_nofollow(child_fd.as_raw_fd(), &dotdot).with_context(|| {
                    format!("checking parent link of '{}'", child_path.display())
                })?;
                ensure!(
                    dd_st.st_dev as u64 == expected_dev && dd_st.st_ino as u64 == expected_self_ino,
                    "nested or bind mount detected at '{}'",
                    child_path.display()
                );
                total_bytes = total_bytes.saturating_add(measure_and_verify_tree(
                    &child_fd,
                    &child_path,
                    expected_dev,
                    st.st_ino as u64,
                )?);
            } else if is_reg_mode(st.st_mode) {
                check_private_file_stat(&st, &child_path, expected_dev)?;
                let logical = st.st_size.max(0) as u64;
                let allocated = (st.st_blocks.max(0) as u64).saturating_mul(512);
                total_bytes = total_bytes.saturating_add(logical.max(allocated));
            } else {
                bail!(
                    "refusing symlink or special file '{}' inside persistent state directory",
                    child_path.display()
                );
            }
        }
        Ok(total_bytes)
    }

    #[cfg(target_os = "macos")]
    unsafe fn errno_ptr() -> *mut libc::c_int {
        unsafe { libc::__error() }
    }

    #[cfg(target_os = "linux")]
    unsafe fn errno_ptr() -> *mut libc::c_int {
        unsafe { libc::__errno_location() }
    }

    /// Computes live disk usage against either an explicit test budget override or the live
    /// filesystem quota/available capacity (`min(total, used + avail)` with free-headroom floor).
    pub(super) fn compute_live_disk_usage(
        dir_fd: &OwnedFd,
        dir_path: &Path,
        used_bytes: u64,
        budget_override: Option<u64>,
    ) -> Result<DiskUsage> {
        Ok(compute_live_disk_usage_with_free(dir_fd, dir_path, used_bytes, budget_override)?.0)
    }

    /// Same as [`compute_live_disk_usage`], additionally returning remaining free headroom bytes.
    pub(super) fn compute_live_disk_usage_with_free(
        dir_fd: &OwnedFd,
        dir_path: &Path,
        used_bytes: u64,
        budget_override: Option<u64>,
    ) -> Result<(DiskUsage, u64)> {
        if let Some(budget) = budget_override {
            ensure!(budget > 0, "disk quota budget must be positive");
            let free = budget.saturating_sub(used_bytes);
            return Ok((compute_disk_usage(used_bytes, budget, false), free));
        }
        let mut vfs: libc::statvfs = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::fstatvfs(dir_fd.as_raw_fd(), &mut vfs) };
        if rc != 0 {
            return Err(
                anyhow::Error::from(std::io::Error::last_os_error()).context(format!(
                    "querying filesystem capacity for '{}'",
                    dir_path.display()
                )),
            );
        }
        let block_size = if vfs.f_frsize > 0 {
            vfs.f_frsize as u64
        } else {
            vfs.f_bsize as u64
        };
        let total = (vfs.f_blocks as u64)
            .checked_mul(block_size)
            .context("filesystem capacity overflow")?;
        ensure!(
            total > 0,
            "filesystem capacity for '{}' could not be determined (reported 0 bytes)",
            dir_path.display()
        );
        let avail = (vfs.f_bavail as u64)
            .checked_mul(block_size)
            .context("filesystem available space overflow")?;
        // Effective capacity for this tree on a bounded volume or quota-enforced filesystem:
        // `used + avail` (never exceeding `total`), plus an explicit minimum free headroom floor.
        let effective_budget = used_bytes.saturating_add(avail).min(total).max(1);
        let low_headroom = avail < MIN_FREE_HEADROOM_BYTES;
        Ok((
            compute_disk_usage(used_bytes, effective_budget, low_headroom),
            avail,
        ))
    }

    fn list_top_level_names(dir_fd: &OwnedFd) -> Result<Vec<String>> {
        let dir_ptr = open_independent_dir_stream(dir_fd)?;
        struct DirDrop(*mut libc::DIR);
        impl Drop for DirDrop {
            fn drop(&mut self) {
                unsafe { libc::closedir(self.0) };
            }
        }
        let _guard = DirDrop(dir_ptr);
        let mut names = Vec::new();
        loop {
            let ent = unsafe {
                *errno_ptr() = 0;
                libc::readdir(dir_ptr)
            };
            if ent.is_null() {
                let err = unsafe { *errno_ptr() };
                if err != 0 {
                    return Err(std::io::Error::from_raw_os_error(err).into());
                }
                break;
            }
            let c_name = unsafe { std::ffi::CStr::from_ptr((*ent).d_name.as_ptr()) };
            let b = c_name.to_bytes();
            if b == b"." || b == b".." {
                continue;
            }
            names.push(String::from_utf8_lossy(b).into_owned());
        }
        names.sort();
        Ok(names)
    }

    fn check_nonempty_private_file_at(
        dir_fd: &OwnedFd,
        dir_path: &Path,
        name: &str,
        expected_dev: u64,
    ) -> Result<()> {
        let c_name = CString::new(name)?;
        let full = dir_path.join(name);
        let st = fstatat_nofollow(dir_fd.as_raw_fd(), &c_name)
            .with_context(|| format!("missing '{}' in reopened state directory", full.display()))?;
        check_private_file_stat(&st, &full, expected_dev)?;
        ensure!(
            st.st_size > 0,
            "'{}' is empty in reopened state directory",
            full.display()
        );
        Ok(())
    }

    fn acquire_custody_lock(
        dir_fd: &OwnedFd,
        dir_path: &Path,
        expected_dev: u64,
        init: bool,
    ) -> Result<File> {
        let c_lock = CString::new(LOCK_NAME)?;
        let lock_path = dir_path.join(LOCK_NAME);
        let flags = libc::O_RDWR
            | libc::O_NOFOLLOW
            | libc::O_CLOEXEC
            | if init {
                libc::O_CREAT | libc::O_EXCL
            } else {
                0
            };
        let fd = unsafe {
            libc::openat(
                dir_fd.as_raw_fd(),
                c_lock.as_ptr(),
                flags,
                0o600 as libc::c_uint,
            )
        };
        if fd < 0 {
            return Err(anyhow::Error::from(std::io::Error::last_os_error())
                .context(format!("opening custody lock '{}'", lock_path.display())));
        }
        let file = unsafe { File::from_raw_fd(fd) };
        let st_open = fstat_fd(file.as_raw_fd())?;
        check_private_file_stat(&st_open, &lock_path, expected_dev)?;
        ensure!(st_open.st_mode & 0o7777 == 0o600, "LOCK requires 0600");
        if init {
            sync_fd(dir_fd, dir_path)?;
        }
        file.try_lock().map_err(|e| match e {
            std::fs::TryLockError::WouldBlock => anyhow::anyhow!(
                "state directory '{}' is already locked by another running process",
                dir_path.display()
            ),
            std::fs::TryLockError::Error(ioe) => anyhow::Error::from(ioe).context(format!(
                "acquiring exclusive OS lock on '{}'",
                lock_path.display()
            )),
        })?;
        let st_dir = fstatat_nofollow(dir_fd.as_raw_fd(), &c_lock)
            .with_context(|| format!("rechecking lock inode '{}'", lock_path.display()))?;
        ensure!(
            st_dir.st_dev == st_open.st_dev && st_dir.st_ino == st_open.st_ino,
            "state lock '{}' was replaced while locking",
            lock_path.display()
        );
        check_private_file_stat(&st_dir, &lock_path, expected_dev)?;
        Ok(file)
    }

    fn private_custody_files(
        dir: &Path,
        init: bool,
        file_names: &[&str],
    ) -> Result<(File, File, Vec<File>)> {
        validate_state_dir_path(dir, &[])?;
        let (fd, dev, _) = walk_verified_dir(dir, init)?;
        check_local_filesystem(&fd, dir)?;
        ensure!(
            fstat_fd(fd.as_raw_fd())?.st_mode & 0o7777 == 0o700,
            "custody requires 0700"
        );
        // Acquire exclusive LOCK BEFORE listing entries so concurrent Init/Open cannot race
        // on directory contents and Open never spuriously recreates a missing LOCK.
        let lock = acquire_custody_lock(&fd, dir, dev, init)?;
        let entries = list_top_level_names(&fd)?;
        ensure!(
            if init {
                entries.len() == 1 && entries[0] == LOCK_NAME
            } else {
                entries.len() == file_names.len() + 1
                    && entries.iter().any(|s| s == LOCK_NAME)
                    && file_names.iter().all(|n| entries.iter().any(|s| s == n))
            },
            "missing or ambiguous signing state"
        );
        let open = |name: &str| -> Result<File> {
            let c = CString::new(name)?;
            let flags = libc::O_RDWR
                | libc::O_CLOEXEC
                | libc::O_NOFOLLOW
                | libc::O_NONBLOCK
                | if init {
                    libc::O_CREAT | libc::O_EXCL
                } else {
                    0
                };
            // SAFETY: fd remains open, and c is a NUL-terminated single component.
            let raw =
                unsafe { libc::openat(fd.as_raw_fd(), c.as_ptr(), flags, 0o600 as libc::c_uint) };
            if raw < 0 {
                return Err(std::io::Error::last_os_error().into());
            }
            // SAFETY: successful openat transfers one owned descriptor.
            let file = unsafe { File::from_raw_fd(raw) };
            let st = fstat_fd(raw)?;
            check_private_file_stat(&st, &dir.join(name), dev)?;
            ensure!(
                st.st_mode & 0o7777 == 0o600,
                "private signer files require 0600"
            );
            Ok(file)
        };
        let mut files = Vec::with_capacity(file_names.len());
        for &name in file_names {
            files.push(open(name)?);
        }
        Ok((fd.into(), lock, files))
    }

    /// Reuse the observer path walk and lock checks for single-writer signing journals.
    pub(crate) fn signer_files(dir: &Path, init: bool) -> Result<(File, File, File, File)> {
        let (dir_file, lock, mut files) = private_custody_files(dir, init, &["key", "journal"])?;
        let journal = files.pop().expect("journal file");
        let key = files.pop().expect("key file");
        Ok((dir_file, lock, key, journal))
    }

    /// Reuse the observer path walk and lock checks for single-writer durable local veto stores.
    pub(crate) fn veto_files(dir: &Path, init: bool) -> Result<(File, File, File)> {
        let (dir_file, lock, mut files) = private_custody_files(dir, init, &["veto.journal"])?;
        let journal = files.pop().expect("veto.journal file");
        Ok((dir_file, lock, journal))
    }

    pub(super) fn open_guarded(
        dir: &Path,
        origin: StateOrigin,
        join_invite_key: Option<[u8; 32]>,
        explicit_endpoint_secret: Option<[u8; 32]>,
        budget_override: Option<u64>,
    ) -> Result<OrgStateGuard> {
        let (dir_fd, root_dev, root_ino) = walk_verified_dir(dir, true)?;
        check_local_filesystem(&dir_fd, dir)?;
        let lock_file = acquire_exclusive_lock(&dir_fd, dir, root_dev)?;
        let lock = Arc::new(StateLockHandle::new(lock_file));

        // Check existing top-level entries under exclusive lock.
        let top_entries = list_top_level_names(&dir_fd)?;
        let is_new = top_entries.len() == 1 && top_entries[0] == LOCK_NAME;

        let docs_dir = dir.join(DOCS_SUBDIR);
        let blobs_dir = dir.join(BLOBS_SUBDIR);

        if is_new {
            warn_if_creation_mask_broad(&dir_fd, dir);
            let ep_secret =
                explicit_endpoint_secret.unwrap_or_else(|| SecretKey::generate().to_bytes());
            let peer_id = *SecretKey::from_bytes(&ep_secret).public().as_bytes();
            let invite_key = match origin {
                StateOrigin::Create => join_invite_key.unwrap_or_else(|| Invite::create().key),
                StateOrigin::Join => join_invite_key
                    .context("Join origin requires an operator-supplied invite key")?,
            };
            let namespace_id = derive_namespace_secret(&invite_key).id();

            write_file_atomic_noclobber(&dir_fd, dir, ENDPOINT_KEY_NAME, &ep_secret)?;
            if origin == StateOrigin::Create {
                write_file_atomic_noclobber(&dir_fd, dir, SEED_KEY_NAME, &invite_key)?;
            }
            let (docs_fd, docs_ino) = open_or_create_subdir(&dir_fd, dir, DOCS_SUBDIR, root_dev)?;
            let (blobs_fd, _blobs_ino) =
                open_or_create_subdir(&dir_fd, dir, BLOBS_SUBDIR, root_dev)?;
            let (_blobs_data_fd, _) =
                open_or_create_subdir(&blobs_fd, &blobs_dir, "data", root_dev)?;
            let (_blobs_temp_fd, _) =
                open_or_create_subdir(&blobs_fd, &blobs_dir, "temp", root_dev)?;
            // Pre-create empty 0600 database files so redb initializes them in-place with
            // private 0600 permissions even when the caller runs with a broader umask (ADR 010).
            write_file_atomic_noclobber(&docs_fd, &docs_dir, "docs.redb", &[])?;
            write_file_atomic_noclobber(&blobs_fd, &blobs_dir, "blobs.db", &[])?;
            sync_fd(&dir_fd, dir)?;

            let used_bytes = measure_and_verify_tree(&dir_fd, dir, root_dev, root_ino)?;
            let usage = compute_live_disk_usage(&dir_fd, dir, used_bytes, budget_override)?;
            ensure!(
                !usage.stop_90,
                "state directory '{}' disk usage ({} / {} bytes) exceeds 90% budget",
                dir.display(),
                usage.used_bytes,
                usage.budget_bytes
            );

            Ok(OrgStateGuard {
                root: dir.to_path_buf(),
                docs_dir,
                blobs_dir,
                lock,
                root_dev,
                root_ino,
                docs_ino,
                is_new: true,
                origin,
                endpoint_secret: ep_secret,
                invite_key,
                namespace_id,
                peer_id,
                budget_override,
                initial_usage: usage,
            })
        } else {
            // Reopen: validate ENTIRE existing tree strictly (no symlinks, modes & 0o077 == 0,
            // owner == euid, nlink == 1, same st_dev, no bind mounts) BEFORE reading secrets or opening DBs!
            let used_bytes = measure_and_verify_tree(&dir_fd, dir, root_dev, root_ino)?;
            let usage = compute_live_disk_usage(&dir_fd, dir, used_bytes, budget_override)?;
            ensure!(
                !usage.stop_90,
                "state directory '{}' disk usage ({} / {} bytes) exceeds 90% budget",
                dir.display(),
                usage.used_bytes,
                usage.budget_bytes
            );

            // Require complete layout and manifest (partial initialization fails closed!).
            let manifest_raw = read_regular_file_at(
                &dir_fd,
                MANIFEST_NAME,
                MAX_MANIFEST_BYTES + 1,
                root_dev,
            )
            .with_context(|| {
                format!(
                    "missing or unreadable {} in '{}' (incomplete initialization or corruption)",
                    MANIFEST_NAME,
                    dir.display()
                )
            })?;
            let manifest = parse_manifest_object(&manifest_raw, "manifest.json")?;
            ensure!(
                manifest.origin == origin,
                "state directory '{}' origin {:?} disagrees with launch mode {:?}",
                dir.display(),
                manifest.origin,
                origin
            );

            let ep_raw = read_regular_file_at(&dir_fd, ENDPOINT_KEY_NAME, 64, root_dev)?;
            ensure!(
                ep_raw.len() == 32,
                "endpoint.key length {} != 32 bytes",
                ep_raw.len()
            );
            let endpoint_secret: [u8; 32] = ep_raw.try_into().unwrap();
            if let Some(expected_ep) = explicit_endpoint_secret {
                ensure!(
                    endpoint_secret == expected_ep,
                    "persisted endpoint.key disagrees with custody signer key"
                );
            }
            let peer_id = *SecretKey::from_bytes(&endpoint_secret).public().as_bytes();
            let manifest_peer = parse_hex_digest(&manifest.peer_id)?;
            ensure!(
                peer_id == manifest_peer,
                "endpoint.key public peer_id disagrees with manifest.json"
            );

            let invite_key: [u8; 32] = match origin {
                StateOrigin::Create => {
                    let seed_raw = read_regular_file_at(&dir_fd, SEED_KEY_NAME, 64, root_dev)?;
                    ensure!(
                        seed_raw.len() == 32,
                        "seed.key length {} != 32 bytes",
                        seed_raw.len()
                    );
                    let seed: [u8; 32] = seed_raw.try_into().unwrap();
                    ensure!(
                        join_invite_key.is_none_or(|key| key == seed),
                        "creator namespace disagrees with persistent seed"
                    );
                    seed
                }
                StateOrigin::Join => {
                    let seed_c = CString::new(SEED_KEY_NAME)?;
                    match fstatat_nofollow(dir_fd.as_raw_fd(), &seed_c) {
                        Err(e) if e.kind() == ErrorKind::NotFound => {}
                        Ok(_) => bail!(
                            "unexpected seed.key present in Join state directory '{}'",
                            dir.display()
                        ),
                        Err(e) => {
                            return Err(anyhow::Error::from(e).context(format!(
                                "checking absence of seed.key in '{}'",
                                dir.display()
                            )));
                        }
                    }
                    join_invite_key
                        .context("Join origin requires an operator-supplied invite key")?
                }
            };

            let namespace_id = derive_namespace_secret(&invite_key).id();
            let manifest_ns = parse_hex_digest(&manifest.namespace_id)?;
            ensure!(
                *namespace_id.as_bytes() == manifest_ns,
                "invite namespace disagrees with manifest.json in '{}' (wrong invite or key)",
                dir.display()
            );

            // Require COMPLETE subdirectory layout AND non-empty private DBs BEFORE calling
            // create-on-open iroh APIs (P1-03: never let FsStore recreate missing blobs/temp!).
            let (docs_fd, docs_ino) = open_existing_subdir(&dir_fd, dir, DOCS_SUBDIR, root_dev)?;
            let (blobs_fd, _blobs_ino) =
                open_existing_subdir(&dir_fd, dir, BLOBS_SUBDIR, root_dev)?;
            let _ = open_existing_subdir(&blobs_fd, &blobs_dir, "data", root_dev)?;
            let _ = open_existing_subdir(&blobs_fd, &blobs_dir, "temp", root_dev)?;

            check_nonempty_private_file_at(&docs_fd, &docs_dir, "docs.redb", root_dev)?;
            check_nonempty_private_file_at(&docs_fd, &docs_dir, "default-author", root_dev)?;
            check_nonempty_private_file_at(&blobs_fd, &blobs_dir, "blobs.db", root_dev)?;

            Ok(OrgStateGuard {
                root: dir.to_path_buf(),
                docs_dir,
                blobs_dir,
                lock,
                root_dev,
                root_ino,
                docs_ino,
                is_new: false,
                origin,
                endpoint_secret,
                invite_key,
                namespace_id,
                peer_id,
                budget_override,
                initial_usage: usage,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scenario: Validate `--state-dir` / `org_state_dir` against empty, relative, `..`,
    /// overlapping `model_dir`/`out`/`weights`, dangling output symlink aliases, and
    /// parent-traversal aliases before any filesystem open.
    /// Guarantees: Only disjoint absolute paths without parent traversal or alias collisions pass.
    #[test]
    fn state_dir_path_validation_and_disjointness() -> Result<()> {
        let td = tempfile::tempdir()?;
        let root = td.path().canonicalize()?;
        let model = root.join("model");
        let out = root.join("out");
        let weights = root.join("weights.safetensors");
        let state = root.join("state");
        fs::create_dir_all(&model)?;
        fs::create_dir_all(&out)?;
        fs::write(&weights, b"w")?;

        validate_state_dir_path(&state, &[&model, &out, &weights])?;

        // Reject empty, relative, and `..` paths.
        assert!(validate_state_dir_path(Path::new(""), &[]).is_err());
        assert!(validate_state_dir_path(Path::new("relative/state"), &[]).is_err());
        assert!(validate_state_dir_path(&root.join("a/../state"), &[]).is_err());

        // Reject overlapping / nested / parent paths against model_dir, out, weights.
        assert!(validate_state_dir_path(&model, &[&model]).is_err());
        assert!(validate_state_dir_path(&model.join("sub"), &[&model]).is_err());
        assert!(validate_state_dir_path(&root, &[&model]).is_err());
        assert!(validate_state_dir_path(&out, &[&out]).is_err());
        assert!(validate_state_dir_path(&weights, &[&weights]).is_err());

        // Reject unresolved `..` traversal in forbidden path resolving to `state` (P1-04).
        let sneak_out = root.join("out/../state");
        assert!(validate_state_dir_path(&state, &[&sneak_out]).is_err());

        // Reject dangling symlink alias targeting not-yet-created `state` (P1-04).
        #[cfg(unix)]
        {
            let dangling_out = root.join("out-alias");
            std::os::unix::fs::symlink(&state, &dangling_out)?;
            assert!(
                validate_state_dir_path(&state, &[&dangling_out]).is_err(),
                "dangling symlink alias into not-yet-created state_dir must be rejected"
            );
        }

        // On macOS case-insensitive filesystems, reject ASCII case-folded collision.
        #[cfg(target_os = "macos")]
        {
            let upper_state = root.join("STATE");
            assert!(validate_state_dir_path(&upper_state, &[&state]).is_err());
        }
        Ok(())
    }

    /// Scenario: Open a persistent Observer state directory under exclusive OS lock, race a
    /// second opener, test partial initialization without manifest, symlinked ancestors/targets/
    /// keys/DBs/blobs, group-writable non-sticky ancestors, widened live file modes, missing
    /// `blobs/temp`, truncated keys, wrong origin, hard-linked keys, externally-tagged origin
    /// `{"create":null}`, and positional JSON array manifests.
    /// Guarantees: Exclusive locking prevents concurrent writers, incomplete or tampered trees
    /// fail closed consistently at startup/live-check/reopen, and only strict `0700`/`0600`
    /// private trees with strict string-origin v1 manifests reopen.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn guard_lock_permissions_symlinks_hardlinks_and_manifest_checks() -> Result<()> {
        use std::os::unix::fs::PermissionsExt;

        let td = tempfile::tempdir()?;
        let root = td.path().canonicalize()?;
        let state = root.join("obs-state");

        // 1. Fresh Create init + exclusive lock contention.
        let guard = OrgStateGuard::open(&state, &[], StateOrigin::Create, None, Some(100_000_000))?;
        assert!(guard.is_new());
        assert!(state.join("LOCK").is_file());
        assert!(state.join("endpoint.key").is_file());
        assert!(state.join("seed.key").is_file());
        assert!(!state.join("manifest.json").exists());

        // Second opener on same directory must fail due to exclusive OS lock!
        let err = OrgStateGuard::open(&state, &[], StateOrigin::Create, None, Some(100_000_000))
            .err()
            .expect("second opener must fail while lock is held");
        assert!(
            err.to_string().contains("locked"),
            "unexpected lock error: {err:#}"
        );

        // Dropping guard without committing manifest leaves partial init -> reopen MUST fail closed!
        drop(guard);
        assert!(
            OrgStateGuard::open(&state, &[], StateOrigin::Create, None, Some(100_000_000)).is_err(),
            "partial initialization without manifest must fail closed"
        );

        // 2. Symlinked ancestor, symlinked target, and group-writable non-sticky ancestor rejected!
        let sym_anc = root.join("sym-anc");
        let real_anc = root.join("real-anc");
        fs::create_dir(&real_anc)?;
        std::os::unix::fs::symlink(&real_anc, &sym_anc)?;
        assert!(
            OrgStateGuard::open(
                &sym_anc.join("state"),
                &[],
                StateOrigin::Create,
                None,
                Some(100_000_000)
            )
            .is_err()
        );

        let sym_dir = root.join("sym-dir");
        std::os::unix::fs::symlink(&real_anc, &sym_dir)?;
        assert!(
            OrgStateGuard::open(&sym_dir, &[], StateOrigin::Create, None, Some(100_000_000))
                .is_err()
        );

        let gw_anc = root.join("gw-anc");
        fs::create_dir(&gw_anc)?;
        fs::set_permissions(&gw_anc, fs::Permissions::from_mode(0o775))?;
        assert!(
            OrgStateGuard::open(
                &gw_anc.join("state"),
                &[],
                StateOrigin::Create,
                None,
                Some(100_000_000)
            )
            .is_err(),
            "group-writable non-sticky ancestor must be rejected"
        );

        // 3. Permissive mode (0755) on existing state dir must be rejected!
        let wide_dir = root.join("wide-dir");
        fs::create_dir(&wide_dir)?;
        fs::set_permissions(&wide_dir, fs::Permissions::from_mode(0o755))?;
        assert!(
            OrgStateGuard::open(&wide_dir, &[], StateOrigin::Create, None, Some(100_000_000))
                .is_err()
        );

        // 4. Populate a complete private directory for reopen, runtime mode, and tamper checks!
        let hard_dir = root.join("hard-dir");
        let g2 = OrgStateGuard::open(&hard_dir, &[], StateOrigin::Create, None, Some(100_000_000))?;
        fs::write(g2.docs_dir().join("docs.redb"), b"placeholder")?;
        fs::set_permissions(
            g2.docs_dir().join("docs.redb"),
            fs::Permissions::from_mode(0o600),
        )?;
        fs::write(g2.docs_dir().join("default-author"), b"placeholder")?;
        fs::set_permissions(
            g2.docs_dir().join("default-author"),
            fs::Permissions::from_mode(0o600),
        )?;
        fs::write(g2.blobs_dir().join("blobs.db"), b"placeholder")?;
        fs::set_permissions(
            g2.blobs_dir().join("blobs.db"),
            fs::Permissions::from_mode(0o600),
        )?;
        g2.commit_manifest()?;

        // Live check_disk_usage() MUST reject widened (0644) AND executable (0700) secret files!
        for bad_mode in [0o644u32, 0o700u32] {
            fs::set_permissions(
                hard_dir.join("endpoint.key"),
                fs::Permissions::from_mode(bad_mode),
            )?;
            assert!(
                g2.check_disk_usage().is_err(),
                "runtime check_disk_usage must reject mode {:o} secret file",
                bad_mode
            );
        }
        fs::set_permissions(
            hard_dir.join("endpoint.key"),
            fs::Permissions::from_mode(0o600),
        )?;
        assert!(g2.check_disk_usage().is_ok());
        drop(g2);

        // Reopen succeeds cleanly first.
        let g3 = OrgStateGuard::open(&hard_dir, &[], StateOrigin::Create, None, Some(100_000_000))?;
        assert!(!g3.is_new());
        drop(g3);

        // Missing `blobs/temp` MUST fail closed on reopen (P1-03)!
        fs::remove_dir(hard_dir.join("blobs/temp"))?;
        assert!(
            OrgStateGuard::open(&hard_dir, &[], StateOrigin::Create, None, Some(100_000_000))
                .is_err(),
            "missing blobs/temp must fail closed on reopen without recreating it"
        );
        assert!(
            !hard_dir.join("blobs/temp").exists(),
            "failed reopen must not recreate missing blobs/temp"
        );
        fs::create_dir(hard_dir.join("blobs/temp"))?;
        fs::set_permissions(
            hard_dir.join("blobs/temp"),
            fs::Permissions::from_mode(0o700),
        )?;

        // Symlink nested inside `blobs/data/` MUST fail closed!
        let decoy = root.join("decoy");
        fs::write(&decoy, b"x")?;
        let nested_sym = hard_dir.join("blobs/data/evil.data");
        std::os::unix::fs::symlink(&decoy, &nested_sym)?;
        assert!(
            OrgStateGuard::open(&hard_dir, &[], StateOrigin::Create, None, Some(100_000_000))
                .is_err(),
            "symlink nested inside blobs/data must fail closed"
        );
        fs::remove_file(&nested_sym)?;

        // Wrong origin (Join on Create dir) fails!
        assert!(
            OrgStateGuard::open(
                &hard_dir,
                &[],
                StateOrigin::Join,
                Some([7u8; 32]),
                Some(100_000_000)
            )
            .is_err()
        );

        // Hard-link endpoint.key -> reopen fails!
        let link_copy = root.join("link-copy");
        fs::hard_link(hard_dir.join("endpoint.key"), &link_copy)?;
        assert!(
            OrgStateGuard::open(&hard_dir, &[], StateOrigin::Create, None, Some(100_000_000))
                .is_err()
        );
        fs::remove_file(&link_copy)?;

        // Truncated endpoint.key -> reopen fails!
        let saved_ep = fs::read(hard_dir.join("endpoint.key"))?;
        fs::write(hard_dir.join("endpoint.key"), &saved_ep[..16])?;
        assert!(
            OrgStateGuard::open(&hard_dir, &[], StateOrigin::Create, None, Some(100_000_000))
                .is_err()
        );
        fs::write(hard_dir.join("endpoint.key"), &saved_ep)?;
        fs::set_permissions(
            hard_dir.join("endpoint.key"),
            fs::Permissions::from_mode(0o600),
        )?;

        // Externally tagged `{"origin":{"create":null}}` manifest MUST be rejected (P1-02)!
        let m = StateManifestV1::build(
            StateOrigin::Create,
            derive_namespace_secret(&[1u8; 32]).id(),
            [2u8; 32],
        );
        let tagged_origin = serde_json::to_vec(&serde_json::json!({
            "version": m.version,
            "origin": {"create": null},
            "namespace_id": m.namespace_id,
            "peer_id": m.peer_id
        }))?;
        assert!(
            parse_manifest_object(&tagged_origin, "tagged").is_err(),
            "externally tagged origin object must be rejected"
        );

        // Positional JSON array manifest rejected!
        let arr = serde_json::to_vec(&serde_json::json!([
            m.version,
            m.origin,
            m.namespace_id,
            m.peer_id
        ]))?;
        assert!(parse_manifest_object(&arr, "array").is_err());
        Ok(())
    }
}
