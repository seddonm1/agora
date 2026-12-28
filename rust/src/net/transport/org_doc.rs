//! Production [`Organization`](super::io::Organization) and
//! [`ObserverOrg`](super::io::ObserverOrg) adapter backed by `iroh-docs` and `iroh-blobs`.
//!
//! Uses `iroh-docs` range-based set reconciliation and per-author Ed25519 signatures
//! over a shared namespace derived from [`Invite::key`](super::Invite::key), feeding
//! validated entries into the pure Sans-I/O [`BanTable`](crate::net::protocol::sentinel::BanTable),
//! [`WorkLedger`](crate::net::protocol::ledger::WorkLedger), and
//! [`ObserverDirectory`](crate::net::protocol::observer::ObserverDirectory) state machines.
//!
//! Key schema (each entry is cryptographically signed by its author `EndpointId`):
//! - `ban/<hex(target)>` -> postcard [`Accusation`]
//! - `receipt/<hex(run_id)>/<stage>/<round>/<hex(group_id)>/<start>-<end>` -> postcard [`WorkReceipt`]
//! - `attest/<hex(run_id)>/<stage>/<round>/<hex(group_id)>/<hex(reducer)>` -> postcard [`ReceiptAttestation`]
//! - `observer/<hex(peer)>` -> postcard [`ObserverRecordV1`]

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    sync::Weak,
    time::Duration,
};

use anyhow::{Result, ensure};
use futures_util::StreamExt;
use iroh::EndpointId;
use iroh_blobs::Hash;
use iroh_docs::{
    Author, AuthorId, Capability, ContentStatus, Entry, NamespaceSecret,
    api::Doc,
    engine::LiveEvent,
    protocol::Docs,
    store::{DownloadPolicy, FilterKind, Query},
};
use iroh_tickets::endpoint::EndpointTicket;
use tokio::{
    io::AsyncReadExt,
    sync::{mpsc, oneshot, watch},
    time::{self, Instant},
};
use tokio_util::bytes::Bytes;
use tokio_util::sync::CancellationToken;

use crate::net::protocol::{
    PeerId,
    ledger::{ReceiptAttestation, WorkReceipt},
    observer::{
        DocOrder, MAX_DIRECTORY_ENTRIES, MAX_OBSERVER_ENTRY_BYTES, ObserverFact, ObserverRecordV1,
        decode_observer, encode_observer, observer_key, parse_observer_key,
    },
    pipeline_directory::{
        MAX_PIPELINE_DIRECTORY_ENTRIES, PipelineFact, PipelineRecordV1, decode_pipeline_record,
        encode_pipeline_record, parse_pipeline_key, pipeline_key,
    },
    sentinel::Accusation,
};

/// Maximum accepted blob size for any org-doc entry (guards against memory abuse).
pub(super) const MAX_ORG_ENTRY_BYTES: u64 = MAX_OBSERVER_ENTRY_BYTES as u64;
const MAX_PENDING_ENTRIES: usize = 512;
const MAX_DEDUP_ENTRIES: usize = 4096;

/// Decoded, author- and key-verified organization fact ready for Sans-I/O ingestion.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum OrgFact {
    Ban(Accusation),
    Receipt(WorkReceipt),
    Attestation(ReceiptAttestation),
    Observer(Box<ObserverFact>),
    Pipeline(Box<PipelineFact>),
}

/// Outbound write command handled by [`run_org_doc`].
pub(super) enum OrgWrite {
    /// Best-effort write for ban/receipt/attestation keys.
    FireAndForget(Vec<u8>, Vec<u8>),
    /// Acknowledged latest-value publication for `observer/<local>` returning its [`DocOrder`].
    Observer {
        key: Vec<u8>,
        value: Vec<u8>,
        reply: oneshot::Sender<Result<DocOrder>>,
    },
    /// Acknowledged latest-value publication for `pipeline/<local>` returning its [`DocOrder`].
    Pipeline {
        key: Vec<u8>,
        value: Vec<u8>,
        reply: oneshot::Sender<Result<DocOrder>>,
    },
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Canonical `iroh-docs` key for a ban accusation against `target`.
pub(super) fn ban_key(target: &PeerId) -> Vec<u8> {
    format!("ban/{}", hex_encode(target)).into_bytes()
}

/// Canonical `iroh-docs` key for a reducer's post-SENTINEL [`WorkReceipt`].
pub(super) fn receipt_key(r: &WorkReceipt) -> Vec<u8> {
    format!(
        "receipt/{}/{}/{}/{}/{}-{}",
        hex_encode(&r.run_id),
        r.stage_id,
        r.round,
        hex_encode(&r.group_id),
        r.chunk_start,
        r.chunk_end
    )
    .into_bytes()
}

/// Canonical `iroh-docs` key for a receiver's [`ReceiptAttestation`].
pub(super) fn attest_key(a: &ReceiptAttestation) -> Vec<u8> {
    format!(
        "attest/{}/{}/{}/{}/{}",
        hex_encode(&a.run_id),
        a.stage_id,
        a.round,
        hex_encode(&a.group_id),
        hex_encode(&a.reducer)
    )
    .into_bytes()
}

/// Encodes an [`Accusation`] into `(key, value)` for `iroh-docs`.
pub(super) fn encode_ban(acc: &Accusation) -> Result<(Vec<u8>, Vec<u8>)> {
    Ok((ban_key(&acc.target), postcard::to_allocvec(acc)?))
}

/// Encodes a [`WorkReceipt`] into `(key, value)` for `iroh-docs`.
pub(super) fn encode_receipt(receipt: &WorkReceipt) -> Result<(Vec<u8>, Vec<u8>)> {
    Ok((receipt_key(receipt), postcard::to_allocvec(receipt)?))
}

/// Encodes a [`ReceiptAttestation`] into `(key, value)` for `iroh-docs`.
pub(super) fn encode_attestation(att: &ReceiptAttestation) -> Result<(Vec<u8>, Vec<u8>)> {
    Ok((attest_key(att), postcard::to_allocvec(att)?))
}

/// Encodes an [`ObserverRecordV1`] into `(key, value)` for `iroh-docs`.
pub(super) fn encode_observer_entry(record: &ObserverRecordV1) -> Result<(Vec<u8>, Vec<u8>)> {
    Ok((observer_key(&record.peer), encode_observer(record)?))
}

/// Encodes a [`PipelineRecordV1`] into `(key, value)` for `iroh-docs`.
pub(super) fn encode_pipeline_entry(record: &PipelineRecordV1) -> Result<(Vec<u8>, Vec<u8>)> {
    Ok((pipeline_key(&record.peer), encode_pipeline_record(record)?))
}

/// Validates an online pipeline record's embedded `EndpointTicket` against its peer identity
/// and the local endpoint's relay/loopback scope policy.
pub(super) fn validate_pipeline_ticket(
    record: &PipelineRecordV1,
    allow_relay: bool,
) -> Result<Option<iroh::EndpointAddr>> {
    if !record.online {
        return Ok(None);
    }
    let text = std::str::from_utf8(&record.address)?;
    ensure!(!text.contains("agora4."), "pipeline ticket contains invite");
    let ticket: EndpointTicket = text.parse()?;
    let canonical = ticket.to_string();
    ensure!(
        canonical.as_bytes() == record.address.as_slice(),
        "noncanonical pipeline EndpointTicket"
    );
    let addr = ticket.endpoint_addr().clone();
    ensure!(
        *addr.id.as_bytes() == record.peer,
        "pipeline ticket EndpointId disagrees with record peer"
    );
    super::Invite {
        key: [0; 32],
        seeds: vec![addr.clone()],
    }
    .validate_scope(allow_relay)?;
    Ok(Some(addr))
}

/// Validates a serving observer's embedded `EndpointTicket` against its peer identity
/// and the local endpoint's relay/loopback scope policy.
pub(super) fn validate_observer_ticket(
    record: &ObserverRecordV1,
    allow_relay: bool,
) -> Result<Option<iroh::EndpointAddr>> {
    if !record.serving {
        return Ok(None);
    }
    let text = std::str::from_utf8(&record.address)?;
    ensure!(!text.contains("agora4."), "observer ticket contains invite");
    let ticket: EndpointTicket = text.parse()?;
    let canonical = ticket.to_string();
    ensure!(
        canonical.as_bytes() == record.address.as_slice(),
        "noncanonical observer EndpointTicket"
    );
    let addr = ticket.endpoint_addr().clone();
    ensure!(
        *addr.id.as_bytes() == record.peer,
        "observer ticket EndpointId disagrees with record peer"
    );
    super::Invite {
        key: [0; 32],
        seeds: vec![addr.clone()],
    }
    .validate_scope(allow_relay)?;
    Ok(Some(addr))
}

/// Pure decoder verifying size cap, key schema, trailing bytes, and cryptographic
/// author binding (`entry.author() == payload author`) before Sans-I/O ingestion.
pub(super) fn decode_org_entry_with_order(
    author: &PeerId,
    key: &[u8],
    value: &[u8],
    order: DocOrder,
    allow_relay: bool,
) -> Option<OrgFact> {
    if value.len() as u64 > MAX_ORG_ENTRY_BYTES {
        return None;
    }
    if key.starts_with(b"ban/") {
        let (acc, rest) = postcard::take_from_bytes::<Accusation>(value).ok()?;
        if !rest.is_empty() || !acc.is_valid() || &acc.accuser != author {
            return None;
        }
        if key != ban_key(&acc.target).as_slice() {
            return None;
        }
        Some(OrgFact::Ban(acc))
    } else if key.starts_with(b"receipt/") {
        let (receipt, rest) = postcard::take_from_bytes::<WorkReceipt>(value).ok()?;
        if !rest.is_empty() || !receipt.is_valid() || &receipt.issuer != author {
            return None;
        }
        if key != receipt_key(&receipt).as_slice() {
            return None;
        }
        Some(OrgFact::Receipt(receipt))
    } else if key.starts_with(b"attest/") {
        let (att, rest) = postcard::take_from_bytes::<ReceiptAttestation>(value).ok()?;
        if !rest.is_empty() || !att.is_valid() || &att.attester != author {
            return None;
        }
        if key != attest_key(&att).as_slice() {
            return None;
        }
        Some(OrgFact::Attestation(att))
    } else if key.starts_with(b"observer/") {
        let key_peer = parse_observer_key(key).ok()?;
        if &key_peer != author {
            return None;
        }
        let record = decode_observer(value).ok()?;
        if &record.peer != author {
            return None;
        }
        if validate_observer_ticket(&record, allow_relay).is_err() {
            return None;
        }
        Some(OrgFact::Observer(Box::new(ObserverFact { order, record })))
    } else if key.starts_with(b"pipeline/") {
        let key_peer = parse_pipeline_key(key).ok()?;
        if &key_peer != author {
            return None;
        }
        let record = decode_pipeline_record(value).ok()?;
        if &record.peer != author {
            return None;
        }
        if validate_pipeline_ticket(&record, allow_relay).is_err() {
            return None;
        }
        Some(OrgFact::Pipeline(Box::new(PipelineFact { order, record })))
    } else {
        None
    }
}

/// Convenience wrapper for unit tests that do not test `observer/` ordering.
#[cfg(test)]
pub(super) fn decode_org_entry(author: &PeerId, key: &[u8], value: &[u8]) -> Option<OrgFact> {
    decode_org_entry_with_order(
        author,
        key,
        value,
        DocOrder {
            timestamp_us: 0,
            content_hash: [0; 32],
        },
        false,
    )
}

/// Opens the shared org document namespace derived from `invite_key`, imports
/// the local endpoint's Ed25519 key as its `iroh-docs` author, and configures
/// prefix-scoped download policy.
pub(super) async fn open_org_doc(
    docs: &Docs,
    secret_key: &[u8; 32],
    invite_key: &[u8; 32],
    initial_peers: Vec<iroh::EndpointAddr>,
) -> Result<(
    Doc,
    AuthorId,
    impl futures_util::Stream<Item = Result<LiveEvent>> + Send + Unpin + 'static,
)> {
    let author = Author::from_bytes(secret_key);
    let author_id = author.id();
    docs.author_import(author).await?;

    let ns_bytes = blake3::derive_key("agora-v4 org-doc-namespace", invite_key);
    let ns_secret = NamespaceSecret::from_bytes(&ns_bytes);
    let doc = docs.import_namespace(Capability::Write(ns_secret)).await?;
    doc.set_download_policy(DownloadPolicy::NothingExcept(vec![
        FilterKind::Prefix(Bytes::from_static(b"ban/")),
        FilterKind::Prefix(Bytes::from_static(b"receipt/")),
        FilterKind::Prefix(Bytes::from_static(b"attest/")),
        FilterKind::Prefix(Bytes::from_static(b"observer/")),
        FilterKind::Prefix(Bytes::from_static(b"pipeline/")),
    ]))
    .await?;

    // Subscribe BEFORE starting sync so zero live/reconciliation events can be missed.
    let events = doc.subscribe().await?;
    doc.start_sync(initial_peers).await?;
    Ok((doc, author_id, events))
}

fn entry_order(entry: &Entry) -> DocOrder {
    DocOrder {
        timestamp_us: entry.timestamp(),
        content_hash: *entry.content_hash().as_bytes(),
    }
}

async fn read_bounded_blob(
    blobs: &iroh_blobs::api::Store,
    hash: Hash,
    expected_len: u64,
    max_bytes: u64,
) -> Option<Vec<u8>> {
    if expected_len > max_bytes {
        return None;
    }
    // Stream at most max_bytes + 1 bytes instead of unbounded get_bytes (P0.10, P2-5).
    let mut reader = blobs.blobs().reader(hash).take(max_bytes + 1);
    let mut bytes = Vec::with_capacity(expected_len as usize);
    reader.read_to_end(&mut bytes).await.ok()?;
    if bytes.len() as u64 != expected_len || bytes.len() as u64 > max_bytes {
        return None;
    }
    if iroh_blobs::Hash::new(&bytes) != hash {
        return None;
    }
    Some(bytes)
}

fn record_observer_order(
    observer_orders: &mut BTreeMap<PeerId, DocOrder>,
    peer: PeerId,
    order: DocOrder,
    pinned: Option<PeerId>,
) {
    observer_orders.insert(peer, order);
    let max_len = MAX_DIRECTORY_ENTRIES + usize::from(pinned.is_some());
    while observer_orders.len() > max_len {
        let victim = observer_orders
            .keys()
            .rev()
            .find(|&&k| Some(k) != pinned)
            .copied();
        let Some(highest) = victim else { break };
        observer_orders.remove(&highest);
    }
}

fn record_pipeline_order(
    pipeline_orders: &mut BTreeMap<PeerId, DocOrder>,
    peer: PeerId,
    order: DocOrder,
) {
    pipeline_orders.insert(peer, order);
    while pipeline_orders.len() > MAX_PIPELINE_DIRECTORY_ENTRIES {
        if let Some(&highest) = pipeline_orders.keys().next_back() {
            pipeline_orders.remove(&highest);
        } else {
            break;
        }
    }
}

async fn ingest_entry(
    inner: &super::TransportInner,
    blobs: &iroh_blobs::api::Store,
    ingested: &mut HashSet<(AuthorId, Vec<u8>, Hash)>,
    observer_orders: &mut BTreeMap<PeerId, DocOrder>,
    pipeline_orders: &mut BTreeMap<PeerId, DocOrder>,
    entry: &Entry,
) {
    if entry.content_len() > MAX_ORG_ENTRY_BYTES {
        return;
    }
    let order = entry_order(entry);
    if entry.key().starts_with(b"observer/") {
        // Validate key and author binding BEFORE reading blob or updating order cache (P0.10).
        let author = *entry.author().as_bytes();
        if parse_observer_key(entry.key()).ok() != Some(author) {
            return;
        }
        if observer_orders
            .get(&author)
            .is_some_and(|prev| *prev >= order)
        {
            return;
        }
        let Some(bytes) = read_bounded_blob(
            blobs,
            entry.content_hash(),
            entry.content_len(),
            MAX_ORG_ENTRY_BYTES,
        )
        .await
        else {
            return;
        };
        // Advance order cache ONLY after complete payload & ticket validation succeeds (P0.10).
        if let Some(fact) =
            decode_org_entry_with_order(&author, entry.key(), &bytes, order, inner.internet)
        {
            record_observer_order(observer_orders, author, order, inner.pinned_observer());
            inner.apply_org_fact(fact);
        }
        return;
    }
    if entry.key().starts_with(b"pipeline/") {
        let author = *entry.author().as_bytes();
        if parse_pipeline_key(entry.key()).ok() != Some(author) {
            return;
        }
        if pipeline_orders
            .get(&author)
            .is_some_and(|prev| *prev >= order)
        {
            return;
        }
        // P2-5: Enforce the pipeline-specific 4 KiB cap BEFORE reading blob bytes!
        let Some(bytes) = read_bounded_blob(
            blobs,
            entry.content_hash(),
            entry.content_len(),
            crate::net::protocol::pipeline_directory::MAX_PIPELINE_ENTRY_BYTES as u64,
        )
        .await
        else {
            return;
        };
        if let Some(fact) =
            decode_org_entry_with_order(&author, entry.key(), &bytes, order, inner.internet)
        {
            record_pipeline_order(pipeline_orders, author, order);
            inner.apply_org_fact(fact);
        }
        return;
    }
    let dedup_key = (entry.author(), entry.key().to_vec(), entry.content_hash());
    if ingested.contains(&dedup_key) {
        return;
    }
    let Some(bytes) = read_bounded_blob(
        blobs,
        entry.content_hash(),
        entry.content_len(),
        MAX_ORG_ENTRY_BYTES,
    )
    .await
    else {
        return;
    };
    if ingested.len() >= MAX_DEDUP_ENTRIES {
        ingested.clear();
    }
    ingested.insert(dedup_key);
    let author = *entry.author().as_bytes();
    if let Some(fact) =
        decode_org_entry_with_order(&author, entry.key(), &bytes, order, inner.internet)
    {
        inner.apply_org_fact(fact);
    }
}

async fn scan_doc(
    inner: &super::TransportInner,
    doc: &Doc,
    blobs: &iroh_blobs::api::Store,
    ingested: &mut HashSet<(AuthorId, Vec<u8>, Hash)>,
    observer_orders: &mut BTreeMap<PeerId, DocOrder>,
    pipeline_orders: &mut BTreeMap<PeerId, DocOrder>,
) {
    let Ok(stream) = doc.get_many(Query::all()).await else {
        return;
    };
    tokio::pin!(stream);
    while let Some(Ok(entry)) = stream.next().await {
        ingest_entry(
            inner,
            blobs,
            ingested,
            observer_orders,
            pipeline_orders,
            &entry,
        )
        .await;
    }
}

/// Parameters for [`run_org_doc`].
pub(super) struct OrgDocDriver<E> {
    pub(super) weak: Weak<super::TransportInner>,
    pub(super) doc: Doc,
    pub(super) blobs: iroh_blobs::api::Store,
    pub(super) author_id: AuthorId,
    pub(super) events: E,
    pub(super) writes_rx: mpsc::Receiver<OrgWrite>,
    pub(super) sync_wake_rx: watch::Receiver<u64>,
    pub(super) stop: CancellationToken,
}

/// Background driver syncing local org writes into `iroh-docs`, reconciling with
/// non-banned peers, and feeding verified remote entries into Sans-I/O state.
pub(super) async fn run_org_doc<E>(driver: OrgDocDriver<E>)
where
    E: futures_util::Stream<Item = Result<LiveEvent>> + Send + Unpin + 'static,
{
    let OrgDocDriver {
        weak,
        doc,
        blobs,
        author_id,
        mut events,
        mut writes_rx,
        mut sync_wake_rx,
        stop,
    } = driver;
    let mut ingested: HashSet<(AuthorId, Vec<u8>, Hash)> = HashSet::new();
    let mut observer_orders: BTreeMap<PeerId, DocOrder> = BTreeMap::new();
    let mut pipeline_orders: BTreeMap<PeerId, DocOrder> = BTreeMap::new();
    let mut pending_hashes: HashMap<Hash, Vec<Entry>> = HashMap::new();
    let mut pending_total: usize = 0;
    let mut known_peers: HashSet<EndpointId> = HashSet::new();
    let mut next_sync = Instant::now() + Duration::from_millis(500);
    let mut sync_cursor: usize = 0;

    let work = async {
        loop {
            tokio::select! {
                biased;
                Some(write) = writes_rx.recv() => {
                    match write {
                        OrgWrite::FireAndForget(key, value) => {
                            let _ = doc.set_bytes(author_id, key, value).await;
                        }
                        OrgWrite::Observer { key, value, reply } => {
                            let res = async {
                                let hash = doc.set_bytes(author_id, key.clone(), value.clone()).await?;
                                let entry = doc
                                    .get_exact(author_id, key.clone(), false)
                                    .await?
                                    .ok_or_else(|| anyhow::anyhow!("observer entry missing after write"))?;
                                ensure!(entry.content_hash() == hash, "observer entry hash mismatch");
                                let order = entry_order(&entry);
                                if let Some(inner) = weak.upgrade() {
                                    let author = *author_id.as_bytes();
                                    if let Some(fact) = decode_org_entry_with_order(
                                        &author,
                                        &key,
                                        &value,
                                        order,
                                        inner.internet,
                                    ) {
                                        record_observer_order(
                                            &mut observer_orders,
                                            author,
                                            order,
                                            inner.pinned_observer(),
                                        );
                                        inner.apply_org_fact(fact);
                                    }
                                }
                                Ok(order)
                            }
                            .await;
                            let _ = reply.send(res);
                        }
                        OrgWrite::Pipeline { key, value, reply } => {
                            let res = async {
                                ensure!(
                                    value.len()
                                        <= crate::net::protocol::pipeline_directory::MAX_PIPELINE_ENTRY_BYTES,
                                    "pipeline entry exceeds 4 KiB cap"
                                );
                                let hash = doc.set_bytes(author_id, key.clone(), value.clone()).await?;
                                let entry = doc
                                    .get_exact(author_id, key.clone(), false)
                                    .await?
                                    .ok_or_else(|| anyhow::anyhow!("pipeline entry missing after write"))?;
                                ensure!(entry.content_hash() == hash, "pipeline entry hash mismatch");
                                ensure!(
                                    entry.content_len() == value.len() as u64,
                                    "pipeline entry readback length mismatch"
                                );
                                let order = entry_order(&entry);
                                // P2-5: Require successful local decode and application before acknowledging!
                                let inner = weak
                                    .upgrade()
                                    .ok_or_else(|| anyhow::anyhow!("transport closed during pipeline write"))?;
                                let author = *author_id.as_bytes();
                                let fact = decode_org_entry_with_order(
                                    &author,
                                    &key,
                                    &value,
                                    order,
                                    inner.internet,
                                )
                                .ok_or_else(|| {
                                    anyhow::anyhow!("published pipeline entry failed local decode/validation")
                                })?;
                                record_pipeline_order(&mut pipeline_orders, author, order);
                                inner.apply_org_fact(fact);
                                Ok(order)
                            }
                            .await;
                            let _ = reply.send(res);
                        }
                    }
                }
                Ok(()) = sync_wake_rx.changed() => {
                    sync_wake_rx.borrow_and_update();
                    let Some(inner) = weak.upgrade() else { break; };
                    let candidates = inner.org_candidate_addrs();
                    let fresh: Vec<_> = candidates
                        .into_iter()
                        .filter(|addr| known_peers.insert(addr.id))
                        .collect();
                    drop(inner);
                    if !fresh.is_empty() {
                        let _ = doc.start_sync(fresh).await;
                    }
                }
                _ = time::sleep_until(next_sync) => {
                    let Some(inner) = weak.upgrade() else { break; };
                    let candidates = inner.org_candidate_addrs();
                    known_peers.retain(|id| candidates.iter().any(|a| a.id == *id));
                    let mut to_sync: Vec<_> = candidates
                        .iter()
                        .filter(|addr| known_peers.insert(addr.id))
                        .cloned()
                        .collect();
                    if to_sync.is_empty() && !candidates.is_empty() {
                        // Round-robin anti-entropy range reconciliation with one peer per tick.
                        let idx = sync_cursor % candidates.len();
                        sync_cursor = sync_cursor.wrapping_add(1);
                        to_sync.push(candidates[idx].clone());
                    }
                    if !to_sync.is_empty() {
                        let _ = doc.start_sync(to_sync).await;
                    }
                    scan_doc(&inner, &doc, &blobs, &mut ingested, &mut observer_orders, &mut pipeline_orders).await;
                    next_sync = Instant::now() + Duration::from_secs(1);
                }
                maybe = events.next() => {
                    let Some(Ok(ev)) = maybe else { break; };
                    let Some(inner) = weak.upgrade() else { break; };
                    match ev {
                        LiveEvent::InsertLocal { .. } => {}
                        LiveEvent::InsertRemote {
                            entry,
                            content_status,
                            ..
                        } => {
                            if entry.content_len() > MAX_ORG_ENTRY_BYTES {
                                continue;
                            }
                            if content_status == ContentStatus::Complete {
                                ingest_entry(&inner, &blobs, &mut ingested, &mut observer_orders, &mut pipeline_orders, &entry).await;
                            } else if pending_total < MAX_PENDING_ENTRIES {
                                pending_total += 1;
                                pending_hashes
                                    .entry(entry.content_hash())
                                    .or_default()
                                    .push(entry);
                            }
                        }
                        LiveEvent::ContentReady { hash } => {
                            if let Some(entries) = pending_hashes.remove(&hash) {
                                pending_total = pending_total.saturating_sub(entries.len());
                                for entry in entries {
                                    ingest_entry(&inner, &blobs, &mut ingested, &mut observer_orders, &mut pipeline_orders, &entry).await;
                                }
                            } else {
                                scan_doc(&inner, &doc, &blobs, &mut ingested, &mut observer_orders, &mut pipeline_orders).await;
                            }
                        }
                        LiveEvent::PendingContentReady | LiveEvent::SyncFinished(_) => {
                            scan_doc(&inner, &doc, &blobs, &mut ingested, &mut observer_orders, &mut pipeline_orders).await;
                        }
                        LiveEvent::NeighborUp(_) | LiveEvent::NeighborDown(_) => {}
                    }
                }
            }
        }
    };
    let _ = stop.run_until_cancelled(work).await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::protocol::sentinel::FaultKind;

    #[test]
    fn org_entry_codec_verifies_author_and_key_binding() -> Result<()> {
        let acc = Accusation {
            accuser: [1; 32],
            target: [2; 32],
            run_id: [3; 32],
            stage_id: 0,
            round: 1,
            group_id: [4; 16],
            chunk: 0,
            kind: FaultKind::ContributionAnomaly,
            score: 12.0,
            threshold: 3.0,
        };
        let (k, v) = encode_ban(&acc)?;
        assert_eq!(
            decode_org_entry(&[1; 32], &k, &v),
            Some(OrgFact::Ban(acc.clone()))
        );
        // Wrong cryptographic author rejected.
        assert_eq!(decode_org_entry(&[9; 32], &k, &v), None);
        // Wrong target key rejected.
        assert_eq!(decode_org_entry(&[1; 32], &ban_key(&[9; 32]), &v), None);
        // Trailing bytes rejected.
        let mut bad = v.clone();
        bad.push(0);
        assert_eq!(decode_org_entry(&[1; 32], &k, &bad), None);

        let receipt = WorkReceipt {
            issuer: [5; 32],
            run_id: [3; 32],
            stage_id: 0,
            round: 2,
            group_id: [6; 16],
            chunk_start: 0,
            chunk_end: 2,
            accepted_chunks: 2,
            rejected_senders: 0,
            contributors: vec![([1; 32], 10), ([5; 32], 20)],
        };
        let (rk, rv) = encode_receipt(&receipt)?;
        assert_eq!(
            decode_org_entry(&[5; 32], &rk, &rv),
            Some(OrgFact::Receipt(receipt.clone()))
        );
        assert_eq!(decode_org_entry(&[1; 32], &rk, &rv), None);

        let att = ReceiptAttestation {
            attester: [1; 32],
            reducer: [5; 32],
            run_id: [3; 32],
            stage_id: 0,
            round: 2,
            group_id: [6; 16],
            accepted_chunks: 2,
            max_weight_sum: 30,
        };
        let (ak, av) = encode_attestation(&att)?;
        assert_eq!(
            decode_org_entry(&[1; 32], &ak, &av),
            Some(OrgFact::Attestation(att))
        );
        assert_eq!(decode_org_entry(&[5; 32], &ak, &av), None);
        Ok(())
    }
}
