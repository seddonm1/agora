//! Sans-I/O post-SENTINEL contribution ledger CRDT.
//!
//! Tracks each node's verified completed training work *after* SENTINEL
//! screening without trusting self-reported token counts:
//!
//! 1. **Reducer-issued [`WorkReceipt`]:** After a reducer finishes its assigned
//!    chunk range and computes valid post-SENTINEL means, it publishes one
//!    signed receipt recording the exact `(PeerId, weight)` pairs whose
//!    contributions passed SENTINEL and were accumulated into the mean(s).
//! 2. **Receiver-issued [`ReceiptAttestation`]:** After a receiving peer's own
//!    receiver-side SENTINEL validates the reducer's returned mean(s), it
//!    publishes a signed attestation confirming `(run_id, stage_id, round,
//!    group_id, reducer)` and the observed `Evidence` weight sum & chunk count.
//! 3. **Monotonic G-Set CRDT ([`WorkLedger`]):** Ingesting receipts and
//!    attestations in any order converges to the exact same state. Credit
//!    aggregation filters banned issuers/attesters at query time so bans
//!    arriving before or after receipts yield identical results.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use super::{GroupId, MAX_PEERS, PeerId, RunId};

/// Maximum retained distinct receipts in one in-memory [`WorkLedger`].
pub const MAX_LEDGER_RECEIPTS: usize = 8192;
/// Maximum retained distinct attestations in one in-memory [`WorkLedger`].
pub const MAX_LEDGER_ATTESTATIONS: usize = 16384;

/// Reducer-signed record of post-SENTINEL accepted contributions for one assigned
/// chunk range in one SPARTA round.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct WorkReceipt {
    /// Authenticated reducer identity that screened contributions and computed means.
    pub issuer: PeerId,
    /// Compatible training run identifier.
    pub run_id: RunId,
    /// Logical pipeline stage (`0` in Phase 1).
    pub stage_id: u16,
    /// Monotonic stage round number (`>= 1`).
    pub round: u64,
    /// Ephemeral AllReduce group identifier.
    pub group_id: GroupId,
    /// Inclusive start of the reducer's assigned global chunk range.
    pub chunk_start: u32,
    /// Exclusive end of the reducer's assigned global chunk range.
    pub chunk_end: u32,
    /// Number of chunks in `[chunk_start, chunk_end)` that produced a valid non-zero mean.
    pub accepted_chunks: u32,
    /// Number of remote sender contributions rejected by reducer-side SENTINEL.
    pub rejected_senders: u32,
    /// Canonical sorted `(PeerId, weight)` entries for positive-weight contributors
    /// whose contributions passed SENTINEL and were accumulated into at least one mean.
    pub contributors: Vec<(PeerId, u64)>,
}

/// Unique key identifying one reducer's receipt for one chunk range in one round.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct ReceiptKey {
    /// Reducer that issued the receipt.
    pub issuer: PeerId,
    /// Compatible run.
    pub run_id: RunId,
    /// Logical stage.
    pub stage_id: u16,
    /// Round number.
    pub round: u64,
    /// Ephemeral group identifier.
    pub group_id: GroupId,
    /// Inclusive start of assigned chunk range.
    pub chunk_start: u32,
    /// Exclusive end of assigned chunk range.
    pub chunk_end: u32,
}

impl WorkReceipt {
    /// Canonical deduplication key for this receipt.
    pub fn key(&self) -> ReceiptKey {
        ReceiptKey {
            issuer: self.issuer,
            run_id: self.run_id,
            stage_id: self.stage_id,
            round: self.round,
            group_id: self.group_id,
            chunk_start: self.chunk_start,
            chunk_end: self.chunk_end,
        }
    }

    /// Structural and numerical validity check (does not require I/O).
    pub fn is_valid(&self) -> bool {
        if self.round == 0 || self.chunk_start >= self.chunk_end {
            return false;
        }
        let span = self.chunk_end - self.chunk_start;
        if self.accepted_chunks == 0 || self.accepted_chunks > span {
            return false;
        }
        if self.contributors.is_empty() || self.contributors.len() > MAX_PEERS {
            return false;
        }
        let mut prev: Option<PeerId> = None;
        let mut total = 0u128;
        for &(peer, weight) in &self.contributors {
            if weight == 0 {
                return false;
            }
            if prev.is_some_and(|p| p >= peer) {
                return false;
            }
            let Some(next) = total.checked_add(u128::from(weight)) else {
                return false;
            };
            total = next;
            prev = Some(peer);
        }
        true
    }

    /// Sum of accepted contributor weights in this receipt.
    pub fn weight_sum(&self) -> u128 {
        self.contributors
            .iter()
            .fold(0u128, |acc, &(_, w)| acc.saturating_add(u128::from(w)))
    }
}

/// Receiver-signed co-attestation emitted after receiver-side SENTINEL accepts
/// a remote reducer's returned mean(s) for one round.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ReceiptAttestation {
    /// Authenticated receiver identity issuing the attestation.
    pub attester: PeerId,
    /// Reducer identity whose returned chunk mean(s) passed receiver-side SENTINEL.
    pub reducer: PeerId,
    /// Compatible training run identifier.
    pub run_id: RunId,
    /// Logical pipeline stage (`0` in Phase 1).
    pub stage_id: u16,
    /// Monotonic stage round number (`>= 1`).
    pub round: u64,
    /// Ephemeral AllReduce group identifier.
    pub group_id: GroupId,
    /// Number of returned chunks from `reducer` accepted by receiver-side SENTINEL.
    pub accepted_chunks: u32,
    /// Maximum `Evidence::weight_sum` observed across accepted chunks from `reducer`.
    pub max_weight_sum: u128,
}

/// Unique key identifying one receiver's attestation of one reducer in one round.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct AttestationKey {
    /// Receiver issuing the attestation.
    pub attester: PeerId,
    /// Reducer being attested.
    pub reducer: PeerId,
    /// Compatible run.
    pub run_id: RunId,
    /// Logical stage.
    pub stage_id: u16,
    /// Round number.
    pub round: u64,
    /// Ephemeral group identifier.
    pub group_id: GroupId,
}

impl ReceiptAttestation {
    /// Canonical deduplication key for this attestation.
    pub fn key(&self) -> AttestationKey {
        AttestationKey {
            attester: self.attester,
            reducer: self.reducer,
            run_id: self.run_id,
            stage_id: self.stage_id,
            round: self.round,
            group_id: self.group_id,
        }
    }

    /// Structural validity check; a reducer cannot self-attest.
    pub fn is_valid(&self) -> bool {
        self.attester != self.reducer
            && self.round > 0
            && self.accepted_chunks > 0
            && self.max_weight_sum > 0
    }
}

/// Aggregated post-SENTINEL contribution metrics for a single peer.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct PeerLedgerStats {
    /// Tokens from receipts issued by a non-banned reducer AND corroborated by
    /// at least one non-banned independent receiver attestation.
    pub attested_tokens: u128,
    /// Tokens from receipts issued by a non-banned reducer that do not yet have
    /// an independent receiver attestation.
    pub unattested_tokens: u128,
    /// Distinct `(run_id, stage_id, round, group_id)` rounds with attested credit.
    pub attested_rounds: u64,
    /// Total attested chunk-contributions credited to this peer.
    pub attested_chunks: u64,
    /// Total attested chunks this peer served as reducer.
    pub reduced_chunks: u64,
}

/// Order-independent G-Set CRDT storing post-SENTINEL receipts and attestations.
///
/// Querying via [`WorkLedger::snapshot`] filters out banned issuers and attesters
/// lazily, so receipts, attestations, and ban votes commute in any delivery order.
#[derive(Clone, Debug, Default)]
pub struct WorkLedger {
    receipts: BTreeMap<ReceiptKey, WorkReceipt>,
    attestations: BTreeMap<AttestationKey, ReceiptAttestation>,
}

impl WorkLedger {
    /// Creates an empty ledger.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of retained valid receipts.
    pub fn receipt_count(&self) -> usize {
        self.receipts.len()
    }

    /// Number of retained valid attestations.
    pub fn attestation_count(&self) -> usize {
        self.attestations.len()
    }

    /// Records a valid [`WorkReceipt`], returning `true` iff newly inserted.
    pub fn observe_receipt(&mut self, receipt: WorkReceipt) -> bool {
        if !receipt.is_valid() {
            return false;
        }
        let key = receipt.key();
        if self.receipts.contains_key(&key) {
            return false;
        }
        if self.receipts.len() >= MAX_LEDGER_RECEIPTS {
            return false;
        }
        self.receipts.insert(key, receipt);
        true
    }

    /// Records a valid [`ReceiptAttestation`], returning `true` iff newly inserted.
    pub fn observe_attestation(&mut self, attestation: ReceiptAttestation) -> bool {
        if !attestation.is_valid() {
            return false;
        }
        let key = attestation.key();
        if self.attestations.contains_key(&key) {
            return false;
        }
        if self.attestations.len() >= MAX_LEDGER_ATTESTATIONS {
            return false;
        }
        self.attestations.insert(key, attestation);
        true
    }

    /// Computes a deterministic per-peer credit snapshot, ignoring receipts or
    /// attestations authored by peers for which `is_banned(peer)` returns `true`.
    ///
    /// To prevent double-counting when one round is split across multiple reducers,
    /// each contributor's token weight for `(run_id, stage_id, round, group_id)` is
    /// credited once per round (using the minimum corroborated weight if multiple
    /// reducers disagree, or exact weight when they agree), while chunk counts
    /// accumulate across every attested chunk range.
    pub fn snapshot(
        &self,
        is_banned: impl Fn(&PeerId) -> bool,
    ) -> BTreeMap<PeerId, PeerLedgerStats> {
        // Index valid non-banned attestations by (run, stage, round, group, reducer).
        let mut att_by_reducer: BTreeMap<
            (RunId, u16, u64, GroupId, PeerId),
            Vec<&ReceiptAttestation>,
        > = BTreeMap::new();
        for att in self.attestations.values() {
            if is_banned(&att.attester) || is_banned(&att.reducer) {
                continue;
            }
            att_by_reducer
                .entry((
                    att.run_id,
                    att.stage_id,
                    att.round,
                    att.group_id,
                    att.reducer,
                ))
                .or_default()
                .push(att);
        }

        let mut out: BTreeMap<PeerId, PeerLedgerStats> = BTreeMap::new();
        // Track per-(peer, run, stage, round, group) credited weights so multiple
        // reducers in the same round do not multiply a peer's round token weight.
        let mut attested_round_weight: BTreeMap<(PeerId, RunId, u16, u64, GroupId), u64> =
            BTreeMap::new();
        let mut unattested_round_weight: BTreeMap<(PeerId, RunId, u16, u64, GroupId), u64> =
            BTreeMap::new();
        let mut attested_rounds: BTreeMap<PeerId, BTreeSet<(RunId, u16, u64, GroupId)>> =
            BTreeMap::new();

        for receipt in self.receipts.values() {
            if is_banned(&receipt.issuer) {
                continue;
            }
            let rkey = (
                receipt.run_id,
                receipt.stage_id,
                receipt.round,
                receipt.group_id,
                receipt.issuer,
            );
            let receipt_sum = receipt.weight_sum();
            let attested = att_by_reducer.get(&rkey).is_some_and(|list| {
                list.iter()
                    .any(|att| att.attester != receipt.issuer && att.max_weight_sum >= receipt_sum)
            });

            if attested {
                out.entry(receipt.issuer).or_default().reduced_chunks = out
                    .entry(receipt.issuer)
                    .or_default()
                    .reduced_chunks
                    .saturating_add(u64::from(receipt.accepted_chunks));
            }

            for &(peer, weight) in &receipt.contributors {
                if is_banned(&peer) {
                    continue;
                }
                let round_id = (
                    receipt.run_id,
                    receipt.stage_id,
                    receipt.round,
                    receipt.group_id,
                );
                let pkey = (
                    peer,
                    receipt.run_id,
                    receipt.stage_id,
                    receipt.round,
                    receipt.group_id,
                );
                if attested {
                    attested_round_weight
                        .entry(pkey)
                        .and_modify(|w| *w = (*w).min(weight))
                        .or_insert(weight);
                    attested_rounds.entry(peer).or_default().insert(round_id);
                    let entry = out.entry(peer).or_default();
                    entry.attested_chunks = entry
                        .attested_chunks
                        .saturating_add(u64::from(receipt.accepted_chunks));
                } else {
                    unattested_round_weight
                        .entry(pkey)
                        .and_modify(|w| *w = (*w).min(weight))
                        .or_insert(weight);
                }
            }
        }

        for ((peer, run, stage, round, group), weight) in &attested_round_weight {
            let entry = out.entry(*peer).or_default();
            entry.attested_tokens = entry.attested_tokens.saturating_add(u128::from(*weight));
            unattested_round_weight.remove(&(*peer, *run, *stage, *round, *group));
        }
        for ((peer, ..), weight) in unattested_round_weight {
            let entry = out.entry(peer).or_default();
            entry.unattested_tokens = entry.unattested_tokens.saturating_add(u128::from(weight));
        }
        for (peer, rounds) in attested_rounds {
            out.entry(peer).or_default().attested_rounds = rounds.len() as u64;
        }
        out
    }

    /// Returns the aggregated stats for a single `peer`.
    pub fn peer_stats(
        &self,
        peer: &PeerId,
        is_banned: impl Fn(&PeerId) -> bool,
    ) -> PeerLedgerStats {
        self.snapshot(is_banned)
            .get(peer)
            .copied()
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn peer(n: u8) -> PeerId {
        [n; 32]
    }

    fn sample_receipt(
        issuer: u8,
        round: u64,
        start: u32,
        end: u32,
        contribs: &[(u8, u64)],
    ) -> WorkReceipt {
        let mut contributors: Vec<(PeerId, u64)> =
            contribs.iter().map(|&(p, w)| (peer(p), w)).collect();
        contributors.sort_by_key(|(p, _)| *p);
        WorkReceipt {
            issuer: peer(issuer),
            run_id: [7; 32],
            stage_id: 0,
            round,
            group_id: [round as u8; 16],
            chunk_start: start,
            chunk_end: end,
            accepted_chunks: end - start,
            rejected_senders: 0,
            contributors,
        }
    }

    fn sample_att(
        attester: u8,
        reducer: u8,
        round: u64,
        chunks: u32,
        weight_sum: u128,
    ) -> ReceiptAttestation {
        ReceiptAttestation {
            attester: peer(attester),
            reducer: peer(reducer),
            run_id: [7; 32],
            stage_id: 0,
            round,
            group_id: [round as u8; 16],
            accepted_chunks: chunks,
            max_weight_sum: weight_sum,
        }
    }

    #[test]
    fn ledger_is_order_independent_and_deduplicates_multi_reducer_rounds() {
        let r1 = sample_receipt(1, 1, 0, 2, &[(1, 10), (2, 20), (3, 30)]);
        let r2 = sample_receipt(2, 1, 2, 4, &[(1, 10), (2, 20), (3, 30)]);
        let a1 = sample_att(3, 1, 1, 2, 60);
        let a2 = sample_att(3, 2, 1, 2, 60);

        enum Ev {
            R(WorkReceipt),
            A(ReceiptAttestation),
        }
        let events = [Ev::R(r1), Ev::R(r2), Ev::A(a1), Ev::A(a2)];

        fn gen_perms(arr: &mut [usize; 4], k: usize, out: &mut Vec<[usize; 4]>) {
            if k == 4 {
                out.push(*arr);
                return;
            }
            for i in k..4 {
                arr.swap(k, i);
                gen_perms(arr, k + 1, out);
                arr.swap(k, i);
            }
        }
        let mut perms = vec![];
        gen_perms(&mut [0, 1, 2, 3], 0, &mut perms);
        assert_eq!(perms.len(), 24);

        let mut expected = None;
        for perm in perms {
            let mut ledger = WorkLedger::new();
            for idx in perm {
                match &events[idx] {
                    Ev::R(r) => {
                        ledger.observe_receipt(r.clone());
                        // Idempotent duplicate
                        assert!(!ledger.observe_receipt(r.clone()));
                    }
                    Ev::A(a) => {
                        ledger.observe_attestation(a.clone());
                        assert!(!ledger.observe_attestation(a.clone()));
                    }
                }
            }
            let snap = ledger.snapshot(|_| false);
            assert_eq!(snap[&peer(1)].attested_tokens, 10);
            assert_eq!(snap[&peer(2)].attested_tokens, 20);
            assert_eq!(snap[&peer(3)].attested_tokens, 30);
            assert_eq!(snap[&peer(1)].attested_rounds, 1);
            assert_eq!(snap[&peer(1)].attested_chunks, 4);
            assert_eq!(snap[&peer(1)].reduced_chunks, 2);
            assert_eq!(snap[&peer(2)].reduced_chunks, 2);
            if let Some(ref prev) = expected {
                assert_eq!(&snap, prev);
            } else {
                expected = Some(snap);
            }
        }
    }

    #[test]
    fn ledger_rejects_self_attestation_and_excludes_banned_issuers() {
        let mut ledger = WorkLedger::new();
        let bad_att = sample_att(1, 1, 1, 2, 50);
        assert!(!bad_att.is_valid());
        assert!(!ledger.observe_attestation(bad_att));

        let r = sample_receipt(1, 1, 0, 2, &[(1, 100), (2, 25)]);
        assert!(ledger.observe_receipt(r));
        // Without attestation, credits are strictly unattested.
        let before = ledger.snapshot(|_| false);
        assert_eq!(before[&peer(1)].attested_tokens, 0);
        assert_eq!(before[&peer(1)].unattested_tokens, 100);

        // Once Peer 2 attests, both get attested tokens.
        assert!(ledger.observe_attestation(sample_att(2, 1, 1, 2, 125)));
        let attested = ledger.snapshot(|_| false);
        assert_eq!(attested[&peer(1)].attested_tokens, 100);
        assert_eq!(attested[&peer(2)].attested_tokens, 25);

        // If Peer 1 is subsequently banned, its issued receipt drops out cleanly.
        let after_ban = ledger.snapshot(|p| *p == peer(1));
        assert!(!after_ban.contains_key(&peer(1)));
        assert!(!after_ban.contains_key(&peer(2)));
    }
}
