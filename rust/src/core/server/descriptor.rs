//! Canonical SPARTA run identity, operator policy and strict public plan.

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::time::Duration;

use super::runtime::TrainingConfig;
use crate::{
    models::{
        pipeline::Pipeline,
        spec::{Digest, ModelMetadata, ModelSpec, Split},
    },
    net::protocol::{
        PeerId, RunId,
        matchmaking::RoundLimits,
        sentinel::{SentinelConfig, SentinelMode},
    },
    tch::{PARTITION_VERSION, PARTITIONS, WirePrecision},
};

/// Canonical data-shuffling policy string bound into run descriptors.
pub const DATA_POLICY: &str = "physical100:99/skip-null-empty/shuffle-v2/256/2097152";
/// Canonical training/optimizer policy string bound into `RunDescriptor`.
pub const TRAINING_POLICY: &str = "fp32/adamw-tch028/global-clip1-v1/ce-mean256-v1";
/// Maximum serialized JSON byte length of an operator-supplied [`RunPlan`].
pub const MAX_RUN_PLAN_BYTES: usize = 1 << 20;

/// Hyperparameters and wire settings shared by all participants of a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunInputs {
    /// Common deterministic SPARTA partition seed.
    pub partition_seed: u64,
    /// Sequences per optimizer step (`1..=128`).
    pub batch: u64,
    /// Tokens per sequence (`1..=max_context`).
    pub context: u64,
    /// IEEE-754 bit pattern of the positive finite FP64 learning rate.
    pub lr_bits: u64,
    /// Optimizer steps between target SPARTA synchronizations.
    pub sync_every: u64,
    /// Wire precision for SPARTA exchanges (`Fp24` or `Fp32`).
    pub wire_precision: WirePrecision,
}

impl RunInputs {
    /// Projects [`TrainingConfig`] fields into canonical [`RunInputs`].
    pub fn from_training(config: &TrainingConfig) -> Result<Self> {
        Ok(Self {
            partition_seed: config.partition_seed,
            batch: u64::try_from(config.batch).context("batch overflows u64")?,
            context: u64::try_from(config.context).context("context overflows u64")?,
            lr_bits: config.lr.to_bits(),
            sync_every: u64::try_from(config.sync_every).context("sync_every overflows u64")?,
            wire_precision: config.wire_precision,
        })
    }

    /// Validates dimensions, learning rate bits, and checked arithmetic bounds
    /// against `meta.tokens`.
    pub fn validate(&self, meta: &ModelMetadata) -> Result<()> {
        meta.tokens.validate()?;
        let max_ctx = u64::from(meta.tokens.max_context);
        ensure!(
            (1..=max_ctx).contains(&self.context),
            "context must be 1..={max_ctx}"
        );
        ensure!((1..=128).contains(&self.batch), "batch must be 1..=128");
        ensure!(
            (1..=1_000_000_000).contains(&self.sync_every),
            "invalid sync_every"
        );
        let lr = f64::from_bits(self.lr_bits);
        ensure!(lr.is_finite() && lr > 0.0, "invalid learning rate");
        let n = self
            .batch
            .checked_mul(self.context)
            .context("batch overflow")?;
        n.checked_mul(4)
            .and_then(|x| x.checked_add(1))
            .context("window overflow")?;
        n.checked_mul(self.sync_every)
            .context("sync threshold overflow")?;
        Ok(())
    }
}

mod hex32 {
    use anyhow::bail;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(val: &[u8; 32], s: S) -> Result<S::Ok, S::Error> {
        let mut out = String::with_capacity(64);
        for b in val {
            use std::fmt::Write;
            let _ = write!(&mut out, "{b:02x}");
        }
        s.serialize_str(&out)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[u8; 32], D::Error> {
        let s = String::deserialize(d)?;
        decode_hex32(&s).map_err(serde::de::Error::custom)
    }

    pub fn decode_hex32(s: &str) -> anyhow::Result<[u8; 32]> {
        if s.len() != 64 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            bail!("expected 64 lowercase hex characters");
        }
        let mut out = [0u8; 32];
        for (i, chunk) in s.as_bytes().as_chunks::<2>().0.iter().enumerate() {
            let hi = hex_nibble(chunk[0]);
            let lo = hex_nibble(chunk[1]);
            out[i] = (hi << 4) | lo;
        }
        Ok(out)
    }

    fn hex_nibble(b: u8) -> u8 {
        match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            _ => unreachable!(),
        }
    }
}

/// Decodes a 64-character lowercase hexadecimal digest string into 32 bytes.
pub fn parse_hex_digest(s: &str) -> Result<Digest> {
    hex32::decode_hex32(s)
}

/// Encodes a 32-byte digest into 64 lowercase hexadecimal characters.
pub fn format_hex_digest(d: &Digest) -> String {
    let mut out = String::with_capacity(64);
    for b in d {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// BLAKE3 domain separation for ADR 012. Domains are fixed ASCII protocol constants.
pub fn domain_hash(tag: &str, bytes: &[u8]) -> Digest {
    assert!(tag.is_ascii() && !tag.contains('\0'));
    *blake3::Hasher::new()
        .update(tag.as_bytes())
        .update(&[0])
        .update(bytes)
        .finalize()
        .as_bytes()
}

/// Public organization namespace. The invite secret never appears in the plan.
pub fn organization(invite_key: &Digest) -> Digest {
    *crate::net::derive_namespace_secret(invite_key)
        .id()
        .as_bytes()
}

/// Bootstrap rules bound to this run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum RunMode {
    /// Independently administered anchors.
    Production = 0,
    /// Two explicitly pinned recovery partners.
    Small = 1,
    /// Fixed provisional cohort without trusted anchors.
    Experimental = 2,
}

#[derive(Serialize, Deserialize)]
struct Hex(#[serde(with = "hex32")] PeerId);

mod keys {
    use super::*;
    use serde::{Deserializer, Serializer};
    pub fn serialize<S: Serializer>(v: &[PeerId], s: S) -> Result<S::Ok, S::Error> {
        s.collect_seq(v.iter().copied().map(Hex))
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<PeerId>, D::Error> {
        struct Keys;
        impl<'de> serde::de::Visitor<'de> for Keys {
            type Value = Vec<PeerId>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("at most 256 sorted public keys")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut v = Vec::new();
                while let Some(Hex(key)) = seq.next_element()? {
                    if v.len() == 256 || v.last().is_some_and(|prev| *prev >= key) {
                        return Err(serde::de::Error::custom(
                            "excessive, duplicate or unsorted keys",
                        ));
                    }
                    v.push(key)
                }
                Ok(v)
            }
        }
        d.deserialize_seq(Keys)
    }
}
// Reject oversized stage tables before allocating a caller-controlled number of entries.
fn stage_list<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(
    d: D,
) -> Result<Vec<T>, D::Error> {
    struct Stages<T>(std::marker::PhantomData<T>);
    impl<'de, T: Deserialize<'de>> serde::de::Visitor<'de> for Stages<T> {
        type Value = Vec<T>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("one through sixteen stages")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Vec<T>, A::Error> {
            use serde::de::Error;
            if seq.size_hint().is_some_and(|n| n > 16) {
                return Err(A::Error::custom("too many stages"));
            }
            let mut stages = Vec::new();
            while let Some(stage) = seq.next_element()? {
                if stages.len() >= 16 {
                    return Err(A::Error::custom("too many stages"));
                }
                stages.push(stage);
            }
            if stages.is_empty() {
                return Err(A::Error::custom("missing stages"));
            }
            Ok(stages)
        }
    }
    d.deserialize_seq(Stages(std::marker::PhantomData))
}
fn decode_layouts<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<Digest>, D::Error> {
    Ok(stage_list::<_, Hex>(d)?.into_iter().map(|h| h.0).collect())
}
mod pins {
    use super::*;
    use serde::{Deserializer, Serializer};
    pub fn serialize<S: Serializer>(v: &Option<[PeerId; 2]>, s: S) -> Result<S::Ok, S::Error> {
        v.map(|pair| pair.map(Hex)).serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<[PeerId; 2]>, D::Error> {
        Ok(Option::<[Hex; 2]>::deserialize(d)?.map(|p| p.map(|h| h.0)))
    }
}

/// Stage position in the policy vector is its zero-based stage ID.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StagePolicy {
    /// Sorted distinct anchors, Small seeds, or experimental cohort.
    #[serde(with = "keys")]
    pub seed_keys: Vec<PeerId>,
    /// Required only for Small, including a learner in the one-seed case.
    #[serde(default, with = "pins")]
    pub small_pins: Option<[PeerId; 2]>,
}

/// Immutable policy. Transport dimensions live in the standard round limits.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunPolicy {
    /// Bootstrap mode for all stages.
    pub mode: RunMode,
    /// Pinned operator Ed25519 key.
    #[serde(with = "hex32")]
    pub operator_key: PeerId,
    /// UTC origin of epoch zero.
    pub genesis_unix_ms: u64,
    /// Duration of a score hour.
    pub score_period_ms: u64,
    /// Trusted UTC error bound.
    pub clock_error_ms: u32,
    /// One entry for each stage in ascending order.
    #[serde(deserialize_with = "stage_list")]
    pub stages: Vec<StagePolicy>,
    /// Chunk size, group bound and deadlines.
    pub limits: RoundLimits,
    /// Validated anomaly detector settings, including the ban quorum.
    pub sentinel: SentinelConfig,
    /// Number of independent qualified votes for row quarantine, or zero.
    pub quarantine_quorum: u8,
}

impl RunPolicy {
    /// Creates a policy with standard score timing and default SENTINEL thresholds.
    pub fn new(
        mode: RunMode,
        operator_key: PeerId,
        genesis_unix_ms: u64,
        stages: Vec<StagePolicy>,
        timeout: Duration,
    ) -> Result<Self> {
        let policy = Self {
            mode,
            operator_key,
            genesis_unix_ms,
            score_period_ms: 3_600_000,
            clock_error_ms: 2_000,
            stages,
            limits: RoundLimits::new(timeout)?,
            sentinel: SentinelConfig::default(),
            quarantine_quorum: 0,
        };
        policy.validate()?;
        Ok(policy)
    }

    /// Checks all configuration before hashing it or allocating stage state.
    pub fn validate(&self) -> Result<()> {
        ensure!((1..=16).contains(&self.stages.len()), "invalid stage count");
        ensure!(
            self.score_period_ms == 3_600_000 && self.clock_error_ms == 2000,
            "nonstandard policy clock"
        );
        iroh::PublicKey::from_bytes(&self.operator_key).context("invalid operator key")?;
        self.sentinel.validate()?;
        self.ban_quorum()?;
        ensure!(
            matches!(self.quarantine_quorum, 0 | 2..=16),
            "invalid quorum"
        );
        ensure!(
            (1000..=86_400_000).contains(&self.limits.round_ms)
                && (1000..=86_400_000).contains(&self.limits.sender_ms)
                && self.limits == RoundLimits::new(Duration::from_millis(self.limits.round_ms))?,
            "nonstandard limits"
        );
        for stage in &self.stages {
            let keys = &stage.seed_keys;
            ensure!(
                keys.len() <= 256 && keys.windows(2).all(|p| p[0] < p[1]),
                "invalid seed ordering or count"
            );
            match (self.mode, stage.small_pins) {
                (RunMode::Production, None) => {
                    ensure!(keys.len() >= 3, "production needs at least three anchors")
                }
                (RunMode::Small, Some([a, b])) => ensure!(
                    a < b && !keys.is_empty() && keys.iter().all(|k| *k == a || *k == b),
                    "Small requires two pins and one or both as seeds"
                ),
                (RunMode::Experimental, None) => ensure!(
                    keys.len() >= 2,
                    "experimental cohort needs at least two members"
                ),
                _ => anyhow::bail!("invalid pins for mode"),
            }
        }
        Ok(())
    }

    /// Returns the validated fixed-width ban quorum of the SENTINEL configuration.
    pub fn ban_quorum(&self) -> Result<u16> {
        ensure!(
            matches!(self.sentinel.ban_quorum, 0 | 2..=256),
            "invalid ban quorum"
        );
        Ok(self.sentinel.ban_quorum)
    }

    /// Canonical policy 1 body, independent of JSON and host layout.
    pub fn canonical_bytes(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let mut b = vec![1, self.mode as u8];
        b.extend(self.operator_key);
        b.extend(self.genesis_unix_ms.to_le_bytes());
        b.extend(self.score_period_ms.to_le_bytes());
        b.extend(self.clock_error_ms.to_le_bytes());
        b.extend((self.stages.len() as u16).to_le_bytes());
        for (stage, s) in self.stages.iter().enumerate() {
            b.extend((stage as u16).to_le_bytes());
            b.extend((s.seed_keys.len() as u32).to_le_bytes());
            for key in &s.seed_keys {
                b.extend(key);
            }
            if let Some([a, c]) = s.small_pins {
                b.extend(2u32.to_le_bytes());
                b.extend(a);
                b.extend(c);
            }
        }
        let l = self.limits;
        b.extend(l.chunk_elems.to_le_bytes());
        b.extend(l.max_members.to_le_bytes());
        b.extend(l.sender_ms.to_le_bytes());
        b.extend(l.round_ms.to_le_bytes());
        let s = self.sentinel;
        b.push(match s.mode {
            SentinelMode::Off => 0,
            SentinelMode::Monitor => 1,
            SentinelMode::Enforce => 2,
        });
        b.extend(s.ema_alpha.to_bits().to_le_bytes());
        b.extend(u16::try_from(s.window_size)?.to_le_bytes());
        b.extend(u16::try_from(s.min_warmup)?.to_le_bytes());
        for x in [
            s.iqr_k,
            s.min_rel_l2_floor,
            s.min_abs_delta_floor,
            s.hard_rel_l2,
            s.hard_cosine_dist,
            s.hard_max_delta,
        ] {
            b.extend(x.to_bits().to_le_bytes());
        }
        b.extend(s.strikes_to_accuse.to_le_bytes());
        b.extend(self.ban_quorum()?.to_le_bytes());
        b.push(self.quarantine_quorum);
        Ok(b)
    }

    /// Commitment used by every view, checkpoint and run ID.
    pub fn digest(&self) -> Result<Digest> {
        Ok(domain_hash("policy3", &self.canonical_bytes()?))
    }
}

/// Canonical outer framing, including all single-stage and multi-stage layouts.
pub struct RunDescriptor<'a> {
    /// Canonical training inputs.
    pub inputs_digest: Digest,
    /// Model metadata.
    pub model_digest: Digest,
    /// Compiled pipeline.
    pub pipeline_digest: Digest,
    /// Position is the contiguous zero-based stage number.
    pub layouts: &'a [Digest],
    /// Public namespace ID.
    pub org: Digest,
    /// Independent run nonce.
    pub incarnation: Digest,
    /// Immutable policy commitment.
    pub policy_digest: Digest,
}

impl RunDescriptor<'_> {
    /// Computes the sole SPARTA run identity.
    pub fn run_id(&self) -> Result<RunId> {
        ensure!(
            (1..=16).contains(&self.layouts.len()),
            "invalid stage count"
        );
        let mut b = Vec::new();
        b.extend(self.inputs_digest);
        b.extend(self.model_digest);
        b.extend(self.pipeline_digest);
        b.extend((self.layouts.len() as u16).to_le_bytes());
        for (i, layout) in self.layouts.iter().enumerate() {
            b.extend((i as u16).to_le_bytes());
            b.extend(layout);
        }
        b.extend(self.org);
        b.extend(self.incarnation);
        let alpn = crate::net::SPARTA_ALPN;
        b.extend((alpn.len() as u32).to_le_bytes());
        b.extend(alpn);
        b.extend(self.policy_digest);
        Ok(domain_hash("agora-run-v4", &b))
    }
}

/// Private creator parameters. Only the derived namespace ID is exported.
#[derive(Clone, Serialize, Deserialize)]
pub struct RunSetup {
    /// Shared group secret.
    pub invite_key: Digest,
    /// Fresh independent run nonce.
    pub incarnation: Digest,
    /// Operator policy.
    pub policy: RunPolicy,
    // These keys are only present at initial offline provisioning. Neither a public plan
    // nor the private supervisor pipe may distribute other trainers' signing keys.
    #[serde(skip)]
    pub(crate) initial_signers: Option<std::sync::Arc<std::sync::Mutex<Option<InitialSigners>>>>,
}

pub(crate) struct InitialSigners {
    pub operator: iroh::SecretKey,
    pub cohort: Vec<iroh::SecretKey>,
}

impl RunSetup {
    /// Creates a fresh two-member experimental namespace for isolated tests and local runs.
    /// Use an explicit policy with provisioned public keys for durable deployments.
    pub fn experimental(
        split: &Split,
        timeout: Duration,
        sentinel: SentinelConfig,
    ) -> Result<Self> {
        Self::experimental_cohort(split, timeout, sentinel, 2)
    }

    /// Allocates independent signing identities for a new experimental run.
    pub fn experimental_cohort(
        split: &Split,
        timeout: Duration,
        sentinel: SentinelConfig,
        size: usize,
    ) -> Result<Self> {
        ensure!((2..=256).contains(&size), "invalid cohort size");
        let stages = match split {
            Split::Balanced { stages } => usize::from(*stages),
            Split::Cuts(c) => c.len() + 1,
        };
        ensure!((1..=16).contains(&stages), "invalid stage count");
        let operator = iroh::SecretKey::generate();
        let mut cohort: Vec<_> = (0..size).map(|_| iroh::SecretKey::generate()).collect();
        cohort.sort_by_key(|k| *k.public().as_bytes());
        let keys = cohort.iter().map(|k| *k.public().as_bytes()).collect();
        let genesis = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_millis();
        let mut policy = RunPolicy::new(
            RunMode::Experimental,
            *operator.public().as_bytes(),
            genesis.try_into()?,
            vec![
                StagePolicy {
                    seed_keys: keys,
                    small_pins: None
                };
                stages
            ],
            timeout,
        )?;
        policy.sentinel = sentinel;
        policy.validate()?;
        let mut setup = Self::new(policy);
        setup.initial_signers = Some(std::sync::Arc::new(std::sync::Mutex::new(Some(
            InitialSigners { operator, cohort },
        ))));
        Ok(setup)
    }

    /// Group creator's private invite before discovery.
    pub fn invite(&self) -> crate::net::Invite {
        crate::net::Invite {
            key: self.invite_key,
            seeds: Vec::new(),
        }
    }

    /// Starts a new namespace and incarnation with an explicitly supplied policy.
    pub fn new(policy: RunPolicy) -> Self {
        Self {
            initial_signers: None,
            invite_key: iroh::SecretKey::generate().to_bytes(),
            incarnation: iroh::SecretKey::generate().to_bytes(),
            policy,
        }
    }

    /// Reconstitutes creator parameters from a public plan and a separately provisioned secret.
    pub fn from_plan(plan: &RunPlan, invite_key: Digest) -> Result<Self> {
        plan.verify_invite(&invite_key)?;
        Ok(Self {
            initial_signers: None,
            invite_key,
            incarnation: plan.incarnation,
            policy: plan.policy.clone(),
        })
    }
}

/// Strict public compatibility plan. Carries neither private keys nor local paths.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunPlan {
    /// Canonical run compatibility digest.
    #[serde(with = "hex32")]
    pub run_id: RunId,
    /// Public organization namespace ID.
    #[serde(with = "hex32")]
    pub org: Digest,
    /// Independent public run nonce.
    #[serde(with = "hex32")]
    pub incarnation: Digest,
    /// Exact application protocol.
    pub alpn: String,
    /// Pipeline split.
    pub split: Split,
    /// Training, corpus and checkpoint input digest.
    #[serde(with = "hex32")]
    pub inputs_digest: Digest,
    /// Stage-ordered layout commitments, recomputed independently for every participant.
    #[serde(
        serialize_with = "keys::serialize",
        deserialize_with = "decode_layouts"
    )]
    pub layouts: Vec<Digest>,
    /// Model metadata commitment.
    #[serde(with = "hex32")]
    pub metadata_digest: Digest,
    /// Compiled pipeline commitment.
    #[serde(with = "hex32")]
    pub pipeline_digest: Digest,
    /// BLAKE3 of the verified corpus.
    #[serde(with = "hex32")]
    pub corpus_id: Digest,
    /// Whole-file SHA-256 of the initial full checkpoint.
    #[serde(with = "hex32")]
    pub initial_weights_sha256: Digest,
    /// Training hyperparameters.
    pub inputs: RunInputs,
    /// Fixed rules and limits.
    pub policy: RunPolicy,
    /// Commitment checked independently against the decoded policy.
    #[serde(with = "hex32")]
    pub policy_digest: Digest,
}

impl RunPlan {
    fn check_schema(&self) -> Result<()> {
        ensure!(
            self.alpn.as_bytes() == crate::net::SPARTA_ALPN,
            "incompatible SPARTA ALPN"
        );
        ensure!(
            self.policy.digest()? == self.policy_digest,
            "policy digest mismatch"
        );
        ensure!(
            self.inputs_digest
                == digest_from_inputs(&self.inputs, self.corpus_id, self.initial_weights_sha256),
            "run inputs digest mismatch"
        );
        let stages = match &self.split {
            Split::Balanced { stages } => *stages as usize,
            Split::Cuts(c) => c.len() + 1,
        };
        ensure!(
            self.layouts.len() == stages && self.run_id == self.recompute(&self.layouts)?,
            "run plan layout or run_id mismatch"
        );
        Ok(())
    }

    /// Rejects an invite for any other organization before network admission.
    pub fn verify_invite(&self, key: &Digest) -> Result<()> {
        ensure!(
            self.org == organization(key),
            "invite namespace does not match run plan"
        );
        Ok(())
    }

    /// Serializes a bounded public plan.
    pub fn to_json_bytes(&self) -> Result<Vec<u8>> {
        self.check_schema()?;
        let bytes = serde_json::to_vec_pretty(self)?;
        ensure!(bytes.len() <= MAX_RUN_PLAN_BYTES, "run plan exceeds 1 MiB");
        Ok(bytes)
    }

    /// Decodes strict JSON with a one MiB input cap.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            !bytes.is_empty() && bytes.len() <= MAX_RUN_PLAN_BYTES,
            "run plan JSON size out of bounds"
        );
        let plan: Self = serde_json::from_slice(bytes).context("parsing RunPlan JSON")?;
        plan.check_schema()?;
        Ok(plan)
    }

    fn recompute(&self, layouts: &[Digest]) -> Result<RunId> {
        ensure!(
            self.policy.stages.len() == layouts.len(),
            "stage count mismatch"
        );
        RunDescriptor {
            inputs_digest: self.inputs_digest,
            model_digest: self.metadata_digest,
            pipeline_digest: self.pipeline_digest,
            layouts,
            org: self.org,
            incarnation: self.incarnation,
            policy_digest: self.policy_digest,
        }
        .run_id()
    }
}

/// Verified public plan and its locally compiled stage layouts.
#[derive(Clone, Debug)]
pub struct RunIdentity {
    /// Verified plan.
    pub plan: RunPlan,
    /// Compiled pipeline.
    pub pipeline: Pipeline,
    /// SPARTA partition fingerprints.
    pub layouts: Vec<Digest>,
}

/// Canonical training hyperparameters, data and initial weight commitment.
pub fn digest_from_inputs(inputs: &RunInputs, corpus: Digest, weights: Digest) -> Digest {
    let mut b = Vec::new();
    for s in [DATA_POLICY, TRAINING_POLICY] {
        b.extend((s.len() as u32).to_le_bytes());
        b.extend(s.as_bytes());
    }
    b.extend(corpus);
    b.extend(weights);
    b.extend(PARTITION_VERSION.to_le_bytes());
    for n in [
        PARTITIONS as u64,
        inputs.partition_seed,
        inputs.batch,
        inputs.context,
        inputs.lr_bits,
        inputs.sync_every,
    ] {
        b.extend(n.to_le_bytes());
    }
    b.extend([
        1,
        match inputs.wire_precision {
            WirePrecision::Fp24 => 0,
            WirePrecision::Fp32 => 1,
        },
    ]);
    domain_hash("run-inputs3", &b)
}

/// Compiles an identity for a new run from verified local inputs and creator parameters.
pub fn build_run_identity<M: ModelSpec>(
    model: &M,
    split: &Split,
    inputs: RunInputs,
    corpus_id: Digest,
    initial_weights_sha256: Digest,
    setup: &RunSetup,
) -> Result<RunIdentity> {
    let meta = model.metadata()?;
    inputs.validate(&meta)?;
    let pipeline = model.pipeline(split)?;
    let layouts = pipeline.stage_layouts(inputs.partition_seed)?;
    let mut plan = RunPlan {
        run_id: [0; 32],
        org: organization(&setup.invite_key),
        incarnation: setup.incarnation,
        alpn: std::str::from_utf8(crate::net::SPARTA_ALPN)?.into(),
        split: split.clone(),
        layouts: layouts.clone(),
        inputs_digest: digest_from_inputs(&inputs, corpus_id, initial_weights_sha256),
        metadata_digest: meta.digest(),
        pipeline_digest: pipeline.digest(),
        corpus_id,
        initial_weights_sha256,
        inputs,
        policy: setup.policy.clone(),
        policy_digest: setup.policy.digest()?,
    };
    plan.run_id = plan.recompute(&layouts)?;
    Ok(RunIdentity {
        plan,
        pipeline,
        layouts,
    })
}

/// Rebuilds the pipeline and layouts, then verifies every public commitment.
pub fn verify_plan<M: ModelSpec>(model: &M, plan: RunPlan) -> Result<RunIdentity> {
    plan.check_schema()?;
    let meta = model.metadata()?;
    plan.inputs.validate(&meta)?;
    ensure!(
        plan.metadata_digest == meta.digest(),
        "run plan metadata_digest mismatch against local model"
    );
    let pipeline = model.pipeline(&plan.split)?;
    ensure!(
        plan.pipeline_digest == pipeline.digest(),
        "run plan pipeline_digest mismatch against compiled split"
    );
    let layouts = pipeline.stage_layouts(plan.inputs.partition_seed)?;
    ensure!(
        plan.layouts == layouts && plan.run_id == plan.recompute(&layouts)?,
        "run plan run_id mismatch"
    );
    Ok(RunIdentity {
        plan,
        pipeline,
        layouts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::olmicro::Olmicro;

    /// Scenario: Frame the two opaque layouts and invite bytes of the section 3.1 fixture.
    /// Guarantees: The public namespace and outer digest match both published golden values.
    #[test]
    fn canonical_framing_golden() -> Result<()> {
        let org = organization(&std::array::from_fn(|i| i as u8));
        assert_eq!(
            format_hex_digest(&org),
            "98f472949f53de5c30f3cff186ffe3c13b6f5c598e79dfdb1c4b858088d2305e"
        );
        assert_eq!(crate::net::SPARTA_ALPN, b"agora/sparta/3");
        let mut d = RunDescriptor {
            inputs_digest: [1; 32],
            model_digest: [2; 32],
            pipeline_digest: [3; 32],
            layouts: &[[4; 32], [5; 32]],
            org,
            incarnation: [6; 32],
            policy_digest: [7; 32],
        };
        assert_eq!(
            format_hex_digest(&d.run_id()?),
            "9f0b4bb46233e063e1a7dc55dec60b2f8bceefd731d8e4781357d478cfe45d08"
        );
        d.layouts = &[];
        assert!(d.run_id().is_err());
        d.layouts = &[[1; 32]; 17];
        assert!(d.run_id().is_err());
        Ok(())
    }

    fn fixture(split: &Split) -> Result<(RunSetup, RunIdentity)> {
        let setup = RunSetup::experimental(split, Duration::from_secs(600), Default::default())?;
        let inputs = RunInputs {
            partition_seed: 1337,
            batch: 1,
            context: 64,
            lr_bits: 0.0001f64.to_bits(),
            sync_every: 20,
            wire_precision: WirePrecision::Fp24,
        };
        let id = build_run_identity(
            &Olmicro,
            split,
            inputs,
            [9; 32],
            Olmicro.metadata()?.base_weights_sha256,
            &setup,
        )?;
        Ok((setup, id))
    }

    /// Scenario: Single and multi-stage participants independently verify an imported plan.
    /// Guarantees: Mutating the invite, policy, weights, nonce, layout inputs or model closes admission.
    #[test]
    fn participants_recompute_every_binding() -> Result<()> {
        for split in [
            Split::Balanced { stages: 1 },
            Split::Balanced { stages: 2 },
            Split::Cuts(vec![5]),
        ] {
            let (setup, id) = fixture(&split)?;
            let plan = RunPlan::from_json_bytes(&id.plan.to_json_bytes()?)?;
            plan.verify_invite(&setup.invite_key)?;
            assert!(plan.verify_invite(&[0; 32]).is_err());
            assert_eq!(verify_plan(&Olmicro, plan.clone())?.layouts, id.layouts);
            for i in 0..13 {
                let mut bad = plan.clone();
                match i {
                    0 => bad.org[0] ^= 1,
                    1 => bad.incarnation[1] ^= 1,
                    2 => bad.inputs.partition_seed ^= 1,
                    3 => bad.initial_weights_sha256[2] ^= 1,
                    4 => bad.corpus_id[1] ^= 1,
                    5 => bad.metadata_digest[0] ^= 1,
                    6 => bad.pipeline_digest[1] ^= 1,
                    7 => bad.alpn.push('x'),
                    8 => bad.policy.limits.sender_ms = 1,
                    9 => bad.policy_digest[1] ^= 1,
                    10 => bad.layouts[0][0] ^= 1,
                    11 => bad.inputs_digest[1] ^= 1,
                    _ => {
                        bad.policy.sentinel.ema_alpha = 0.2;
                        bad.policy_digest = bad.policy.digest()?;
                    }
                }
                assert!(verify_plan(&Olmicro, bad).is_err(), "accepted mutation {i}");
            }
            let mut alt = plan.initial_weights_sha256;
            alt[0] ^= 1;
            let other =
                build_run_identity(&Olmicro, &split, plan.inputs, plan.corpus_id, alt, &setup)?;
            assert_ne!(other.plan.run_id, plan.run_id);
            assert_eq!(other.layouts, id.layouts);
        }
        Ok(())
    }

    /// Scenario: Audit the public schema and inject oversized, nested, unknown and noncanonical data.
    /// Guarantees: No secrets, billing or scarcity fields are exported and the strict bound is enforced.
    #[test]
    fn bounded_public_schema() -> Result<()> {
        let (setup, id) = fixture(&Split::Balanced { stages: 2 })?;
        let bytes = id.plan.to_json_bytes()?;
        let text = std::str::from_utf8(&bytes)?;
        assert!(!text.contains(&format_hex_digest(&setup.invite_key)));
        for name in [
            "billing",
            "balance",
            "scarcity",
            "settlement",
            "payment",
            "lifetime",
            "price",
        ] {
            assert!(!text.contains(name));
        }
        let value: serde_json::Value = serde_json::from_slice(&bytes)?;
        assert_eq!(value.as_object().unwrap().len(), 14);
        for path in [
            "",
            "/split/Balanced",
            "/inputs",
            "/policy",
            "/policy/stages/0",
            "/policy/limits",
            "/policy/sentinel",
        ] {
            let mut bad = value.clone();
            bad.pointer_mut(path).unwrap()["unknown"] = true.into();
            assert!(
                RunPlan::from_json_bytes(&serde_json::to_vec(&bad)?).is_err(),
                "{path}"
            );
        }
        for path in [
            "/org",
            "/policy/operator_key",
            "/policy/stages/0/seed_keys/0",
        ] {
            let mut bad = value.clone();
            *bad.pointer_mut(path).unwrap() = "AA".repeat(32).into();
            assert!(RunPlan::from_json_bytes(&serde_json::to_vec(&bad)?).is_err());
        }
        let mut padded = bytes;
        padded.resize(MAX_RUN_PLAN_BYTES, b' ');
        RunPlan::from_json_bytes(&padded)?;
        padded.push(b' ');
        assert!(RunPlan::from_json_bytes(&padded).is_err());
        Ok(())
    }

    /// Scenario: Inspect Small policy framing with one learner and non-default float bits.
    /// Guarantees: Seed and pin counts, flag order, deadlines and threshold widths are canonical.
    #[test]
    fn counted_small_policy() -> Result<()> {
        let operator = *iroh::SecretKey::from_bytes(&[1; 32]).public().as_bytes();
        let mut p = RunPolicy::new(
            RunMode::Small,
            operator,
            7,
            vec![StagePolicy {
                seed_keys: vec![[2; 32]],
                small_pins: Some([[2; 32], [3; 32]]),
            }],
            Duration::from_secs(60),
        )?;
        let b = p.canonical_bytes()?;
        assert_eq!(&b[..2], &[1, 1]);
        assert_eq!(&b[54..62], &[1, 0, 0, 0, 1, 0, 0, 0]);
        assert_eq!(&b[94..98], &2u32.to_le_bytes());
        assert_eq!(&b[162..166], &p.limits.chunk_elems.to_le_bytes());
        assert_eq!(&b[176..184], &60_000u64.to_le_bytes());
        assert_eq!(b[184], 2);
        assert_eq!(&b[185..189], &0.15f32.to_bits().to_le_bytes());
        assert_eq!(b.len(), 224);
        let digest = p.digest()?;
        p.sentinel.min_abs_delta_floor =
            f32::from_bits(p.sentinel.min_abs_delta_floor.to_bits() + 1);
        assert_ne!(digest, p.digest()?);
        p.sentinel.ema_alpha = f32::NAN;
        assert!(p.digest().is_err());
        Ok(())
    }
}
