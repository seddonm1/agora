//! Chunk-sizing constants for partitioned SPARTA AllReduce.

/// Default number of scalar elements per AllReduce chunk (524,288 elements:
/// ~1.2 MiB encoded in FP24 `ExpSplitZstd` or ~1.7 MiB in FP32 `ExpSplitZstd`).
pub const DEFAULT_CHUNK_ELEMS: usize = 512 * 1024;
