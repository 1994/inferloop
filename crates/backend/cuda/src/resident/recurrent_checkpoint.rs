//! Pooled verification twins of the established per-lane kernels.
//! Keep their arithmetic separate and unchanged: extra stores can change compiler lowering,
//! so exact output, state and rollback tests compare against the original kernels.
