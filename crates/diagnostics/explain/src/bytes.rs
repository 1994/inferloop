//! Byte counts as people read them.

/// Bytes in one MiB.
const MIB: f64 = 1024.0 * 1024.0;
/// MiB in one GiB.
const MIB_PER_GIB: f64 = 1024.0;

/// A size rounded to one decimal place in GiB, or to whole MiB below one GiB.
#[must_use]
pub fn human_bytes(bytes: u64) -> String {
    #[expect(
        clippy::cast_precision_loss,
        reason = "device and payload sizes are far below f64 mantissa precision"
    )]
    let mib = bytes as f64 / MIB;
    let gib = mib / MIB_PER_GIB;
    if gib >= 1.0 {
        format!("{gib:.1} GiB")
    } else {
        format!("{mib:.0} MiB")
    }
}
