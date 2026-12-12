use crate::human_bytes;

#[test]
fn sizes_stay_readable() {
    let gib = 1u64 << 30;
    assert_eq!(human_bytes(0), "0 MiB");
    assert_eq!(human_bytes(3 << 20), "3 MiB");
    assert_eq!(human_bytes(gib + gib / 2), "1.5 GiB");
}
