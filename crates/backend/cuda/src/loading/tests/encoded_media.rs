use super::super::MediaEncoding;
use super::super::encoded_media::EncodedMedia;
use std::sync::Arc;

fn encoding(rows: usize) -> Arc<MediaEncoding> {
    Arc::new(MediaEncoding {
        embeddings: vec![1.0; rows],
        features: vec![vec![2.0; rows]],
    })
}

#[test]
fn encoded_items_are_found_by_their_whole_identity() {
    let cache = EncodedMedia::new(1 << 20);
    let first = encoding(8);
    cache.keep(&[7, 8, 9], &first);
    assert_eq!(cache.get(&[7, 8, 9]), Some(first));
    assert_eq!(cache.get(&[7, 8]), None);
    assert_eq!(cache.get(&[7, 8, 10]), None);
}

#[test]
fn encoded_items_past_the_budget_leave_in_order_of_last_use() {
    let item = encoding(8);
    let cache = EncodedMedia::new(2 * item.retained_bytes());
    cache.keep(&[1], &item);
    cache.keep(&[2], &item);
    assert!(cache.get(&[1]).is_some());
    cache.keep(&[3], &item);
    assert!(cache.get(&[2]).is_none());
    assert!(cache.get(&[1]).is_some() && cache.get(&[3]).is_some());

    // One item larger than the budget is not kept and displaces nothing.
    cache.keep(&[4], &encoding(64));
    assert!(cache.get(&[4]).is_none());
    assert!(cache.get(&[1]).is_some());
}
