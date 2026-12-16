use infer_ir::Sampling;

#[test]
fn penalties_are_detected_independently_of_temperature() {
    let neutral = Sampling::default();
    assert!(!neutral.penalizes());
    assert!(neutral.uses_plain_greedy());
    let presence = Sampling {
        presence_penalty: -0.5,
        ..Sampling::default()
    };
    assert!(presence.penalizes());
    assert!(!presence.uses_plain_greedy());
    let repetition = Sampling {
        repetition_penalty: 1.1,
        temperature: 0.7,
        ..Sampling::default()
    };
    assert!(repetition.penalizes());
}
