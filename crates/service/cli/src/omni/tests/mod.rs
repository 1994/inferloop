use super::{detect_package_dirs, format_prompt_and_audio};
use infer_realtime::{ConversationSnapshot, ConversationTurn};
use std::env::temp_dir;
use std::fs::{create_dir_all, remove_dir_all, write};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
fn prompt_formatter_renders_text_and_audio_turns() {
    let snapshot = ConversationSnapshot {
        turns: vec![
            ConversationTurn::UserText("hello".to_owned()),
            ConversationTurn::Assistant {
                text: "hi there".to_owned(),
                token_ids: vec![1, 2],
                interrupted: false,
            },
            ConversationTurn::UserAudio {
                segments: vec![Arc::from([0_i16, 16_384, -16_384].as_slice())],
            },
        ],
    };
    let (prompt, clips) = format_prompt_and_audio(&snapshot);
    assert!(prompt.contains("<|im_start|>user\nhello<|im_end|>"));
    assert!(prompt.contains("<|im_start|>assistant\nhi there<|im_end|>"));
    assert!(prompt.contains("<|audio_start|><|audio_pad|><|audio_end|>"));
    assert!(prompt.ends_with("<|im_start|>assistant\n"));
    assert_eq!(clips.len(), 1);
    assert_eq!(clips[0].len(), 3);
    assert!((clips[0][1] - 0.5).abs() < 1e-6);
    assert!((clips[0][2] + 0.5).abs() < 1e-6);
}

#[test]
fn detect_package_dirs_requires_talker_and_code2wav_configs() {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = temp_dir().join(format!("infer-omni-detect-{stamp}"));
    create_dir_all(dir.join("talker")).unwrap();
    create_dir_all(dir.join("code2wav")).unwrap();
    create_dir_all(dir.join("thinker")).unwrap();
    assert!(detect_package_dirs(&dir).is_none());

    write(dir.join("talker/config.json"), b"{}").unwrap();
    write(dir.join("code2wav/config.json"), b"{}").unwrap();
    write(dir.join("thinker/config.json"), b"{}").unwrap();
    let (thinker, talker, code2wav) = detect_package_dirs(&dir).unwrap();
    assert_eq!(thinker, dir.join("thinker"));
    assert_eq!(talker, dir.join("talker"));
    assert_eq!(code2wav, dir.join("code2wav"));
    let _ = remove_dir_all(&dir);
}
