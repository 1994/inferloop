use super::speech::next_chunk_frames;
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
    let (prompt, clips) = format_prompt_and_audio(&snapshot, false);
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
fn extend_prompt_is_exact_prefix_of_generate_prompt() {
    let win = Arc::from([100_i16, 200, 300].as_slice());
    let extend_snap = ConversationSnapshot {
        turns: vec![
            ConversationTurn::UserText("hi".to_owned()),
            ConversationTurn::Assistant {
                text: "hey".to_owned(),
                token_ids: vec![1],
                interrupted: false,
            },
            ConversationTurn::UserAudio {
                segments: vec![Arc::clone(&win)],
            },
        ],
    };
    let gen_snap = ConversationSnapshot {
        turns: vec![
            ConversationTurn::UserText("hi".to_owned()),
            ConversationTurn::Assistant {
                text: "hey".to_owned(),
                token_ids: vec![1],
                interrupted: false,
            },
            ConversationTurn::UserAudio {
                segments: vec![win, Arc::from([400_i16, 500].as_slice())],
            },
        ],
    };
    let (extend_prompt, _) = format_prompt_and_audio(&extend_snap, true);
    let (gen_prompt, _) = format_prompt_and_audio(&gen_snap, false);
    assert!(extend_prompt.ends_with("<|audio_pad|>"));
    assert!(!extend_prompt.contains("<|audio_end|>"));
    assert!(!extend_prompt.ends_with("<|im_start|>assistant\n"));
    assert!(gen_prompt.starts_with(&extend_prompt));
    assert!(gen_prompt[extend_prompt.len()..].starts_with("<|audio_end|><|im_end|>\n"));
    assert!(gen_prompt.ends_with("<|im_start|>assistant\n"));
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

#[test]
fn vocoder_chunks_double_up_to_the_steady_size() {
    let cases: [(usize, &[usize]); 4] = [
        (1, &[1, 1, 1]),
        (2, &[2, 2, 2]),
        (4, &[2, 2, 4, 4]),
        (8, &[2, 2, 4, 8, 8]),
    ];
    for (steady, expected) in cases {
        let mut sent = 0;
        for &chunk in expected {
            assert_eq!(next_chunk_frames(sent, steady), chunk, "steady {steady}");
            sent += chunk;
        }
    }
}
