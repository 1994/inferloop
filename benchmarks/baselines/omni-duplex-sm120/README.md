# Realtime speech on one RTX 5090: inferloop and SGLang Omni

Speech in, speech out over each engine's own realtime WebSocket, with the same
`Qwen3-Omni-30B-A3B-Instruct-NVFP4` weight bytes, recordings, client and GPU. The client
([omni-duplex.py](../../../tools/bench/omni-duplex.py)) sends 20 ms packets at real-time pace without
pause, plays replies on a playback clock, and reports what was heard.

## Conditions

| | inferloop | SGLang Omni |
|---|---|---|
| Version | 0.2.0; `fixed` adds the two changes below | `31bf5f1f5c541cebdafee2f2ea881834301c2926`, SGLang 1.0.1, PyTorch 2.15.0+cu134 |
| Endpoint | `/v1/omni/sessions` | `/v1/realtime`, `session` profile, [sglang-session.yaml](sglang-session.yaml) |
| Turn end | energy VAD, 500 ms of silence | Silero VAD, 500 ms of silence |
| Thinker | greedy, at most 64 tokens (128 for barge-in) | same |
| Speech limit | 1024 talker positions | 1000 codec frames |

Driver 620.85.02. The image encoder of SGLang Omni ran on the CPU, its IPC pools were reduced and its
cache budgets were cut to fit 32 GB. Its documentation does not list NVFP4; the weights were repacked
into one checkpoint by [merge-omni-package.py](merge-omni-package.py) without changing a weight byte.

## First audio, P50 / P95 / P99 in ms

`turns-N`: N sessions, three-turn conversations.

| Sessions | From | baseline | fixed | SGLang Omni |
|---:|---|---:|---:|---:|
| 1 | end of speech | 641 / 702 / 702 | 637 / 693 / 732 | 733 / 774 / 777 |
| 1 | VAD decision | 140 / 219 / 220 | 137 / 202 / 251 | 167 / 175 / 176 |
| 2 | end of speech | 661 / 1181 / 1321 | 639 / 1138 / 1558 | 730 / 763 / 781 |
| 2 | VAD decision | 160 / 680 / 840 | 149 / 658 / 1077 | 165 / 178 / 208 |
| 4 | end of speech | 700 / 1344 / 1620 | 665 / 1331 / 1428 | 732 / 778 / 830 |
| 4 | VAD decision | 201 / 863 / 1120 | 249 / 850 / 927 | 167 / 199 / 225 |
| 8 | end of speech | 1061 / 2623 / 3854 | 1143 / 3218 / 4060 | 736 / 806 / 838 |
| 8 | VAD decision | 581 / 2123 / 3354 | 659 / 2737 / 3559 | 165 / 241 / 254 |

The VAD decision takes about 482 ms after the end of speech in inferloop and about 567 ms in SGLang
Omni, which accounts for the lead of inferloop at one session.

## Continuity, interruption and GPU cost

| | Sessions | baseline | fixed | SGLang Omni |
|---|---:|---:|---:|---:|
| Replies with an audible break | 1 | 20 of 20 | 0 of 20 | 0 of 21 |
| | 4 | 47 of 47 | 1 of 48 | 0 of 48 |
| | 8 | 69 of 69 | 14 of 69 | 0 of 60 |
| Barge-in: detection P50 / P95, ms | 4 | 61 / 100 | 61 / 101 | 67 / 105 |
| Detection to cancelled, P50, ms | 4 | 20 | 10 | 4 |
| First audio after barge-in, end of speech, P50 / P95, ms | 4 | 680 / 1201 | 651 / 1554 | 728 / 816 |
| GPU seconds per second of speech | 1 | 0.32 | 0.32 | 0.075 |
| | 8 | 0.19 | 0.19 | 0.068 |
| Mean GPU utilisation, % | 8 | 79 | 77 | 19 |
| Peak GPU memory, MiB | 8 | 30743 | 30544 | 31928 |

`fixed` starts with small vocoder chunks that never exceed the audio already sent, and sets
`TCP_NODELAY`. The short repeat of the baseline (`baseline-repeat`) was measured after `fixed`; it broke
on 20 of 20 and 46 of 46 replies.

## Reading the numbers

- Replies of SGLang Omni are about half as long (median 5.9 s against 10.3 s at one session): its session
  adds its own instruction to each turn. Compare GPU cost per second of speech, not utilisation.
- SGLang Omni sends at most one second ahead of playback, so its real-time factor near 0.8 is a pacing
  choice and is not comparable with the 0.30–0.40 of inferloop, which generates as fast as it can.
- Failures: inferloop rejects a turn once the talker prompt passes 512 rows (`talker prompt exceeds
  pre-allocated slot capacity`, 3 of 72 turns at eight sessions). SGLang Omni refused two reconnects
  at eight sessions with HTTP 503.
- Whisper small.en transcripts of the replies ([asr.json](asr.json)) match the reply text with a median
  word error rate of 0–1.2 %; one SGLang Omni reply of 47 was unintelligible to it.
- GPU utilisation is sampled by the driver and counts any running kernel as busy.

## Where the time goes

[profile-1-session.txt](profile-1-session.txt) and [profile-4-sessions.txt](profile-4-sessions.txt) list
device time per kernel of `fixed`. One talker frame (80 ms of speech) takes about 18.7 ms of kernels at one
session: 9.0 ms in code sampling (16 launches of 561 µs, one GPU thread each), 2.7 ms in attention and
2.1 ms in expert routing (106 µs a layer; the thinker's own routing kernel takes 3.7 µs).

## Files and reproduction

`summary.json` holds the statistics per run, `turns.jsonl.gz` every turn with its timestamps.

```sh
pip install websockets
python3 tools/bench/omni-duplex.py prepare --help
bash benchmarks/baselines/omni-duplex-sm120/matrix.sh inferloop inferloop ws://127.0.0.1:18080/v1/omni/sessions
bash benchmarks/baselines/omni-duplex-sm120/matrix.sh sglang sglang ws://127.0.0.1:18090/v1/realtime
```
