# Realtime speech on one RTX 5090: inferloop and SGLang Omni

Speech in, speech out over each engine's own realtime WebSocket, with the same
`Qwen3-Omni-30B-A3B-Instruct-NVFP4` weight bytes, recordings, client and GPU. The client
([omni-duplex.py](../../../tools/bench/omni-duplex.py)) sends 20 ms packets at real-time pace without
pause, plays replies on a playback clock, and reports what was heard.

## Conditions

| | inferloop | SGLang Omni |
|---|---|---|
| Version | 0.2.0; `fixed` and `kernels` add the changes below | `31bf5f1f5c541cebdafee2f2ea881834301c2926`, SGLang 1.0.1, PyTorch 2.15.0+cu134 |
| Endpoint | `/v1/omni/sessions` | `/v1/realtime`, `session` profile, [sglang-session.yaml](sglang-session.yaml) |
| Turn end | energy VAD, 500 ms of silence | Silero VAD, 500 ms of silence |
| Thinker | greedy, at most 64 tokens (128 for barge-in) | same |
| Speech limit | 1024 talker positions | 1000 codec frames |

Driver 620.85.02. The image encoder of SGLang Omni ran on the CPU, its IPC pools were reduced and its
cache budgets were cut to fit 32 GB. Its documentation does not list NVFP4; the weights were repacked
into one checkpoint by [merge-omni-package.py](merge-omni-package.py) without changing a weight byte.

## Builds of inferloop

- `baseline`: 0.2.0.
- `fixed`: starts a reply with small vocoder chunks that never exceed the audio already sent, and sets
  `TCP_NODELAY`.
- `kernels`: `fixed` plus parallel code sampling and expert routing in the talker.

`fixed-repeat`, `kernels-repeat` and `sglang-omni-repeat` are second runs on a fresh process, taken
in the order `kernels`, `fixed-repeat`, `kernels-repeat`, `sglang-omni-repeat`. `kernels-final` is a third run
with the committed routing kernel; the first two and the profiles lack one of its warp barriers. Values in a cell follow that order. `baseline-repeat` is a short rerun for the breaks; 20 of 20 and 46 of 46 replies
broke again.

## First audio, P50 / P95 / P99 in ms

`turns-N`: N sessions, three-turn conversations.

| Sessions | From | baseline | fixed | kernels | SGLang Omni |
|---:|---|---:|---:|---:|---:|
| 1 | end of speech | 641 / 702 / 702 | 637 / 692 / 732<br>635 / 690 / 712 | 618 / 672 / 673<br>605 / 667 / 670<br>618 / 671 / 735 | 733 / 774 / 777<br>732 / 767 / 782 |
| 1 | VAD decision | 140 / 219 / 220 | 136 / 202 / 251<br>136 / 208 / 209 | 119 / 190 / 191<br>118 / 181 / 185<br>119 / 187 / 254 | 167 / 174 / 176<br>172 / 180 / 184 |
| 2 | end of speech | 661 / 1181 / 1321 | 639 / 1138 / 1558<br>648 / 1060 / 1074 | 598 / 683 / 980<br>599 / 790 / 992<br>614 / 672 / 975 | 730 / 763 / 781<br>730 / 777 / 793 |
| 2 | VAD decision | 160 / 680 / 840 | 149 / 658 / 1077<br>147 / 579 / 592 | 116 / 182 / 499<br>116 / 307 / 510<br>117 / 180 / 495 | 165 / 178 / 208<br>164 / 190 / 217 |
| 4 | end of speech | 700 / 1344 / 1620 | 665 / 1330 / 1428<br>903 / 1494 / 1925 | 643 / 875 / 1077<br>630 / 910 / 1015<br>630 / 1005 / 1279 | 732 / 778 / 830<br>734 / 820 / 840 |
| 4 | VAD decision | 201 / 863 / 1120 | 249 / 850 / 927<br>402 / 1014 / 1444 | 166 / 390 / 577<br>163 / 423 / 514<br>164 / 505 / 798 | 167 / 199 / 225<br>167 / 232 / 258 |
| 8 | end of speech | 1061 / 2623 / 3854 | 1143 / 3218 / 4060<br>1073 / 3043 / 5298 | 695 / 1137 / 2278<br>683 / 1063 / 2200<br>689 / 1087 / 2103 | 736 / 806 / 838<br>737 / 802 / 866 |
| 8 | VAD decision | 581 / 2122 / 3354 | 659 / 2737 / 3559<br>655 / 2542 / 4796 | 206 / 636 / 1777<br>194 / 563 / 1699<br>200 / 640 / 1603 | 165 / 240 / 254<br>166 / 235 / 262 |

The VAD decision takes about 482 ms after the end of speech in inferloop and about 567 ms in SGLang
Omni, which accounts for most of the lead of inferloop at one session.

## Continuity, interruption and GPU cost

| | Sessions | baseline | fixed | kernels | SGLang Omni |
|---|---:|---:|---:|---:|---:|
| Replies with an audible break | 1 | 20 of 20 | 0 of 20<br>0 of 20 | 0 of 20<br>0 of 20<br>0 of 20 | 0 of 21<br>0 of 21 |
| | 2 | 29 of 29 | 0 of 29<br>0 of 29 | 0 of 29<br>0 of 29<br>0 of 29 | 0 of 30<br>0 of 30 |
| | 4 | 47 of 47 | 1 of 48<br>6 of 47 | 0 of 47<br>0 of 47<br>1 of 47 | 0 of 48<br>0 of 48 |
| | 8 | 69 of 69 | 14 of 69<br>16 of 68 | 3 of 68<br>0 of 68<br>3 of 67 | 0 of 60<br>0 of 66 |
| Barge-in: detection P50 / P95, ms | 4 | 61 / 101 | 61 / 101<br>61 / 100 | 61 / 100<br>61 / 101<br>61 / 101 | 67 / 105<br>65 / 104 |
| Detection to cancelled, P50 / P95, ms | 4 | 20 / 23 | 12 / 22<br>14 / 21 | 3 / 16<br>4 / 7<br>6 / 9 | 4 / 5<br>4 / 5 |
| First audio after barge-in, end of speech, P50 / P95, ms | 4 | 680 / 1200 | 651 / 1554<br>650 / 1558 | 688 / 964<br>623 / 813<br>627 / 867 | 728 / 816<br>741 / 825 |
| | 8 | 1020 / 4720 | 983 / 2486<br>1144 / 2333 | 656 / 1077<br>652 / 961 | 732 / 809 |
| GPU seconds per second of speech | 1 | 0.32 | 0.32<br>0.32 | 0.16<br>0.16<br>0.16 | 0.07<br>0.08 |
| | 2 | 0.29 | 0.30<br>0.30 | 0.16<br>0.16<br>0.16 | 0.07<br>0.07 |
| | 4 | 0.27 | 0.26<br>0.26 | 0.15<br>0.15<br>0.15 | 0.07<br>0.07 |
| | 8 | 0.19 | 0.19<br>0.20 | 0.12<br>0.12<br>0.13 | 0.07<br>0.07 |
| Mean GPU utilisation, % | 8 | 79 | 77<br>86 | 55<br>58<br>54 | 19<br>20 |
| Peak GPU memory, MiB | 8 | 30743 | 30544<br>30532 | 30456<br>30500<br>30476 | 31928<br>31934 |

## Reading the numbers

- Replies of SGLang Omni are about half as long (median 5.9 s against 10.3 s at one session): its session
  adds its own instruction to each turn. Compare GPU cost per second of speech, not utilisation.
- SGLang Omni sends at most one second ahead of playback, so its real-time factor near 0.8 is a pacing
  choice and is not comparable with inferloop, which generates as fast as it can: 0.30–0.40 in `fixed`,
  0.15–0.18 in `kernels`.
- Failures: inferloop rejects a turn once the talker prompt passes 512 rows (`talker prompt exceeds
  pre-allocated slot capacity`, 3 to 5 of 72 turns at eight sessions). SGLang Omni refused one or two
  reconnects at eight sessions with HTTP 503.
- Time to cancelled counts only replies still being generated at the barge-in. `kernels` has often finished
  a reply before the caller interrupts it, so fewer replies qualify.
- At one session `fixed` and `kernels` return the same 20 replies byte for byte. With more sessions request
  numbers, which seed the sampler, and batch composition depend on arrival order, so replies differ between
  any two runs.
- Whisper small.en transcripts of the replies ([asr.json](asr.json)) match the reply text with a median
  word error rate of 0–2.3 %; one SGLang Omni reply of 47 was unintelligible to it.
- GPU utilisation is sampled by the driver and counts any running kernel as busy.

## Where the time goes

The profiles list device time per kernel: [`fixed` at one session](profile-1-session.txt) and
[four](profile-4-sessions.txt), [`kernels` at one](profile-1-session-kernels.txt) and
[four](profile-4-sessions-kernels.txt). Kernel time of one talker frame, which is 80 ms of speech:

| | `fixed` | `kernels` |
|---|---:|---:|
| Code sampling, 16 launches | 561 µs each, 9.0 ms | 16.0 µs each, 0.26 ms |
| Expert routing, 20 launches | 107 µs each, 2.1 ms | 2.7 µs each, 0.05 ms |
| Attention of the talker, 20 launches | 134 µs each, 2.7 ms | 136 µs each, 2.7 ms |
| Whole frame, median | 18.7 ms | 8.5 ms |

Attention is now the largest kernel of a frame: it walks the cached rows one by one.

## Files and reproduction

`summary.json` holds the statistics per run, `turns.jsonl.gz` every turn with its timestamps.

```sh
pip install websockets
python3 tools/bench/omni-duplex.py prepare --help
bash benchmarks/baselines/omni-duplex-sm120/matrix.sh inferloop inferloop ws://127.0.0.1:18080/v1/omni/sessions
bash benchmarks/baselines/omni-duplex-sm120/matrix.sh sglang sglang ws://127.0.0.1:18090/v1/realtime
```
