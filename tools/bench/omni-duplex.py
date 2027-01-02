#!/usr/bin/env python3
"""Measure spoken conversations over a realtime WebSocket, the way a caller hears them.

Every session sends microphone audio in real time for its whole life, silence or light noise
included, and plays replies back on a wall clock while reporting the position. The same driver,
clips, clock and metrics serve both supported protocols, so two engines can be compared:

* ``inferloop``: ``/v1/omni/sessions``
* ``sglang``: ``/v1/realtime`` of an SGLang Omni server running a turn-based Session profile

Examples:
    python3 tools/bench/omni-duplex.py prepare --output-dir artifacts/clips speech/*.wav
    python3 tools/bench/omni-duplex.py run --protocol inferloop \
        --url ws://127.0.0.1:8000/v1/omni/sessions --clips artifacts/clips \
        --scenario turns --sessions 4 --turns 6 --output-dir artifacts/omni/turns-4
    python3 tools/bench/omni-duplex.py summarize artifacts/omni/*

``run`` keeps the raw timeline in ``events.jsonl`` and one row per turn in ``turns.jsonl``; every
summary number can be recomputed from them. It needs the ``websockets`` package.
"""

import argparse
import array
import asyncio
import base64
import contextlib
import json
import math
import random
import shutil
import struct
import sys
import time
import uuid
import wave
from pathlib import Path

INPUT_RATE = 16_000
# Codec frames (80 ms) one reply may take; a server may reserve this much cache per reply.
SPEECH_FRAMES_MAX = 1000
OUTPUT_RATE = 24_000
FRAME_MS = 20
FRAME_SAMPLES = INPUT_RATE * FRAME_MS // 1000
SAMPLE_BYTES = 2
FULL_SCALE = 32_768
# Above this level a 20 ms frame counts as speech when clips are cut and replies are checked.
SPEECH_RMS = 0.01
# A clip may not contain a pause this long, or a turn detector would split it into two turns.
MAX_CLIP_PAUSE_MS = 300
MIN_CLIP_SECONDS = 2.0
POSITION_INTERVAL_SECONDS = 0.08
REPLY_TIMEOUT_SECONDS = 60.0
INFERLOOP_HEADER = struct.Struct("<II")
PERCENTILES = (50, 95, 99)


def rms(samples):
    """Root mean square of PCM16 samples on a 0 to 1 scale."""
    if not samples:
        return 0.0
    return math.sqrt(sum(s * s for s in samples) / len(samples)) / FULL_SCALE


def read_wav(path):
    with wave.open(str(path), "rb") as source:
        shape = (source.getframerate(), source.getnchannels(), source.getsampwidth())
        if shape != (INPUT_RATE, 1, SAMPLE_BYTES):
            raise ValueError(f"{path}: expected 16 kHz mono PCM16, found {shape}")
        return array.array("h", source.readframes(source.getnframes()))


def write_wav(path, samples, rate):
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(SAMPLE_BYTES)
        target.setframerate(rate)
        target.writeframes(array.array("h", samples).tobytes())


def split_speech(samples):
    """Cut a recording at its pauses, so every clip starts and ends on speech."""
    size = FRAME_SAMPLES
    frames = [samples[i : i + size] for i in range(0, len(samples) - size + 1, size)]
    voiced = [rms(frame) >= SPEECH_RMS for frame in frames]
    clips, start, last = [], None, None
    for index, speaking in enumerate(voiced):
        if not speaking:
            continue
        if start is not None and (index - last - 1) * FRAME_MS >= MAX_CLIP_PAUSE_MS:
            clips.append((start, last))
            start = index
        start = index if start is None else start
        last = index
    if start is not None:
        clips.append((start, last))
    return [
        samples[first * size : (end + 1) * size]
        for first, end in clips
        if (end + 1 - first) * FRAME_MS / 1000 >= MIN_CLIP_SECONDS
    ]


def percentile(values, rank):
    """Nearest-rank percentile; ``None`` for no samples."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(rank / 100 * len(ordered)) - 1)]


def playback(chunks):
    """Play ``(arrival, seconds)`` chunks as they come and report where the sound broke.

    ``prebuffer_ms`` is the smallest delay before playback that would have avoided every break.
    """
    gaps, clock, produced, prebuffer = [], None, 0.0, 0.0
    for arrival, seconds in chunks:
        if clock is None:
            clock = arrival
        elif arrival > clock:
            gaps.append((arrival - clock) * 1000)
            clock = arrival
        prebuffer = max(prebuffer, arrival - chunks[0][0] - produced)
        produced += seconds
        clock += seconds
    return {
        "audio_s": produced,
        "underruns": len(gaps),
        "underrun_ms": sum(gaps),
        "prebuffer_ms": prebuffer * 1000,
        "end": clock,
    }


class Inferloop:
    """Wire format of ``/v1/omni/sessions``."""

    def __init__(self, args):
        self.args = args

    def opening(self):
        return [
            {
                "type": "session.configure",
                "vad": {"hangover_ms": self.args.silence_ms},
                "generation": {"max_tokens": self.args.max_tokens, "temperature": 0.0},
            }
        ]

    ready = "session.ready"

    def envelope(self):
        return {}

    def audio(self, pcm):
        return pcm

    def position(self, reply, played_ms):
        return {"type": "playback.position", "reply_id": reply, "played_ms": played_ms}

    def heard(self, _reply, _item, _played_ms):
        """The last position report already tells the server what was heard."""

    def decode(self, message):
        if isinstance(message, bytes):
            reply, _sequence = INFERLOOP_HEADER.unpack_from(message)
            return {"kind": "audio", "reply": reply, "pcm": message[INFERLOOP_HEADER.size :]}
        event = json.loads(message)
        kind = {
            "speech.started": "speech_started",
            "speech.stopped": "speech_stopped",
            "response.started": "started",
            "transcript.delta": "text",
            "response.done": "done",
            "error": "error",
        }.get(event["type"], "other")
        return {
            "kind": kind,
            "reply": event.get("reply_id"),
            "text": event.get("delta"),
            "reason": event.get("reason"),
            "raw": event,
        }


class Sglang:
    """Wire format of the SGLang Omni Session graph on ``/v1/realtime``."""

    def __init__(self, args):
        self.args = args
        self.sequence = 0

    def opening(self):
        pcm = {"type": "audio/pcm"}
        return [
            {
                "type": "session.update",
                "session": {
                    "instructions": self.args.instructions,
                    "output_modalities": ["audio"],
                    "audio": {
                        "input": {
                            "format": {**pcm, "rate": INPUT_RATE},
                            "turn_detection": {
                                "type": "server_vad",
                                "silence_duration_ms": self.args.silence_ms,
                            },
                        },
                        "output": {"format": {**pcm, "rate": OUTPUT_RATE}},
                    },
                    "sglang": {
                        "sampling": {
                            "temperature": 0.0,
                            "max_new_tokens": self.args.max_tokens,
                            "talker_max_new_tokens": SPEECH_FRAMES_MAX,
                        }
                    },
                },
            }
        ]

    ready = "session.updated"

    def envelope(self):
        return {"event_id": uuid.uuid4().hex}

    def audio(self, pcm):
        event = {
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(pcm).decode(),
            "sglang": {"seq": self.sequence, "t_start_ms": self.sequence * FRAME_MS},
        }
        self.sequence += 1
        return event

    def position(self, _reply, _played_ms):
        """The protocol has no running position report."""

    def heard(self, _reply, item, played_ms):
        if item is None:
            return None
        return {
            "type": "conversation.item.truncate",
            "item_id": item,
            "content_index": 0,
            "audio_end_ms": played_ms,
        }

    def decode(self, message):
        event = json.loads(message)
        name = event["type"]
        kind = {
            "input_audio_buffer.speech_started": "speech_started",
            "input_audio_buffer.speech_stopped": "speech_stopped",
            "response.created": "started",
            "response.output_audio.delta": "audio",
            "response.output_audio_transcript.delta": "text",
            "response.output_text.delta": "text",
            "response.done": "done",
            "error": "error",
        }.get(name, "other")
        response = event.get("response") or {}
        decoded = {
            "kind": kind,
            "reply": event.get("response_id") or response.get("id"),
            "item": event.get("item_id"),
            "text": event.get("delta") if kind == "text" else None,
            "reason": response.get("status"),
            "raw": {k: v for k, v in event.items() if kind != "audio" or k != "delta"},
        }
        if kind == "audio":
            decoded["pcm"] = base64.b64decode(event["delta"])
        return decoded


PROTOCOLS = {"inferloop": Inferloop, "sglang": Sglang}


class Reply:
    """Everything received for one response."""

    def __init__(self, identity, now):
        self.identity = identity
        self.item = None
        self.started = now
        self.first_text = None
        self.text = []
        self.chunks = []
        self.pcm = bytearray()
        self.done = None
        self.reason = None
        self.flushed = None

    def played_ms(self, now):
        """Sound already played at ``now``, without the breaks."""
        clock, played = None, 0.0
        for arrival, seconds in self.chunks:
            clock = arrival if clock is None else max(clock, arrival)
            played += min(max(now - clock, 0.0), seconds)
            clock += seconds
        return round(played * 1000)


class Session:
    """One caller: an always-open microphone, a player and a script of turns."""

    def __init__(self, index, args, clips, log, out, conversation=0):
        self.index = index
        self.conversation = conversation
        self.args = args
        self.clips = clips
        self.log = log
        self.out = out
        self.wire = PROTOCOLS[args.protocol](args)
        self.random = random.Random(index)
        self.speech = []
        self.speech_sent = asyncio.Event()
        self.speech_onset = self.speech_end = None
        self.replies = {}
        self.latest = None
        self.marks = []
        self.changed = asyncio.Event()
        self.ready = asyncio.Event()
        self.errors = []
        self.late_frames = 0
        self.turns = []

    def record(self, kind, **fields):
        self.log({"t": time.perf_counter(), **self.identity(), "kind": kind, **fields})

    def identity(self):
        return {"session": self.index, "conversation": self.conversation}

    def background(self):
        if not self.args.noise:
            return bytes(FRAME_SAMPLES * SAMPLE_BYTES)
        scale = self.args.noise * FULL_SCALE
        noise = (round(self.random.gauss(0, scale)) for _ in range(FRAME_SAMPLES))
        return array.array(
            "h", (max(-FULL_SCALE, min(FULL_SCALE - 1, value)) for value in noise)
        ).tobytes()

    async def send(self, socket, message):
        if isinstance(message, dict):
            message = json.dumps({**message, **self.wire.envelope()})
        if message is not None:
            await socket.send(message)

    async def microphone(self, socket):
        origin, index = time.perf_counter(), 0
        while True:
            # A frame can only be sent once its last sample has been spoken.
            due = origin + (index + 1) * FRAME_MS / 1000
            await asyncio.sleep(max(0.0, due - time.perf_counter()))
            if time.perf_counter() - due > FRAME_MS / 1000:
                self.late_frames += 1
            frame = self.speech.pop(0) if self.speech else None
            if frame is not None and self.speech_onset is None:
                self.speech_onset = due - FRAME_MS / 1000
                self.record("speech_onset", at=self.speech_onset)
            await self.send(socket, self.wire.audio(frame or self.background()))
            if frame is not None and not self.speech:
                self.speech_end = due
                self.record("speech_end", at=due)
                self.speech_sent.set()
            index += 1

    async def player(self, socket):
        while True:
            await asyncio.sleep(POSITION_INTERVAL_SECONDS)
            reply = self.latest
            if reply is None or not reply.chunks or reply.flushed is not None:
                continue
            now = time.perf_counter()
            if now < playback(reply.chunks)["end"] + POSITION_INTERVAL_SECONDS:
                await self.send(socket, self.wire.position(reply.identity, reply.played_ms(now)))

    async def listen(self, socket):
        async for message in socket:
            now = time.perf_counter()
            event = self.wire.decode(message)
            self.receive(event, now)
            if event["kind"] == "speech_started" and self.latest is not None:
                reply = self.latest
                if reply.chunks and reply.flushed is None:
                    played = reply.played_ms(now)
                    if now < playback(reply.chunks)["end"] or reply.done is None:
                        reply.flushed = now
                        await self.send(socket, self.wire.heard(reply.identity, reply.item, played))
            self.changed.set()

    def receive(self, event, now):
        kind, identity = event["kind"], event["reply"]
        if kind == "audio":
            self.log(
                {
                    "t": now,
                    **self.identity(),
                    "kind": "audio",
                    "reply": identity,
                    "samples": len(event["pcm"]) // SAMPLE_BYTES,
                }
            )
        else:
            self.log({"t": now, **self.identity(), "kind": kind, "event": event["raw"]})
            if event["raw"]["type"] == self.wire.ready:
                self.ready.set()
        if kind in ("speech_started", "speech_stopped"):
            self.marks.append((kind, now))
        if kind == "error":
            self.errors.append(event["raw"])
        if kind not in ("started", "audio", "text", "done") or identity is None:
            return
        reply = self.replies.get(identity)
        if reply is None:
            reply = self.replies[identity] = self.latest = Reply(identity, now)
        if kind == "audio":
            reply.item = event.get("item") or reply.item
            reply.chunks.append((now, len(event["pcm"]) / SAMPLE_BYTES / OUTPUT_RATE))
            reply.pcm += event["pcm"]
        elif kind == "text":
            reply.first_text = reply.first_text or now
            reply.text.append(event["text"] or "")
        elif kind == "done":
            reply.done = now
            reply.reason = event["reason"]

    async def until(self, condition, timeout=REPLY_TIMEOUT_SECONDS):
        """Wait until ``condition()`` is true; ``False`` on timeout."""
        deadline = time.perf_counter() + timeout
        while not condition():
            left = deadline - time.perf_counter()
            if left <= 0:
                return False
            self.changed.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.changed.wait(), min(left, 0.02))
        return True

    async def say(self, clip):
        """Queue a clip on the microphone and return once its last sample is sent."""
        data = self.clips[clip % len(self.clips)][1]
        size = FRAME_SAMPLES * SAMPLE_BYTES
        self.speech_sent.clear()
        self.speech_onset = self.speech_end = None
        self.speech = [data[i : i + size] for i in range(0, len(data), size)]
        await self.speech_sent.wait()

    def mark_after(self, kind, since):
        return next((t for name, t in self.marks if name == kind and t >= since), None)

    async def ask(self, turn, clip, recovery=False):
        """Say one clip and wait for the first audio of its answer."""
        known = set(self.replies)
        await self.say(clip)
        onset, end = self.speech_onset, self.speech_end

        def answer():
            fresh = [r for key, r in self.replies.items() if key not in known]
            return next((r for r in reversed(fresh) if r.chunks), None)

        answered = await self.until(lambda: answer() is not None or self.errors)
        reply = answer()
        row = {
            **self.identity(),
            "turn": turn,
            "clip": self.clips[clip % len(self.clips)][0],
            "recovery": recovery,
            "speech_onset": onset,
            "speech_end": end,
            "speech_stopped": self.mark_after("speech_stopped", end),
            "answered": bool(answered and reply),
        }
        self.turns.append((row, reply))
        return row, reply

    async def finish(self, reply):
        """Wait until the reply is complete and has been played to the end."""
        if not await self.until(lambda: reply.done is not None or reply.flushed is not None):
            self.errors.append({"message": f"reply {reply.identity} did not finish in time"})
        await asyncio.sleep(max(0.0, playback(reply.chunks)["end"] - time.perf_counter()))

    async def interrupt(self, turn, row, reply, clip):
        """Talk over a reply, then measure how the next answer recovers."""
        heard = self.args.interrupt_after
        await self.until(
            lambda: (
                reply.played_ms(time.perf_counter()) >= heard * 1000
                or (reply.done and time.perf_counter() > playback(reply.chunks)["end"])
            )
        )
        row["generating_at_interrupt"] = reply.done is None
        row["playing_at_interrupt"] = time.perf_counter() < playback(reply.chunks)["end"]
        _next_row, answer = await self.ask(turn, clip, recovery=True)
        onset = _next_row["speech_onset"]
        detected = self.mark_after("speech_started", onset)
        row["interrupt_onset"] = onset
        row["interrupt_detected"] = detected
        if detected is not None:
            row["stale_audio_chunks"] = sum(1 for t, _ in reply.chunks if t > detected)
            row["interrupt_done"] = reply.done
        return answer

    async def script(self):
        args = self.args
        await asyncio.sleep(args.lead_in + self.index * args.stagger)
        if args.scenario == "idle":
            await asyncio.sleep(args.idle_seconds)
            return
        for turn in range(args.turns):
            step = turn + self.conversation * args.turns
            clip = step * 2 if args.same_clip else self.index + step * 2
            row, reply = await self.ask(turn, clip)
            if reply is None:
                return
            if args.scenario == "barge-in":
                reply = await self.interrupt(turn, row, reply, clip + 1)
                if reply is None:
                    return
            await self.finish(reply)
            await asyncio.sleep(args.pause)

    async def run(self, connect):
        async with connect(self.args.url, max_size=None, compression=None) as socket:
            tasks = [asyncio.create_task(self.listen(socket))]
            try:
                for message in self.wire.opening():
                    await self.send(socket, message)
                if not await self.until(self.ready.is_set):
                    raise RuntimeError(f"session {self.index} never became ready: {self.errors}")
                tasks.append(asyncio.create_task(self.microphone(socket)))
                tasks.append(asyncio.create_task(self.player(socket)))
                script = asyncio.create_task(self.script())
                tasks.append(script)
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
                if script not in done:
                    self.errors.append({"message": "connection closed during the script"})
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    def rows(self):
        for row, reply in self.turns:
            yield self.measure(row, reply)

    def measure(self, row, reply):
        row = dict(row)
        if reply is None:
            return row
        played = playback(reply.chunks)
        first, last = reply.chunks[0][0], reply.chunks[-1][0]
        pcm = array.array("h", bytes(reply.pcm))
        frame = OUTPUT_RATE * FRAME_MS // 1000
        levels = [rms(pcm[i : i + frame]) for i in range(0, len(pcm), frame)]
        audible = next((i for i, level in enumerate(levels) if level >= SPEECH_RMS), None)
        name = f"s{self.index}-c{self.conversation}-t{row['turn']}"
        name += "-recovery.wav" if row["recovery"] else ".wav"
        write_wav(self.out / name, pcm, OUTPUT_RATE)
        row.update(
            reply=reply.identity,
            reason=reply.reason,
            response_started=reply.started,
            first_text=reply.first_text,
            first_audio=first,
            last_audio=last,
            done=reply.done,
            chunks=len(reply.chunks),
            text="".join(reply.text),
            wav=name,
            audible_frames=sum(level >= SPEECH_RMS for level in levels) / max(1, len(levels)),
            quiet_start_ms=None if audible is None else audible * FRAME_MS,
            **{key: played[key] for key in ("audio_s", "underruns", "underrun_ms")},
            prebuffer_ms=played["prebuffer_ms"],
        )
        return row


def milliseconds(row, start, end):
    if row.get(start) is None or row.get(end) is None:
        return None
    return (row[end] - row[start]) * 1000


def summarize(rows, metadata, gpu=()):
    """Reduce per-turn rows to the reported statistics."""
    answers = [row for row in rows if row.get("first_audio") is not None]
    normal = [row for row in answers if not row["recovery"]]
    recovery = [row for row in answers if row["recovery"]]
    cut = [row for row in rows if row.get("interrupt_detected") is not None]
    # A reply whose generation ends before the barge-in is detected has nothing left to cancel.
    cancelled = [
        row
        for row in cut
        if row.get("generating_at_interrupt")
        and (
            row.get("interrupt_done") is None or row["interrupt_done"] >= row["interrupt_detected"]
        )
    ]
    completed = [row for row in answers if row.get("interrupt_onset") is None and row.get("done")]

    def stats(values):
        values = [value for value in values if value is not None]
        result = {f"p{rank}": percentile(values, rank) for rank in PERCENTILES}
        return {"n": len(values), **{k: v and round(v, 1) for k, v in result.items()}}

    def span(group, start, end):
        return stats(milliseconds(row, start, end) for row in group)

    def realtime_factor_x1000(row):
        if not row["audio_s"]:
            return None
        return (row["last_audio"] - row["first_audio"]) / row["audio_s"] * 1000

    summary = {
        "scenario": metadata["scenario"],
        "protocol": metadata["protocol"],
        "sessions": metadata["sessions"],
        "turns": len(rows),
        "answered": len(answers),
        "errors": metadata.get("errors", 0),
        "late_microphone_frames": metadata.get("late_frames", 0),
        "false_starts": metadata.get("false_starts", 0),
        "first_audio_from_speech_end_ms": span(normal, "speech_end", "first_audio"),
        "first_audio_from_vad_ms": span(normal, "speech_stopped", "first_audio"),
        "vad_decision_ms": span(normal, "speech_end", "speech_stopped"),
        "vad_to_first_text_ms": span(normal, "speech_stopped", "first_text"),
        "first_text_to_first_audio_ms": span(normal, "first_text", "first_audio"),
        "quiet_start_ms": stats(row["quiet_start_ms"] for row in normal),
        "recovery_first_audio_from_speech_end_ms": span(recovery, "speech_end", "first_audio"),
        "recovery_first_audio_from_vad_ms": span(recovery, "speech_stopped", "first_audio"),
        "interrupt_detect_ms": span(cut, "interrupt_onset", "interrupt_detected"),
        "interrupt_cancel_ms": span(cancelled, "interrupt_detected", "interrupt_done"),
        "stale_audio_chunks": sum(row.get("stale_audio_chunks", 0) for row in cut),
        "interrupted_while_generating": len(cancelled),
        "real_time_factor_x1000": stats(realtime_factor_x1000(r) for r in completed),
        "turns_with_underrun": sum(row["underruns"] > 0 for row in completed),
        "completed": len(completed),
        "underruns": sum(row["underruns"] for row in completed),
        "underrun_ms": round(sum(row["underrun_ms"] for row in completed), 1),
        "prebuffer_ms": stats(row["prebuffer_ms"] for row in completed),
        "audio_s": round(sum(row["audio_s"] for row in answers), 1),
        "audible_frames_min": min((r["audible_frames"] for r in answers), default=None),
    }
    if gpu:
        summary["gpu"] = {
            "utilization_mean": round(sum(g[0] for g in gpu) / len(gpu), 1),
            "memory_mib_max": max(g[1] for g in gpu),
            "power_w_mean": round(sum(g[2] for g in gpu) / len(gpu), 1),
        }
    return summary


async def sample_gpu(samples, log):
    tool = shutil.which("nvidia-smi")
    if tool is None:
        return
    process = await asyncio.create_subprocess_exec(
        tool,
        "--query-gpu=utilization.gpu,memory.used,power.draw",
        "--format=csv,noheader,nounits",
        "-lms",
        "200",
        stdout=asyncio.subprocess.PIPE,
    )
    try:
        async for line in process.stdout:
            try:
                row = [float(value) for value in line.decode().split(",")]
            except ValueError:  # the driver reports an unsupported field as text
                continue
            samples.append(row)
            log({"t": time.perf_counter(), "kind": "gpu", "values": row})
    finally:
        with contextlib.suppress(ProcessLookupError):
            process.terminate()
        await process.wait()


async def drive(args, clips, out):
    from websockets.asyncio.client import connect

    with (out / "events.jsonl").open("x") as sink:

        def log(event):
            sink.write(json.dumps(event) + "\n")

        log({"t": time.perf_counter(), "kind": "clock", "unix": time.time()})
        sessions = [
            Session(i, args, clips, log, out, conversation)
            for i in range(args.sessions)
            for conversation in range(args.conversations)
        ]

        async def caller(index):
            for session in sessions:
                if session.index == index:
                    await session.run(connect)

        gpu = []
        sampler = asyncio.create_task(sample_gpu(gpu, log))
        results = await asyncio.gather(
            *(caller(index) for index in range(args.sessions)), return_exceptions=True
        )
        sampler.cancel()
        await asyncio.gather(sampler, return_exceptions=True)
    return sessions, results, gpu


def load_clips(directory):
    paths = sorted(Path(directory).glob("*.wav"))
    if not paths:
        raise SystemExit(f"no WAV clips in {directory}")
    clips = []
    for path in paths:
        samples = read_wav(path)
        if not samples:
            raise SystemExit(f"{path} holds no sound")
        padding = -len(samples) % FRAME_SAMPLES
        clips.append((path.name, samples.tobytes() + bytes(padding * SAMPLE_BYTES)))
    return clips


def command_prepare(args):
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for path in args.recordings:
        for index, clip in enumerate(split_speech(read_wav(path))):
            target = args.output_dir / f"{path.stem}-{index}.wav"
            write_wav(target, clip, INPUT_RATE)
            print(target, round(len(clip) / INPUT_RATE, 2), "s")
    return 0


def command_run(args):
    clips = load_clips(args.clips)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    sessions, results, gpu = asyncio.run(drive(args, clips, args.output_dir))
    failures = [repr(result) for result in results if isinstance(result, BaseException)]
    errors = [error for session in sessions for error in session.errors]
    rows = [row for session in sessions for row in session.rows()]
    starts = sum(name == "speech_started" for s in sessions for name, _ in s.marks)
    metadata = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "call"},
        "argv": sys.argv,
        "errors": len(errors) + len(failures),
        "error_details": errors + failures,
        "late_frames": sum(session.late_frames for session in sessions),
        "false_starts": max(0, starts - len(rows)),
    }
    with (args.output_dir / "turns.jsonl").open("x") as sink:
        sink.writelines(json.dumps(row) + "\n" for row in rows)
    summary = summarize(rows, metadata, gpu)
    (args.output_dir / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    expected = 0 if args.scenario == "idle" else args.sessions * args.conversations * args.turns
    if args.scenario == "barge-in":
        expected *= 2
    return int(bool(metadata["errors"]) or summary["answered"] != expected)


def command_summarize(args):
    """Print one line per run from its raw turns."""
    for run in args.runs:
        metadata = json.loads((run / "run.json").read_text())
        rows = [json.loads(line) for line in (run / "turns.jsonl").read_text().splitlines()]
        result = summarize(rows, metadata)
        print(
            json.dumps(
                {
                    "run": run.name,
                    "answered": f"{result['answered']}/{result['turns']}",
                    "first_audio_from_speech_end_ms": result["first_audio_from_speech_end_ms"],
                    "first_audio_from_vad_ms": result["first_audio_from_vad_ms"],
                    "underrun_turns": f"{result['turns_with_underrun']}/{result['completed']}",
                }
            )
        )
    return 0


def parser():
    root = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = root.add_subparsers(required=True)
    prepare = commands.add_parser("prepare", help="cut recordings into clips without long pauses")
    prepare.add_argument("recordings", nargs="+", type=Path)
    prepare.add_argument("--output-dir", required=True, type=Path)
    prepare.set_defaults(call=command_prepare)

    run = commands.add_parser("run", help="hold conversations and record them")
    run.add_argument("--protocol", required=True, choices=sorted(PROTOCOLS))
    run.add_argument("--url", required=True)
    run.add_argument("--model", default="qwen3-omni")
    run.add_argument("--clips", required=True, type=Path)
    run.add_argument("--output-dir", required=True, type=Path)
    run.add_argument("--scenario", choices=["turns", "barge-in", "idle"], default="turns")
    run.add_argument("--sessions", type=int, default=1)
    run.add_argument("--turns", type=int, default=5, help="turns per conversation")
    run.add_argument("--conversations", type=int, default=1, help="calls per session, in sequence")
    run.add_argument("--max-tokens", type=int, default=64, help="text tokens per reply")
    run.add_argument("--silence-ms", type=int, default=500, help="silence that ends a turn")
    run.add_argument("--noise", type=float, default=0.0, help="background noise level, 0 to 1")
    run.add_argument("--interrupt-after", type=float, default=1.5, help="seconds heard first")
    run.add_argument("--pause", type=float, default=1.0, help="seconds between turns")
    run.add_argument("--lead-in", type=float, default=1.0, help="seconds before the first turn")
    run.add_argument("--stagger", type=float, default=0.0, help="start offset per session")
    run.add_argument("--same-clip", action="store_true", help="every session speaks at once")
    run.add_argument("--idle-seconds", type=float, default=30.0)
    run.add_argument(
        "--instructions",
        default="You are a helpful voice assistant. Reply concisely and naturally.",
        help="system prompt, where the protocol accepts one",
    )
    run.set_defaults(call=command_run)

    report = commands.add_parser("summarize", help="recompute results from saved runs")
    report.add_argument("runs", nargs="+", type=Path)
    report.set_defaults(call=command_summarize)
    return root


def main():
    args = parser().parse_args()
    return args.call(args)


if __name__ == "__main__":
    raise SystemExit(main())
