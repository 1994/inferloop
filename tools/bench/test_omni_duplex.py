import array
import asyncio
import contextlib
import importlib.util
import json
import math
import random
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "omni_duplex", Path(__file__).with_name("omni-duplex.py")
)
duplex = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(duplex)


def tone(milliseconds, level=0.2):
    count = duplex.INPUT_RATE * milliseconds // 1000
    return array.array("h", (round(level * 32767 * math.sin(i * 0.3)) for i in range(count)))


class PlaybackTests(unittest.TestCase):
    def test_chunks_ahead_of_the_clock_play_without_a_break(self):
        played = duplex.playback([(10.0, 0.16), (10.1, 0.64), (10.7, 0.64)])
        self.assertEqual(played["underruns"], 0)
        self.assertAlmostEqual(played["end"], 10.0 + 1.44)
        self.assertAlmostEqual(played["prebuffer_ms"], 0.0)

    def test_a_late_chunk_is_one_break_and_shifts_the_rest(self):
        played = duplex.playback([(10.0, 0.16), (10.26, 0.64), (10.8, 0.64)])
        self.assertEqual(played["underruns"], 1)
        self.assertAlmostEqual(played["underrun_ms"], 100.0)
        self.assertAlmostEqual(played["prebuffer_ms"], 100.0)
        self.assertAlmostEqual(played["end"], 10.26 + 1.28)

    def test_heard_position_excludes_breaks_and_unplayed_sound(self):
        reply = duplex.Reply(1, 0.0)
        reply.chunks = [(10.0, 0.16), (10.26, 0.64)]
        self.assertEqual(reply.played_ms(10.1), 100)
        self.assertEqual(reply.played_ms(10.2), 160)
        self.assertEqual(reply.played_ms(10.36), 260)
        self.assertEqual(reply.played_ms(20.0), 800)


class ClipTests(unittest.TestCase):
    def test_recordings_are_cut_at_long_pauses_only(self):
        quiet = array.array("h", [0])
        rate = duplex.INPUT_RATE
        recording = (
            quiet * (rate // 2)
            + tone(1500)
            + quiet * (rate // 10)
            + tone(1000)
            + quiet * (rate // 2)
            + tone(1000)
        )
        clips = duplex.split_speech(recording)
        self.assertEqual([len(clip) / rate for clip in clips], [2.6])

    def test_percentiles_use_the_nearest_rank(self):
        values = list(range(1, 21))
        self.assertEqual([duplex.percentile(values, rank) for rank in (50, 95, 99)], [10, 19, 20])
        self.assertIsNone(duplex.percentile([], 50))


class WireTests(unittest.TestCase):
    args = Namespace(silence_ms=500, max_tokens=64, instructions="Be brief.")

    def test_inferloop_audio_frames_carry_the_reply(self):
        wire = duplex.Inferloop(self.args)
        event = wire.decode(duplex.INFERLOOP_HEADER.pack(7, 3) + b"\x01\x00")
        self.assertEqual((event["kind"], event["reply"], event["pcm"]), ("audio", 7, b"\x01\x00"))

    def test_sglang_events_map_to_the_same_kinds(self):
        wire = duplex.Sglang(self.args)
        first, second = wire.audio(b"\x00\x00"), wire.audio(b"\x00\x00")
        self.assertEqual([first["sglang"]["seq"], second["sglang"]["seq"]], [0, 1])
        event = wire.decode(
            json.dumps(
                {
                    "type": "response.output_audio.delta",
                    "response_id": "r",
                    "item_id": "i",
                    "delta": "AQA=",
                }
            )
        )
        self.assertEqual((event["kind"], event["reply"], event["pcm"]), ("audio", "r", b"\x01\x00"))
        self.assertNotIn("delta", event["raw"])
        done = wire.decode(
            json.dumps({"type": "response.done", "response": {"id": "r", "status": "cancelled"}})
        )
        self.assertEqual((done["kind"], done["reply"], done["reason"]), ("done", "r", "cancelled"))


class SummaryTests(unittest.TestCase):
    def session(self, directory):
        args = Namespace(protocol="inferloop", silence_ms=500, max_tokens=64)
        return duplex.Session(0, args, [("a.wav", b"")], lambda event: None, Path(directory))

    def test_latency_is_reported_from_speech_end_and_from_the_turn_decision(self):
        with tempfile.TemporaryDirectory() as directory:
            session = self.session(directory)
            reply = duplex.Reply(1, 11.52)
            reply.chunks = [(11.7, 0.16), (11.9, 0.64)]
            reply.pcm += tone(200).tobytes()
            reply.first_text, reply.done = 11.6, 11.9
            row = {
                "session": 0,
                "turn": 0,
                "recovery": False,
                "speech_end": 11.0,
                "speech_stopped": 11.5,
            }
            measured = session.measure(row, reply)
            silent = {**row, "turn": 1}
        metadata = {"scenario": "turns", "protocol": "inferloop", "sessions": 1}
        summary = duplex.summarize([measured, silent], metadata)
        self.assertEqual((summary["turns"], summary["answered"]), (2, 1))
        self.assertEqual(summary["first_audio_from_speech_end_ms"]["p50"], 700.0)
        self.assertEqual(summary["first_audio_from_vad_ms"]["p50"], 200.0)
        self.assertEqual(summary["underruns"], 1)
        self.assertEqual(summary["real_time_factor_x1000"]["p50"], 250.0)
        self.assertEqual(summary["audible_frames_min"], 1.0)

    def test_only_replies_still_being_generated_count_as_cancelled(self):
        row = {"recovery": False, "interrupt_onset": 1.0, "interrupt_detected": 1.06}
        rows = [
            {**row, "generating_at_interrupt": True, "interrupt_done": 1.07},
            {**row, "generating_at_interrupt": False, "interrupt_done": 0.5},
            # Ended by itself between the first word of the caller and its detection.
            {**row, "generating_at_interrupt": True, "interrupt_done": 1.03},
        ]
        metadata = {"scenario": "barge-in", "protocol": "inferloop", "sessions": 1}
        summary = duplex.summarize(rows, metadata)
        self.assertEqual(summary["interrupt_detect_ms"]["n"], 3)
        self.assertEqual(summary["interrupted_while_generating"], 1)
        self.assertEqual(
            (summary["interrupt_cancel_ms"]["n"], summary["interrupt_cancel_ms"]["p50"]), (1, 10.0)
        )


class SessionTests(unittest.TestCase):
    def session(self, noise):
        args = Namespace(noise=noise, protocol="inferloop", url="ws://unused")
        session = duplex.Session.__new__(duplex.Session)
        session.args, session.random = args, random.Random(1)
        return session

    def test_loud_background_noise_stays_in_range(self):
        frame = self.session(2.0).background()
        self.assertEqual(len(frame), duplex.FRAME_SAMPLES * duplex.SAMPLE_BYTES)

    def test_a_closed_connection_stops_the_script(self):
        session = self.session(0)
        stopped = []

        async def forever(*_):
            await asyncio.sleep(3600)

        async def script():
            try:
                await forever()
            finally:
                stopped.append(True)

        async def closes(_socket):
            await asyncio.sleep(0.01)

        async def ready(*_):
            return True

        @contextlib.asynccontextmanager
        async def connect(*_args, **_options):
            yield None

        session.wire = Namespace(opening=list)
        session.ready, session.errors = asyncio.Event(), []
        session.until, session.script = ready, script
        session.listen, session.microphone, session.player = closes, forever, forever

        async def run():
            await session.run(connect)
            # Before the event loop's own clean-up could cancel a leaked script.
            return list(stopped)

        self.assertEqual(asyncio.run(run()), [True])
        self.assertEqual(len(session.errors), 1)


if __name__ == "__main__":
    unittest.main()
