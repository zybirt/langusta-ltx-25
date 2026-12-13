"""CPU-only regression tests for Langusta external audio and legacy requests."""
import base64
import io
import json
import os
import sys
import tempfile
import types
import unittest
import urllib.error
import wave
from pathlib import Path
from unittest.mock import patch

sys.modules.setdefault("runpod", types.ModuleType("runpod"))
import handler as h


def graph():
    return {
        "724": {"class_type": "LTXDirector", "inputs": {}},
        "147:18": {"class_type": "LTXVConcatAVLatent", "inputs": {"audio_latent": ["old", 1]}},
        "148:2": {"class_type": "CreateVideo", "inputs": {"audio": ["old", 0]}},
    }


def job(**kwargs):
    return dict({"images": ["image"], "prompt": "The receptionist speaks.",
                 "audio_url": "https://langusta.app/dialogue.wav"}, **kwargs)


class AudioTests(unittest.TestCase):
    def test_legacy_is_unchanged(self):
        old = {"images": ["image"], "params": {"724:timeline_data": "{}"}}
        result, audio = h._prepare_director_audio(old, graph())
        self.assertIs(result, old)
        self.assertIsNone(audio)

    def test_auto_duration_and_timeline(self):
        g = graph()
        j = job()
        with patch.object(h, "_read_audio_source", return_value=b"recording"), \
             patch.object(h, "_audio_seconds", return_value=2.057):
            prepared, audio = h._prepare_director_audio(j, g)
        self.assertNotIn("seconds", j)
        self.assertEqual(prepared["seconds"], 65 / 24)
        self.assertEqual(audio["start"], 6)
        self.assertEqual(audio["length"], 50)
        self.assertEqual(base64.b64decode(audio["audioB64"]), b"recording")
        with patch.object(h, "_upload", return_value="image.png"), \
             patch.object(h, "_media_bytes", return_value=b"image"):
            h._build_director_timeline(g, prepared, audio)
        inputs = g["724"]["inputs"]
        td = json.loads(inputs["timeline_data"])
        self.assertEqual(inputs["duration_frames"], 65)
        self.assertEqual(inputs["end_frame"], 65)
        self.assertEqual(inputs["duration_seconds"], 65 / 24)
        self.assertEqual(td["normalDurationFrames"], 65)
        self.assertEqual(td["segments"][0]["length"], 65)
        self.assertFalse(inputs["inpaint_audio"])
        self.assertTrue(inputs["use_custom_audio"])
        self.assertFalse(inputs["enhance"])
        self.assertEqual(inputs["custom_width"], 768)
        self.assertEqual(inputs["custom_height"], 1344)
        self.assertEqual(td["audioSegments"][0]["length"], 50)
        self.assertEqual(td["segments"][0]["imageFile"], "image.png")
        self.assertEqual(g["147:18"]["inputs"]["audio_latent"], ["724", 3])
        self.assertEqual(g["148:2"]["inputs"]["audio"], ["724", 7])

    def test_short_recordings(self):
        for duration, frames in [(1, 41), (2, 65), (2.057, 65), (3, 89), (4, 113)]:
            with self.subTest(duration=duration), \
                 patch.object(h, "_read_audio_source", return_value=b"recording"), \
                 patch.object(h, "_audio_seconds", return_value=duration):
                prepared, audio = h._prepare_director_audio(job(auto_duration=True), graph())
                self.assertEqual(round(prepared["seconds"] * 24), frames)
                self.assertEqual((frames - 1) % 8, 0)
                self.assertGreaterEqual(frames - audio["start"] - audio["length"], 6)

    def test_custom_pauses_and_fractional_duration(self):
        with patch.object(h, "_read_audio_source", return_value=b"recording"), \
             patch.object(h, "_audio_seconds", return_value=2.057):
            prepared, audio = h._prepare_director_audio(
                job(audio_start=0, audio_end_padding=0), graph())
            self.assertEqual(round(prepared["seconds"] * 24), 57)
            self.assertEqual(audio["start"], 0)
            prepared, audio = h._prepare_director_audio(
                job(audio_start=0.1, audio_end_padding=0.5), graph())
            self.assertEqual(audio["start"], 3)
            self.assertEqual(round(prepared["seconds"] * 24), 65)
            prepared, _ = h._prepare_director_audio(job(seconds=3.1), graph())
            self.assertEqual(round(prepared["seconds"] * 24), 81)
            with self.assertRaises(ValueError):
                h._prepare_director_audio(job(seconds=2.5), graph())

    def test_invalid_padding(self):
        for value in [-0.1, 5.1, float("nan"), float("inf")]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                h._prepare_director_audio(job(audio_end_padding=value), graph())

    def test_reject_truncation(self):
        with patch.object(h, "_read_audio_source", return_value=b"recording"), \
             patch.object(h, "_audio_seconds", return_value=7):
            with self.assertRaises(ValueError):
                h._prepare_director_audio(job(seconds=5), graph())

    def test_reject_other_workflow(self):
        with self.assertRaises(ValueError):
            h._prepare_director_audio(job(), {})

    def test_url_allowlist(self):
        with patch.dict(os.environ, {"LANGUSTA_AUDIO_HOSTS": "langusta.app"}):
            for url in ["http://langusta.app/a.wav", "https://other.invalid/a.wav",
                        "https://langusta.app@other.invalid/a.wav", "https://langusta.app:8080/a.wav"]:
                with self.subTest(url=url), self.assertRaises(ValueError):
                    h._read_audio_source({"audio_url": url})

    def test_two_sources_rejected(self):
        with self.assertRaises(ValueError):
            h._read_audio_source(job(audio_file="a.wav"))

    def test_local_file_and_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "audio"
            root.mkdir()
            (root / "a.wav").write_bytes(b"recording")
            (Path(tmp) / "outside.wav").write_bytes(b"outside")
            with patch.dict(os.environ, {"LANGUSTA_AUDIO_DIR": str(root)}):
                self.assertEqual(h._read_audio_source({"audio_file": "a.wav"}), b"recording")
                with self.assertRaises(ValueError):
                    h._read_audio_source({"audio_file": "../outside.wav"})

    def test_retry(self):
        with patch.object(h.time, "sleep"), patch.object(
            h.urllib.request, "urlopen", side_effect=[urllib.error.URLError("temporary"), io.BytesIO(b"ok")]
        ) as request:
            self.assertEqual(h._media_bytes("https://langusta.app/a.png"), b"ok")
            self.assertEqual(request.call_count, 2)

    def test_wav_duration(self):
        try:
            import av
        except ImportError:
            self.skipTest("PyAV unavailable")
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(b"\x00\x00" * 48000)
        self.assertAlmostEqual(h._audio_seconds(buf.getvalue()), 2.0, places=3)


if __name__ == "__main__":
    unittest.main()
