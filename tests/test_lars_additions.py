"""Tests for the lars-branch additions: ElevenLabs voice, Scene pause / End hold, NVIDIA env. Offline (no API calls)."""
import json, os, subprocess, sys, tempfile, unittest
from unittest import mock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "skills", "video-explainer", "scripts"))

import common
import narrate


def _mp3(path, seconds=1.0):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=frequency=220:duration={seconds}",
                    "-ac", "1", "-c:a", "libmp3lame", path], check=True)


class FakeResponse:
    def __init__(self, data):
        self.data = data
    def read(self):
        return self.data
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False


class TestElevenLabs(unittest.TestCase):
    def test_resolve_voice(self):
        sd = lambda v: {"settings": {"voice": v}, "narration": {"s01": "x"}}
        with mock.patch.object(common, "setting", lambda s, k, d=None: s["settings"].get(k, d)):
            self.assertEqual(common.resolve_voice(sd("elevenlabs")), ("elevenlabs", common.ELEVENLABS_DEFAULT_VOICE))
            self.assertEqual(common.resolve_voice(sd("elevenlabs:abc123")), ("elevenlabs", "abc123"))
            self.assertEqual(common.resolve_voice(sd("kokoro:af_heart")), ("kokoro", "af_heart"))

    def test_key_from_settings_file_and_gemini_unaffected(self):
        with tempfile.TemporaryDirectory() as d:
            env = os.path.join(d, ".env")
            open(env, "w").write("GEMINI_API_KEY=g-key\nELEVENLABS_API_KEY='e-key'\n")
            with mock.patch.object(common, "SETTINGS_ENV", env), mock.patch.dict(os.environ, {}, clear=False):
                for v in ("ELEVENLABS_API_KEY", "XI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
                    os.environ.pop(v, None)
                self.assertEqual(common.elevenlabs_key(), "e-key")
                self.assertEqual(common.settings_key(), "g-key")

    def test_synth_sends_request_and_writes_wav(self):
        with tempfile.TemporaryDirectory() as d:
            mp3, out = os.path.join(d, "a.mp3"), os.path.join(d, "out.wav")
            _mp3(mp3, 1.2)
            seen = {}
            def fake_urlopen(req, timeout=0):
                seen["url"], seen["key"] = req.full_url, req.get_header("Xi-api-key")
                seen["body"] = json.loads(req.data)
                return FakeResponse(open(mp3, "rb").read())
            with mock.patch.object(narrate, "elevenlabs_key", lambda: "secret"), \
                 mock.patch.object(narrate.urllib.request, "urlopen", fake_urlopen):
                narrate.synth_elevenlabs("Hello there.", "voice42", "eleven_multilingual_v2", 2.0, out)
            self.assertIn("/text-to-speech/voice42", seen["url"])
            self.assertEqual(seen["key"], "secret")
            self.assertEqual(seen["body"]["model_id"], "eleven_multilingual_v2")
            self.assertEqual(seen["body"]["voice_settings"]["speed"], 1.2)   # clamped to ElevenLabs' range
            pcm, _ = narrate.read_wav_mono(out)
            self.assertAlmostEqual(len(pcm) / narrate.SR, 1.2, delta=0.1)

    def test_missing_key_dies_without_request(self):
        with mock.patch.object(narrate, "elevenlabs_key", lambda: None), \
             mock.patch.object(narrate.urllib.request, "urlopen", side_effect=AssertionError("no request expected")):
            with self.assertRaises(SystemExit):
                narrate.synth_elevenlabs("x", "v", "m", 1.0, "/tmp/never.wav")


class TestPauseAndHold(unittest.TestCase):
    def test_tail_padding(self):
        with tempfile.TemporaryDirectory() as d:
            mp3 = os.path.join(d, "a.mp3"); _mp3(mp3, 1.0)
            base, held = os.path.join(d, "b.wav"), os.path.join(d, "h.wav")
            narrate.trim_and_pad_scene(mp3, base, is_last=True)
            narrate.trim_and_pad_scene(mp3, held, is_last=True, tail_s=3.0)
            lb = len(narrate.read_wav_mono(base)[0]) / narrate.SR
            lh = len(narrate.read_wav_mono(held)[0]) / narrate.SR
            self.assertAlmostEqual(lh - lb, 3.0 - 0.45, delta=0.05)


class TestNvidiaEnv(unittest.TestCase):
    def test_opt_out(self):
        with mock.patch.dict(os.environ, {"VIDEO_EXPLAINER_GPU": "default"}):
            common._NVIDIA = None
            self.assertFalse(common.nvidia_gpu())
            self.assertNotIn("__EGL_VENDOR_LIBRARY_FILENAMES", common.hf_env())
        common._NVIDIA = None


if __name__ == "__main__":
    unittest.main()
