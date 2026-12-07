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


class TestPronunciationAndSnap(unittest.TestCase):
    def test_tts_text_whole_words_only(self):
        pr = [("OverSight", "oversight")]
        self.assertEqual(common.tts_text("Det er OverSight.", pr), "Det er oversight.")
        self.assertEqual(common.tts_text("OverSighted OverSight", pr), "OverSighted oversight")
        self.assertEqual(common.tts_text("no change", []), "no change")

    def test_parse_pronunciation_section(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "script.md")
            open(p, "w").write("# t\n\nMode: motion\nVoice: none\n\n## Narration\n- s01: Hej OverSight.\n\n"
                               "## Scenes\n| id | start | end | visual |\n|---|---|---|---|\n| s01 | 0 | 2 | title: Hej |\n\n"
                               "## Pronunciation\n- OverSight -> oversight\n")
            self.assertEqual(common.parse_script(p)["pronounce"], [("OverSight", "oversight")])

    def test_snap_keeps_script_text_and_asr_timing(self):
        asr = [{"text": "Hvem", "start": 0.0, "end": 0.3}, {"text": "sidder", "start": 0.31, "end": 0.7},
               {"text": "med", "start": 0.71, "end": 0.85}, {"text": "IRP-systemet", "start": 0.87, "end": 1.8},
               {"text": "nu,", "start": 1.91, "end": 2.1}]
        out = common.snap_words_to_script(asr, "Hvem sidder med ERP-systemet nu?")
        self.assertEqual([w["text"] for w in out], ["Hvem", "sidder", "med", "ERP-systemet", "nu?"])
        self.assertEqual((out[3]["start"], out[3]["end"]), (0.87, 1.8))   # misheard word keeps its timing

    def test_snap_split_merge_and_dash(self):
        asr = [{"text": "en", "start": 1.0, "end": 1.2}, {"text": "afvi", "start": 1.2, "end": 1.5},
               {"text": "velse", "start": 1.5, "end": 1.9}, {"text": "ikke", "start": 2.2, "end": 2.4}]
        out = common.snap_words_to_script(asr, "én afvigelse – ikke")
        self.assertEqual([w["text"] for w in out], ["én", "afvigelse", "ikke"])   # dash dropped, fragments merged
        self.assertAlmostEqual(out[1]["end"], 1.9, places=3)
        self.assertTrue(all(b["start"] >= a["end"] for a, b in zip(out, out[1:])))

    def test_snap_without_asr_spreads_over_span(self):
        out = common.snap_words_to_script([], "Det er OverSight.", (0.1, 1.1))
        self.assertEqual([w["text"] for w in out], ["Det", "er", "OverSight."])
        self.assertAlmostEqual(out[-1]["end"], 1.1, places=3)


class TestTruePeakLimit(unittest.TestCase):
    def test_intersample_overshoot_is_limited(self):
        import re, build, numpy as np
        sr = 48000
        rng = np.random.default_rng(7)
        # Broadband noise, made loud and soft-clipped at -1.5 dBFS exactly as mix_audio does: sample peaks stay
        # at the ceiling while the true (inter-sample) peak overshoots, which is what failed QA with ElevenLabs.
        ceiling = 10 ** (-1.5 / 20)
        x = rng.standard_normal(sr * 4) * 0.6
        x = np.tanh(x / ceiling) * ceiling
        with tempfile.TemporaryDirectory() as d:
            wav = os.path.join(d, "mix.wav")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-", "-ac", "2", wav],
                           input=x.astype(np.float32).tobytes(), check=True)
            build.true_peak_limit(wav)
            err = subprocess.run(["ffmpeg", "-i", wav, "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
            tp = float(re.findall(r"Peak:\s+(-?[\d.]+)\s+dBFS", err)[-1])
            self.assertLessEqual(tp, build.TRUE_PEAK_DB + 0.3)


if __name__ == "__main__":
    unittest.main()
