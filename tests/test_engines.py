import io
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


class EngineModuleTests(unittest.TestCase):
    def test_imports_are_lazy(self):
        code = """
import sys
sys.path.insert(0, "src")
import tts_core.common
import tts_core.guard
import tts_core.text.normalize
import tts_core.text.numbers
import tts_core.text.pronunciation
import tts_core.text.silero
import tts_core.engines.alignment
import tts_core.engines.clean
import tts_core.engines.qwen
import tts_core.engines.silero
heavy = ["torch", "numpy", "soundfile", "silero", "faster_whisper", "qwen_tts"]
loaded = [m for m in heavy if m in sys.modules]
assert not loaded, loaded
"""
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT),
            capture_output=True,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        self.assertEqual(res.returncode, 0, res.stderr.decode("utf-8", errors="replace"))

    def test_qwen_parser_and_instruct_default(self):
        from tts_core.engines.qwen import DEFAULT_INSTRUCT, parse_args

        self.assertIn("Спокойный", DEFAULT_INSTRUCT)
        args = parse_args(["--mode", "custom", "--model", "m", "--job", "j.json", "--out-dir", "out"])
        self.assertEqual(args.mode, "custom")
        self.assertEqual(args.language, "Russian")
        self.assertEqual(args.dtype, "bf16")
        self.assertEqual(args.batch_size, 1)
        self.assertIsNone(args.instruct)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--mode", "bad", "--model", "m", "--job", "j", "--out-dir", "o"])

    def test_silero_parser(self):
        from tts_core.engines.silero import parse_args

        args = parse_args(["--job", "j.json", "--out-dir", "out"])
        self.assertEqual(args.speaker, "xenia")
        self.assertEqual(args.sample_rate, 48000)
        self.assertFalse(args.auto_accents)
        args = parse_args(["--job", "j.json", "--out-dir", "out", "--auto-accents", "--speaker", "baya"])
        self.assertTrue(args.auto_accents)
        self.assertEqual(args.speaker, "baya")

    def test_alignment_parser_env_defaults(self):
        from tts_core.engines.alignment import build_parser

        with mock.patch.dict(os.environ, {"ALIGN_MODE": "per-segment", "ALIGN_BATCH_SIZE": "4"}, clear=False):
            args = build_parser().parse_args(["--model", "m", "--job", "j", "--out", "o"])
        self.assertEqual(args.mode, "per-segment")
        self.assertEqual(args.batch_size, 4)
        self.assertEqual(args.language, "ru")
        self.assertEqual(args.device, "cuda:0")
        self.assertEqual(args.compute_type, None)

    def test_clean_rev_and_parser(self):
        from tts_core.engines.clean import CLEAN_REV, parse_args

        self.assertEqual(CLEAN_REV, 4)
        args = parse_args(["--job", "j.json", "--out", "o.json"])
        self.assertEqual(args.job, "j.json")
        self.assertEqual(args.out, "o.json")


if __name__ == "__main__":
    unittest.main()
