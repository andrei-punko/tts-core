"""Golden normalization snapshots (text -> normalize_text_for_tts per engine)."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tts_core.text.normalize import normalize_text_for_tts  # noqa: E402


class NormalizationGoldenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.golden = json.loads(
            (ROOT / "tests" / "fixtures" / "normalize_golden.json").read_text(encoding="utf-8")
        )

    def test_normalization_matches_golden(self):
        engines = self.golden["engines"]
        cases = self.golden["cases"]
        self.assertTrue(cases)
        for item in cases:
            for engine in engines:
                with self.subTest(text=item["text"], engine=engine):
                    self.assertEqual(
                        normalize_text_for_tts(item["text"], engine),
                        item["normalized"][engine],
                    )


if __name__ == "__main__":
    unittest.main()
