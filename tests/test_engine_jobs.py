import contextlib
import io
import json
import math
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tts_core.common import RequestCancelled  # noqa: E402
from tts_core.engines.clean import (  # noqa: E402
    CLEAN_REV,
    clean_segment,
    parse_args as clean_parse_args,
    run_job as clean_run_job,
)
from tts_core.engines.qwen import (  # noqa: E402
    DEFAULT_INSTRUCT,
    parse_args as qwen_parse_args,
    run_job as qwen_run_job,
)
from tts_core.guard import boundary_guard_text  # noqa: E402


class FakeArray:
    """Minimal 1-D array for exercising clean_segment without numpy installed."""

    def __init__(self, data):
        self.data = [float(value) for value in data]

    @property
    def ndim(self):
        return 1

    def __len__(self):
        return len(self.data)

    def __iter__(self):
        return iter(self.data)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return FakeArray(self.data[key])
        return self.data[key]

    def __setitem__(self, key, value):
        if isinstance(key, slice):
            self.data[key] = [float(item) for item in value]
        else:
            self.data[key] = float(value)

    def __pow__(self, power):
        return FakeArray([value**power for value in self.data])

    def __imul__(self, other):
        values = list(other)
        if len(values) != len(self.data):
            raise ValueError("shape mismatch")
        self.data = [left * right for left, right in zip(self.data, values)]
        return self

    def copy(self):
        return FakeArray(self.data)


def _make_fake_numpy():
    module = types.ModuleType("numpy")
    module.float32 = float

    def mean(value):
        values = list(value)
        return sum(values) / len(values)

    def sqrt(value):
        return math.sqrt(value)

    def log10(value):
        return math.log10(value)

    def linspace(start, stop, num, endpoint=True, dtype=None):
        del dtype
        if num <= 0:
            return FakeArray([])
        if num == 1:
            return FakeArray([start])
        denominator = num - 1 if endpoint else num
        return FakeArray([start + (stop - start) * index / denominator for index in range(num)])

    module.mean = mean
    module.sqrt = sqrt
    module.log10 = log10
    module.linspace = linspace
    return module


@contextlib.contextmanager
def _fake_audio_modules(wave, sample_rate):
    fake_sf = types.ModuleType("soundfile")
    written = {}

    def read(path, dtype=None):
        del dtype
        if not Path(path).exists():
            raise FileNotFoundError(path)
        return FakeArray(wave), sample_rate

    def write(path, array, sr, subtype=None):
        written["sample_rate"] = sr
        written["array"] = list(array)
        written["subtype"] = subtype
        Path(path).write_text("wav", encoding="utf-8")

    fake_sf.read = read
    fake_sf.write = write
    with mock.patch.dict(sys.modules, {"numpy": _make_fake_numpy(), "soundfile": fake_sf}):
        yield written


def _fake_qwen_modules():
    fake_torch = types.ModuleType("torch")
    fake_sf = types.ModuleType("soundfile")

    def write(path, wav, sr, subtype=None):
        del wav, sr, subtype
        Path(path).write_text("wav", encoding="utf-8")

    fake_sf.write = write
    return {"torch": fake_torch, "soundfile": fake_sf}


class FakeQwenModel:
    def __init__(self, fail_above_batch=None):
        self.fail_above_batch = fail_above_batch
        self.calls = []

    def get_supported_speakers(self):
        return ["Ryan"]

    def generate_custom_voice(self, *, text, language, speaker, instruct, **gen_kwargs):
        self.calls.append(
            {
                "text": list(text),
                "language": list(language),
                "speaker": list(speaker),
                "instruct": list(instruct),
                "gen_kwargs": dict(gen_kwargs),
            }
        )
        if self.fail_above_batch is not None and len(text) > self.fail_above_batch:
            raise RuntimeError("CUDA out of memory")
        return [[0.1] * 160 for _ in text], 16000


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


FULL_GUARD_WORDS = [
    {"text": "Проверка", "startMs": 0, "endMs": 200},
    {"text": "звука.", "startMs": 200, "endMs": 400},
    {"text": "Первое", "startMs": 700, "endMs": 900},
    {"text": "слово", "startMs": 900, "endMs": 1500},
    {"text": "Запись", "startMs": 1700, "endMs": 1850},
    {"text": "окончена.", "startMs": 1850, "endMs": 2000},
]

# 1000 Hz: 1 sample == 1 ms. Speech/silence layout deliberately differs from
# Whisper word edges so the silence-boundary trimming path is exercised.
FULL_GUARD_WAVE = [0.4] * 450 + [0.0] * 270 + [0.4] * 780 + [0.0] * 300 + [0.4] * 200


def _full_clean_segment(root: Path):
    audio = root / "raw.wav"
    audio.write_text("source", encoding="utf-8")
    alignment = root / "align.json"
    _write_json(alignment, {"mode": "per-segment", "words": FULL_GUARD_WORDS})
    return {
        "id": "s1",
        "audio": str(audio),
        "alignment": str(alignment),
        "output": str(root / "clean.wav"),
        "outAlignment": str(root / "clean.json"),
        "text": "Первое слово",
        "tailGuard": True,
    }


class QwenRunJobTests(unittest.TestCase):
    def test_run_job_applies_guards_and_records_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job_path = root / "job.json"
            out_dir = root / "out"
            segments = [
                {"id": "guarded", "text": "Первое предложение.", "boundaryGuard": True, "guardTail": True},
                {"id": "plain", "text": "  Второе предложение без guard.  ", "boundaryGuard": False},
                {"id": "last", "text": "Последняя фраза!", "boundaryGuard": True, "guardTail": False},
            ]
            _write_json(job_path, {"segments": segments})
            args = qwen_parse_args(
                [
                    "--mode",
                    "custom",
                    "--model",
                    "models/QwenTest",
                    "--speaker",
                    "Ryan",
                    "--job",
                    str(job_path),
                    "--out-dir",
                    str(out_dir),
                    "--batch-size",
                    "2",
                ]
            )
            model = FakeQwenModel()
            with mock.patch.dict(sys.modules, _fake_qwen_modules()), redirect_stdout(io.StringIO()):
                result = qwen_run_job(
                    args,
                    model,
                    device_obj=object(),
                    device_name="cpu",
                    use_cuda=False,
                    load_s=0.5,
                )

            expected_texts = [
                boundary_guard_text(seg["text"], with_tail=seg.get("guardTail", True))
                if seg.get("boundaryGuard")
                else seg["text"].strip()
                for seg in segments
            ]
            all_texts = [text for call in model.calls for text in call["text"]]
            self.assertCountEqual(all_texts, expected_texts)
            for call in model.calls:
                self.assertEqual(call["language"], ["Russian"] * len(call["text"]))
                self.assertEqual(call["speaker"], ["Ryan"] * len(call["text"]))
                self.assertEqual(call["instruct"], [DEFAULT_INSTRUCT] * len(call["text"]))

            self.assertEqual(result["batchSize"], 2)
            self.assertEqual(result["batchPlan"], [2, 1])
            self.assertEqual([batch["size"] for batch in result["batches"]], [2, 1])
            self.assertEqual(set(result["segments"]), {seg["id"] for seg in segments})
            for info in result["segments"].values():
                self.assertTrue((out_dir / info["file"]).is_file())
            self.assertTrue((out_dir / "result.json").is_file())
            self.assertEqual(json.loads((out_dir / "result.json").read_text(encoding="utf-8")), result)

    def test_run_job_splits_batch_on_oom(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job_path = root / "job.json"
            out_dir = root / "out"
            segments = [
                {"id": "a", "text": "Первый сегмент."},
                {"id": "b", "text": "Второй сегмент."},
                {"id": "c", "text": "Третий сегмент."},
            ]
            _write_json(job_path, {"segments": segments})
            args = qwen_parse_args(
                [
                    "--mode",
                    "custom",
                    "--model",
                    "models/QwenTest",
                    "--speaker",
                    "Ryan",
                    "--job",
                    str(job_path),
                    "--out-dir",
                    str(out_dir),
                    "--batch-size",
                    "3",
                ]
            )
            model = FakeQwenModel(fail_above_batch=1)
            with mock.patch.dict(sys.modules, _fake_qwen_modules()), redirect_stdout(io.StringIO()):
                result = qwen_run_job(
                    args,
                    model,
                    device_obj=object(),
                    device_name="cpu",
                    use_cuda=False,
                    load_s=0.0,
                )

            # 3 fails and splits into 1 + 2; 2 fails and splits into 1 + 1.
            self.assertEqual([len(call["text"]) for call in model.calls], [3, 1, 2, 1, 1])
            self.assertEqual([batch["size"] for batch in result["batches"]], [1, 1, 1])
            self.assertEqual(set(result["segments"]), {"a", "b", "c"})
            for info in result["segments"].values():
                self.assertTrue((out_dir / info["file"]).is_file())

    def test_run_job_honors_explicit_empty_instruct(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job_path = root / "job.json"
            _write_json(job_path, {"segments": [{"id": "a", "text": "Текст."}]})
            args = qwen_parse_args(
                [
                    "--mode",
                    "custom",
                    "--model",
                    "models/QwenTest",
                    "--speaker",
                    "Ryan",
                    "--job",
                    str(job_path),
                    "--out-dir",
                    str(root / "out"),
                    "--instruct",
                    "",
                ]
            )
            model = FakeQwenModel()
            with mock.patch.dict(sys.modules, _fake_qwen_modules()), redirect_stdout(io.StringIO()):
                qwen_run_job(args, model, object(), "cpu", False, 0.0)
            self.assertEqual(model.calls[0]["instruct"], [""])

    def test_run_job_cancellation_stops_before_synthesis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            args = qwen_parse_args(
                [
                    "--mode",
                    "custom",
                    "--model",
                    "models/QwenTest",
                    "--speaker",
                    "Ryan",
                    "--job",
                    str(root / "missing-job.json"),
                    "--out-dir",
                    str(out_dir),
                ]
            )
            with mock.patch.dict(sys.modules, _fake_qwen_modules()):
                with self.assertRaises(RequestCancelled):
                    qwen_run_job(args, FakeQwenModel(), object(), "cpu", False, 0.0, cancel=lambda: True)
            self.assertFalse((out_dir / "result.json").exists())


class CleanSegmentTests(unittest.TestCase):
    def test_clean_segment_full_guard_writes_audio_words_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seg = _full_clean_segment(root)
            with _fake_audio_modules(FULL_GUARD_WAVE, 1000) as written:
                result = clean_segment(seg, clean_rev=CLEAN_REV)

            self.assertEqual(
                result,
                {"ok": True, "durationMs": 1090, "cutStartMs": 650, "cutEndMs": 1740, "wer": 0.0},
            )
            self.assertEqual(written["sample_rate"], 1000)
            self.assertEqual(len(written["array"]), 1090)
            self.assertEqual(written["array"][0], 0.0)
            self.assertEqual(written["array"][100], 0.4)
            self.assertEqual(written["array"][-1], 0.0)
            self.assertTrue(Path(seg["output"]).is_file())
            self.assertEqual(list(root.glob("*.tmp-*")), [])

            cleaned = json.loads(Path(seg["outAlignment"]).read_text(encoding="utf-8"))
            self.assertEqual(cleaned["mode"], "per-segment")
            self.assertEqual(cleaned["expected"], "Первое слово")
            self.assertEqual(cleaned["durationMs"], 1090)
            self.assertEqual(cleaned["recognized"], "Первое слово")
            self.assertEqual(cleaned["wer"], 0.0)
            self.assertEqual(
                cleaned["words"],
                [
                    {"text": "Первое", "startMs": 50, "endMs": 250},
                    {"text": "слово", "startMs": 250, "endMs": 850},
                ],
            )
            self.assertEqual(
                cleaned["boundaryGuard"],
                {
                    "cleanRev": 4,
                    "guardMode": "full",
                    "sourceDurationMs": 2000,
                    "cutStartMs": 650,
                    "cutEndMs": 1740,
                    "timingStartMs": 580,
                    "headSilenceTrimMs": 70,
                    "timingEndMs": 1680,
                    "tailSilenceExtensionMs": 60,
                },
            )

    def test_clean_segment_head_only_guard_keeps_natural_ending(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "raw.wav"
            audio.write_text("source", encoding="utf-8")
            alignment = root / "align.json"
            _write_json(
                alignment,
                {
                    "words": [
                        {"text": "Проверка", "startMs": 0, "endMs": 200},
                        {"text": "звука.", "startMs": 200, "endMs": 400},
                        {"text": "Последняя", "startMs": 600, "endMs": 900},
                        {"text": "фраза!", "startMs": 900, "endMs": 1500},
                    ]
                },
            )
            seg = {
                "id": "last",
                "audio": str(audio),
                "alignment": str(alignment),
                "output": str(root / "clean.wav"),
                "outAlignment": str(root / "clean.json"),
                "text": "Последняя фраза!",
                "tailGuard": False,
            }
            wave = [0.4] * 450 + [0.0] * 270 + [0.4] * 1080
            with _fake_audio_modules(wave, 1000) as written:
                result = clean_segment(seg, clean_rev=CLEAN_REV)

            self.assertEqual(
                result,
                {"ok": True, "durationMs": 1240, "cutStartMs": 560, "cutEndMs": 1800, "wer": 0.0},
            )
            self.assertEqual(len(written["array"]), 1240)
            cleaned = json.loads(Path(seg["outAlignment"]).read_text(encoding="utf-8"))
            self.assertEqual(
                cleaned["words"],
                [
                    {"text": "Последняя", "startMs": 40, "endMs": 340},
                    {"text": "фраза!", "startMs": 340, "endMs": 940},
                ],
            )
            self.assertEqual(cleaned["boundaryGuard"]["guardMode"], "head-only")
            self.assertEqual(cleaned["boundaryGuard"]["cutEndMs"], 1800)
            self.assertEqual(cleaned["boundaryGuard"]["tailSilenceExtensionMs"], 0)

    def test_run_job_reports_failures_per_segment_and_preserves_clean_rev(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = _full_clean_segment(root)
            bad = {
                "id": "bad",
                "audio": str(root / "missing.wav"),
                "alignment": str(root / "missing.json"),
                "output": str(root / "bad-clean.wav"),
                "outAlignment": str(root / "bad-clean.json"),
                "text": "Недостающий сегмент.",
            }
            job_path = root / "job.json"
            _write_json(job_path, {"cleanRev": 2, "segments": [good, bad]})
            result_path = root / "result.json"
            with _fake_audio_modules(FULL_GUARD_WAVE, 1000), redirect_stdout(io.StringIO()):
                result = clean_run_job(clean_parse_args(["--job", str(job_path), "--out", str(result_path)]))

            self.assertTrue(result["segments"]["s1"]["ok"])
            self.assertFalse(result["segments"]["bad"]["ok"])
            self.assertTrue(result["segments"]["bad"]["error"].startswith("FileNotFoundError:"))
            self.assertEqual(json.loads(result_path.read_text(encoding="utf-8")), result)
            cleaned = json.loads(Path(good["outAlignment"]).read_text(encoding="utf-8"))
            self.assertEqual(cleaned["boundaryGuard"]["cleanRev"], 2)


if __name__ == "__main__":
    unittest.main()
