# tts-core — reusable Python core for Russian TTS pipelines

**English** | [Русский](README.ru.md)

[![CI](https://github.com/andrei-punko/tts-core/actions/workflows/ci.yml/badge.svg)](https://github.com/andrei-punko/tts-core/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Reusable Python core for Russian TTS pipelines:

- text normalization and pronunciation dictionary (`tts_core.text`);
- Russian number spelling (`tts_core.text.numbers`);
- Silero text normalization, stress overrides and chunking (`tts_core.text.silero`);
- boundary guard text, cut bounds and silence handling (`tts_core.guard`);
- batch TTS, alignment and guard cleanup engines (`tts_core.engines`).

The package has **no required runtime dependencies** (standard library only). Heavy engine dependencies
(`torch`, `qwen_tts`, `silero`, `faster_whisper`, `numpy`, `soundfile`) are imported lazily inside engine
functions, so text/guard helpers and tests work without GPU packages. Optional extras are declared in
`pyproject.toml` (`qwen`, `silero`, `align`, `clean`).

## Install

Python 3.12+.

```bash
pip install "git+https://github.com/andrei-punko/tts-core.git@v0.1.0"
```

For local development:

```bash
pip install -e .
```

## Usage

```python
from tts_core.text.normalize import normalize_text_for_tts
from tts_core.guard import boundary_guard_text, guarded_cut_bounds

normalize_text_for_tts("Работаем по TDD: тесты и стек.", "qwen-clone")
boundary_guard_text("Привет!", with_tail=False)
```

Engine job wrappers (`tts_qwen.py`, `tts_silero_batch.py`, `align_whisper.py`, `clean_qwen.py`) live in
consumer repositories; this package exposes the implementation functions:

- `tts_core.engines.qwen`: `build_parser`, `parse_args`, `prepare_device`, `load_model`, `run_job`;
- `tts_core.engines.silero`: `parse_args`, `run_job`;
- `tts_core.engines.alignment`: `build_parser`, `load_whisper_model`, `execute_alignment`, `write_result`;
- `tts_core.engines.clean`: `parse_args`, `run_job`, `clean_segment`.

Cache-key revisions and pipeline layout belong to the consumer.

## Tests

```bash
python -m unittest discover -s tests -p "test*.py"
```

Tests use only the standard library and do not need GPU packages or models.
