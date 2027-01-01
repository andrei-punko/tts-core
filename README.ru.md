# tts-core — переиспользуемое ядро на Python для русских TTS-пайплайнов

[English](README.md) | **Русский**

[![CI](https://github.com/andrei-punko/tts-core/actions/workflows/ci.yml/badge.svg)](https://github.com/andrei-punko/tts-core/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Переиспользуемое ядро на Python для русских TTS-пайплайнов:

- нормализация текста и словарь произношения (`tts_core.text`);
- пропись русских числительных (`tts_core.text.numbers`);
- нормализация текста Silero, переопределения ударений и разбиение на фрагменты (`tts_core.text.silero`);
- граничный guard-текст, границы обрезки и обработка тишины (`tts_core.guard`);
- движки пакетного TTS, выравнивания и очистки guard-текста (`tts_core.engines`).

У пакета **нет обязательных runtime-зависимостей** (только стандартная библиотека). Тяжёлые зависимости
движков (`torch`, `qwen_tts`, `silero`, `faster_whisper`, `numpy`, `soundfile`) импортируются лениво внутри
функций движков, поэтому хелперы для текста/guard и тесты работают без GPU-пакетов. Опциональные extras
объявлены в `pyproject.toml` (`qwen`, `silero`, `align`, `clean`).

## Установка

Python 3.12+.

```bash
pip install "git+https://github.com/andrei-punko/tts-core.git@v0.1.0"
```

Для локальной разработки:

```bash
pip install -e .
```

## Использование

```python
from tts_core.text.normalize import normalize_text_for_tts
from tts_core.guard import boundary_guard_text, guarded_cut_bounds

normalize_text_for_tts("Работаем по TDD: тесты и стек.", "qwen-clone")
boundary_guard_text("Привет!", with_tail=False)
```

Обёртки запуска движков (`tts_qwen.py`, `tts_silero_batch.py`, `align_whisper.py`, `clean_qwen.py`) живут
в репозиториях-потребителях; этот пакет предоставляет функции реализации:

- `tts_core.engines.qwen`: `build_parser`, `parse_args`, `prepare_device`, `load_model`, `run_job`;
- `tts_core.engines.silero`: `parse_args`, `run_job`;
- `tts_core.engines.alignment`: `build_parser`, `load_whisper_model`, `execute_alignment`, `write_result`;
- `tts_core.engines.clean`: `parse_args`, `run_job`, `clean_segment`.

Ревизии ключей кэша и структура пайплайна остаются на стороне потребителя.

## Тесты

```bash
python -m unittest discover -s tests -p "test*.py"
```

Тесты используют только стандартную библиотеку и не требуют GPU-пакетов или моделей.
