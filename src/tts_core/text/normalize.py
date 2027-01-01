"""Engine-aware TTS text normalization: pronunciation rules first, then numbers."""
from __future__ import annotations

from .numbers import normalize_numbers
from .pronunciation import apply_pronunciation_rules, rules_for_engine


def normalize_text_for_tts(text: str, engine: str = "qwen-clone") -> str:
    """Engine-agnostic text normalization sent to TTS (lexical layer + numbers)."""
    return normalize_numbers(apply_pronunciation_rules(text, rules_for_engine(engine)))
