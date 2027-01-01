"""Pure shared helpers for TTS, alignment and cleanup (free of torch/qwen/soundfile imports)."""
from __future__ import annotations

import re


class RequestCancelled(Exception):
    """Raised when the client disconnects and its GPU worker request should be abandoned."""


def norm_tokens(s: str) -> list[str]:
    s = s.lower().replace("ё", "е")
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    return [t for t in s.split() if t]


def wer(ref: str, hyp: str) -> float:
    r = norm_tokens(ref)
    h = norm_tokens(hyp)
    if not r:
        return 0.0
    # Levenshtein on words
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev = d[0]
        d[0] = i
        for j, hw in enumerate(h, 1):
            cur = d[j]
            cost = 0 if rw == hw else 1
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + cost)
            prev = cur
    return round(d[len(h)] / len(r), 3)


def monotonic(words: list[dict]) -> None:
    for i in range(1, len(words)):
        if words[i]["startMs"] < words[i - 1]["endMs"]:
            words[i]["startMs"] = words[i - 1]["endMs"]
        if words[i]["endMs"] < words[i]["startMs"]:
            words[i]["endMs"] = words[i]["startMs"]


def resolve_device(device_spec: str, compute_type: str | None) -> tuple[str, int, str]:
    device_index = 0
    if device_spec.startswith("cuda:"):
        device, idx = device_spec.split(":", 1)
        device_index = int(idx)
    else:
        device = device_spec
    resolved_compute = compute_type or ("int8" if device == "cpu" else "float16")
    return device, device_index, resolved_compute


def safe_id(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s)


def group_batches(segments: list[dict], batch_size: int) -> list[list[dict]]:
    """Group segments of similar text length into evenly sized batches.

    Balanced sizes avoid a tiny tail batch underutilizing the GPU (e.g. 43 segments with
    batch_size=8 become 8,7,7,7,7,7 instead of 8,8,8,8,8,3).
    """
    if batch_size <= 1:
        return [[seg] for seg in segments]
    if not segments:
        return []
    ordered = sorted(segments, key=lambda seg: len(seg["text"].strip()), reverse=True)
    batch_count = (len(ordered) + batch_size - 1) // batch_size
    base, extra = divmod(len(ordered), batch_count)
    batches: list[list[dict]] = []
    pos = 0
    for i in range(batch_count):
        size = base + (1 if i < extra else 0)
        batches.append(ordered[pos : pos + size])
        pos += size
    return batches
