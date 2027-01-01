"""Batch TTS worker for Silero TTS v5 (Russian, native stress handling, fast)."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from tts_core.common import safe_id
from tts_core.text.silero import CHUNK_GAP_MS, fix_overrides, normalize_for_silero, split_for_tts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--speaker", default="xenia")
    ap.add_argument("--sample-rate", type=int, default=48000)
    ap.add_argument(
        "--auto-accents",
        action="store_true",
        help="let Silero TTS place stress itself instead of manual '+' marks",
    )
    return ap.parse_args(argv)


def run_job(args: argparse.Namespace) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf
    import torch
    from silero import silero_tts

    job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    segments = job["segments"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model, _ = silero_tts(language="ru", speaker="v5_ru")
    load_s = time.time() - t0
    accentor = None if args.auto_accents else __import__("silero_stress").load_accentor()
    print(f"LOADED silero v5_ru in {load_s:.1f}s; speaker={args.speaker}; mode={'auto' if args.auto_accents else 'manual'}", flush=True)

    result: dict[str, Any] = {
        "engine": "silero-v5",
        "speaker": args.speaker,
        "accentMode": "auto" if args.auto_accents else "manual",
        "loadSec": round(load_s, 2),
        "segments": {},
    }

    for seg in segments:
        sid = safe_id(seg["id"])
        # The common dictionary layer keeps normal spelling (no Qwen stress capitals); Silero applies
        # its own "+" accents via silero_stress/fix_overrides.
        raw = normalize_for_silero(seg["text"].strip()).replace("\u0301", "")
        chunks = split_for_tts(raw)
        t1 = time.time()
        wav_parts: list[np.ndarray] = []
        gap = np.zeros(int(args.sample_rate * CHUNK_GAP_MS / 1000), dtype=np.float32)
        tts_chunks: list[str] = []
        for ci, chunk in enumerate(chunks):
            if args.auto_accents:
                # Keep explicit overrides (e.g. «+индэксы» instead of Silero's «инд+эксы»); Silero's accentor
                # preserves existing "+" marks and adds stress to the remaining words.
                tts_text = fix_overrides(chunk)
                kw = dict(put_accent=True, put_stress_homo=True, put_yo=True, put_yo_homo=True)
            else:
                assert accentor is not None
                marked = fix_overrides(accentor(chunk))
                tts_text = marked
                kw = dict(put_accent=False, put_stress_homo=False, put_yo=True, put_yo_homo=False)
            tts_chunks.append(tts_text)
            with torch.inference_mode():
                audio = model.apply_tts(text=tts_text, speaker=args.speaker, sample_rate=args.sample_rate, **kw)
            part = audio.squeeze().cpu().numpy() if hasattr(audio, "cpu") else np.asarray(audio).squeeze()
            part = np.asarray(part, dtype=np.float32).reshape(-1)
            if ci > 0:
                wav_parts.append(gap)
            wav_parts.append(part)
        gen_s = time.time() - t1
        tts_text = " | ".join(tts_chunks)
        wav = np.concatenate(wav_parts).astype(np.float32)
        out = out_dir / f"{sid}.wav"
        tmp = out_dir / f"{sid}.tmp-{os.getpid()}.wav"
        sf.write(str(tmp), wav, args.sample_rate, subtype="PCM_16")
        os.replace(tmp, out)
        dur = len(wav) / args.sample_rate
        result["segments"][seg["id"]] = {
            "file": out.name,
            "sampleRate": args.sample_rate,
            "durationMs": round(dur * 1000),
            "genMs": round(gen_s * 1000),
            "ttsText": tts_text,
            "chunks": len(chunks),
        }
        print(f"SEG {seg['id']} dur={dur:.2f}s gen={gen_s:.2f}s rtf={gen_s / max(dur, 0.01):.2f} chunks={len(chunks)}", flush=True)

    result_tmp = out_dir / f"result.tmp-{os.getpid()}.json"
    result_tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(result_tmp, out_dir / "result.json")
    print("DONE", flush=True)
    return result
