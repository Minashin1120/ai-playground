#!/usr/bin/env python3
"""Download and SHA-256 verify Real-ESRGAN anime 6B ONNX model for local denoising.

The model is stored under instance/models/esrgan.onnx (git-ignored) and served
by Flask at GET /models/anime-denoise/esrgan.onnx so WebGPU browsers and Android
clients can fetch it same-origin without CORS failures or committing a 17 MiB
binary into git.

Upstream model:
  RealESRGAN_x4plus_anime_6B (BSD 3-Clause License, Copyright (c) 2021 Xintao Wang)
  ONNX distribution: https://github.com/hhxki/GPT-anime-denoise-web/releases/tag/models-v1
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = ROOT / "instance" / "models" / "esrgan.onnx"
MODEL_URL = "https://github.com/hhxki/GPT-anime-denoise-web/releases/download/models-v1/esrgan.onnx"
MODEL_SHA256 = "80b3a3b92d69ab457220925f5deb5b9c8b113cb41b075603139a4234c912344d"
CHUNK_SIZE = 1 << 20  # 1 MiB


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(CHUNK_SIZE)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_model(dest: Path = DEFAULT_DEST, expected_sha256: str = MODEL_SHA256) -> bool:
    if not dest.is_file():
        return False
    return sha256_file(dest).lower() == expected_sha256.lower()


def fetch_model(
    dest: Path = DEFAULT_DEST,
    url: str = MODEL_URL,
    expected_sha256: str = MODEL_SHA256,
    force: bool = False,
) -> Path:
    dest = Path(dest)
    if not force and verify_model(dest, expected_sha256):
        print(f"OK: {dest} already verified ({expected_sha256[:12]}...)")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "ai-playground-fetch-denoise-model/1.0"})
    hasher = hashlib.sha256()
    total = 0
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, part_path.open("wb") as out:
            while True:
                chunk = resp.read(CHUNK_SIZE)
                if not chunk:
                    break
                out.write(chunk)
                hasher.update(chunk)
                total += len(chunk)
        actual = hasher.hexdigest().lower()
        if actual != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual}"
            )
        os.replace(part_path, dest)
    except Exception:
        try:
            if part_path.exists():
                part_path.unlink()
        except OSError:
            pass
        raise

    print(f"Downloaded and verified {dest} ({total} bytes, sha256={expected_sha256[:12]}...)")
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch and verify esrgan.onnx for anime denoising.")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="Destination file path")
    parser.add_argument("--url", default=MODEL_URL, help="Model download URL")
    parser.add_argument("--check", action="store_true", help="Only verify existing model file")
    parser.add_argument("--force", action="store_true", help="Re-download even if verified")
    args = parser.parse_args(argv)

    if args.check:
        if verify_model(args.dest):
            print(f"OK: {args.dest} verified.")
            return 0
        print(f"MISSING or INVALID: {args.dest}", file=sys.stderr)
        return 1

    fetch_model(dest=args.dest, url=args.url, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
