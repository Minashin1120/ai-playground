#!/usr/bin/env bash
# Downloads and SHA-256-verifies the pinned Pyodide runtime and offline wheel bundle
# into android/app/build/generated/pyodideAssets/pyodide/ for the `python` flavor.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
MANIFEST="$SCRIPT_DIR/manifest.json"
CACHE_DIR="${PYODIDE_CACHE_DIR:-$APP_DIR/build/pyodide-cache}"
OUT_DIR="${PYODIDE_OUT_DIR:-$APP_DIR/build/generated/pyodideAssets/pyodide}"

python3 - "$MANIFEST" "$CACHE_DIR" "$OUT_DIR" <<'PY'
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

manifest_path = Path(sys.argv[1])
cache_dir = Path(sys.argv[2])
out_dir = Path(sys.argv[3])

manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
version = manifest["pyodide_version"]
cache_root = cache_dir / version
cache_root.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def ensure_verified(url: str, dest: Path, expected_sha: str) -> Path:
    expected = expected_sha.lower()
    if dest.is_file() and sha256_file(dest) == expected:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err = None
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AIPlayground-Android-CI"})
            with urllib.request.urlopen(req, timeout=90) as resp, tmp.open("wb") as out:
                h = hashlib.sha256()
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out.write(chunk)
                    h.update(chunk)
            actual = h.hexdigest()
            if actual != expected:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"SHA-256 mismatch for {dest.name}: expected {expected}, got {actual}")
            tmp.replace(dest)
            return dest
        except Exception as exc:
            last_err = exc
            tmp.unlink(missing_ok=True)
            if attempt < 3:
                print(f"Retrying {dest.name} ({attempt}/3): {exc}", flush=True)
                time.sleep(5 * attempt)
    raise RuntimeError(f"Failed to download {url}: {last_err}")


core = manifest["core"]
core_tar = ensure_verified(core["url"], cache_root / core["file_name"], core["sha256"])

stage_dir = out_dir.parent / (out_dir.name + ".staging")
if stage_dir.exists():
    shutil.rmtree(stage_dir)
stage_dir.mkdir(parents=True, exist_ok=True)

keep = set(core["keep_files"])
extracted = set()
with tarfile.open(core_tar, mode="r:bz2") as tf:
    for member in tf.getmembers():
        if not member.isfile():
            continue
        base = os.path.basename(member.name)
        if base not in keep:
            continue
        src = tf.extractfile(member)
        if src is None:
            continue
        with src, (stage_dir / base).open("wb") as dst:
            shutil.copyfileobj(src, dst)
        extracted.add(base)

missing_core = keep - extracted
if missing_core:
    raise RuntimeError(f"Missing core Pyodide files in archive: {sorted(missing_core)}")

wheel_base = manifest["wheel_base_url"].rstrip("/") + "/"
bundled_names = set()
for pkg in manifest["packages"]:
    fname = pkg["file_name"]
    cached = ensure_verified(wheel_base + fname, cache_root / fname, pkg["sha256"])
    shutil.copy2(cached, stage_dir / fname)
    bundled_names.add(pkg["name"].lower())

# Trim pyodide-lock.json to only the offline bundled packages so loadPackage never tries network fetches.
lock_path = stage_dir / "pyodide-lock.json"
lock = json.loads(lock_path.read_text(encoding="utf-8"))
all_pkgs = lock.get("packages", {})
trimmed = {k: v for k, v in all_pkgs.items() if k.lower() in bundled_names}
missing_lock = bundled_names - {k.lower() for k in trimmed}
if missing_lock:
    raise RuntimeError(f"Missing lock entries for bundled packages: {sorted(missing_lock)}")
lock["packages"] = trimmed
lock_path.write_text(json.dumps(lock, separators=(",", ":")), encoding="utf-8")

# Write a compact runtime manifest read by the offline worker.
(stage_dir / "bundle-info.json").write_text(
    json.dumps(
        {
            "pyodide_version": version,
            "python_version": manifest["python_version"],
            "packages": sorted(bundled_names),
        },
        indent=2,
    ),
    encoding="utf-8",
)

if out_dir.exists():
    shutil.rmtree(out_dir)
stage_dir.replace(out_dir)

total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
print(
    f"Prepared Pyodide {version} ({manifest['python_version']}) with {len(bundled_names)} packages "
    f"in {out_dir} ({total_bytes / (1024 * 1024):.2f} MiB uncompressed)",
    flush=True,
)
PY
