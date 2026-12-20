"""Write sha256sum-compatible checksums and a JSON summary for a delivery folder.

Usage: python tools/finalize_delivery.py <folder>
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
from pathlib import Path

EXCLUDE_NAMES = {"MANIFEST.sha256", "manifest.json"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    args = ap.parse_args()
    root = Path(args.folder).resolve()
    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and not (p.parent == root and p.name in EXCLUDE_NAMES)
    )
    lines: list[str] = []
    top_bytes: dict[str, int] = {}
    top_files: dict[str, int] = {}
    total = 0
    for p in files:
        rel = p.relative_to(root).as_posix()
        digest = sha256(p)
        lines.append(f"{digest}  {rel}")
        size = p.stat().st_size
        total += size
        top = rel.split("/", 1)[0]
        top_bytes[top] = top_bytes.get(top, 0) + size
        top_files[top] = top_files.get(top, 0) + 1
    (root / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    manifest = {
        "folder": root.name,
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "hash_algorithm": "sha256",
        "checksum_format": "sha256sum-compatible: '<hex>  <relative posix path>'",
        "file_count": len(files),
        "total_bytes": total,
        "total_mb": round(total / 1024 / 1024, 2),
        "excluded_from_checksums": sorted(EXCLUDE_NAMES),
        "top_level": {
            k: {"files": top_files[k], "bytes": top_bytes[k], "mb": round(top_bytes[k] / 1024 / 1024, 2)}
            for k in sorted(top_bytes)
        },
        "notes": [
            "Development environment (.venv, ~2.8 GB) is intentionally not included; recreate it using README quick start.",
            "Python __pycache__ directories and transient smoke-test logs are not included.",
            "Original working copy lives at workspace MDL/; this folder is a delivery snapshot.",
        ],
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        f"files={len(files)} bytes={total} ({manifest['total_mb']} MB); "
        f"wrote {root / 'MANIFEST.sha256'} and {root / 'manifest.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
