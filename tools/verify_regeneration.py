"""Acceptance check: regenerate a run from its manifest and compare byte hashes.

Compares every file under ``visible/`` and ``oracle/``.  ``run_manifest.json``
is excluded because it embeds wall-clock timing.

Usage:
    python tools/verify_regeneration.py --run runs/phase0/seed-20261220
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mdl.generate import GenConfig, generate_dataset  # noqa: E402


def tree_hashes(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="existing run dir with run_manifest.json")
    ap.add_argument("--work", default=None, help="temp dir to generate into (default: system temp)")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    run = Path(args.run)
    manifest = __import__("json").loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    cfg = GenConfig(**manifest["config"])
    base = Path(args.work) if args.work else None
    if base is not None:
        if base.exists():
            shutil.rmtree(base)
        base.mkdir(parents=True)
    tmp = Path(tempfile.mkdtemp(prefix="mdl_regen_", dir=str(base) if base else None))
    try:
        summary = generate_dataset(
            tmp, cfg, include_holding=bool(manifest.get("include_holding", False))
        )
        ok = True
        for sub in ("visible", "oracle"):
            a = tree_hashes(run / sub)
            b = tree_hashes(tmp / sub)
            only_a = sorted(set(a) - set(b))
            only_b = sorted(set(b) - set(a))
            diff = sorted(k for k in set(a) & set(b) if a[k] != b[k])
            print(
                f"{sub}: original={len(a)} files, regenerated={len(b)} files, "
                f"missing={len(only_a)}, extra={len(only_b)}, differing={len(diff)}"
            )
            for k in (only_a + only_b + diff)[:10]:
                print("   mismatch:", k)
            ok = ok and not only_a and not only_b and not diff
        print("REGENERATION_IDENTICAL" if ok else "REGENERATION_MISMATCH")
        return 0 if ok else 1
    finally:
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
