"""Check that Phase 0C base v2 reuses the exact Phase 0A/0B seed-20261220 scenes.

Compares all PNG frames (hash) and oracle truth files; visible sensors/spec are
expected to differ because holding proprioception was added.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def tree_hashes(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def main() -> int:
    v1 = ROOT / "runs/phase0/seed-20261220"
    v2 = ROOT / "runs/phase0c/seed-20261220/data/base"
    ok = True
    for split in ("train", "val", "test"):
        a = tree_hashes(v1 / "visible" / split / "frames")
        b = tree_hashes(v2 / "visible" / split / "frames")
        same = a == b
        print(f"frames {split}: v1={len(a)} v2={len(b)} identical={same}")
        ok = ok and same
    for name in ("object_truth.jsonl", "relation_truth.jsonl", "meaning_truth.jsonl", "concept_truth.jsonl", "legend.json"):
        a, b = v1 / "oracle" / name, v2 / "oracle" / name
        same = a.read_bytes() == b.read_bytes()
        print(f"oracle {name}: identical={same}")
        ok = ok and same
    print("BASE_V2_IDENTICAL_TO_V1" if ok else "BASE_V2_DIFFERS")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
