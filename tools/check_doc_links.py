"""Minimal relative-link check for the authored docs (skips docs/source raw text)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"\[[^\]]*\]\(([^)]+)\)")


def main() -> int:
    bad = []
    checked = 0
    for md in sorted(ROOT.rglob("*.md")):
        if "docs" in md.parts and "source" in md.parts:
            continue
        for target in LINK.findall(md.read_text(encoding="utf-8")):
            target = target.strip().strip("<>")
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel = target.split("#", 1)[0]
            if not rel:
                continue
            checked += 1
            if not (md.parent / rel).exists():
                bad.append((str(md.relative_to(ROOT)), target))
    print(f"checked {checked} relative links")
    if bad:
        for md, target in bad:
            print(f"BROKEN {md} -> {target}")
        return 1
    print("all relative links resolve")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
