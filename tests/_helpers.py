from __future__ import annotations

import hashlib
from pathlib import Path

from mdl.generate import GenConfig, generate_dataset


def make_run(root: str | Path, *, seed: int = 7, n_train: int = 24, n_val: int = 6, n_test: int = 8) -> Path:
    run = Path(root) / "run"
    cfg = GenConfig(seed=seed, n_train=n_train, n_val=n_val, n_test=n_test)
    generate_dataset(run, cfg)
    return run


def tree_hashes(root: Path, exclude_names: tuple[str, ...] = ()) -> dict[str, str]:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name not in exclude_names:
            out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out
