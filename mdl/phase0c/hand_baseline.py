"""E3 control: the hand-designed Phase 0B features under the same probe protocol.

This is evaluation-only.  It reads frames and applies the engineered foreground
segmentation, median-RGB colour and 8x8 silhouette descriptors from
``mdl.perception``; only detections that match a truth object within 6 px are
probed.  It is not a predictor and is reported in a separate table.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..dataset import load_split
from ..evaluation.metrics import match_detections_to_truth
from ..perception import detect_objects, load_rgb
from .data import G2_SUITES
from .data_arrays import load_split_arrays
from .probes import (
    attribute_probe_report,
    identity_probe,
    make_moved_map,
)
from ..learner.concepts import pool_shape

W_PX = 80


def extract_hand_features(split_dir: str | Path, truth_rows: list[dict]) -> dict:
    eps = load_split(split_dir)
    truth_map = {(r["episode_id"], r["step"]): r for r in truth_rows}
    feats: list[np.ndarray] = []
    meta: list[dict] = []
    for ep in eps:
        for t, fp in enumerate(ep["frames"]):
            row = truth_map.get((ep["episode_id"], t))
            if row is None:
                continue
            dets = detect_objects(load_rgb(fp))
            pairs = match_detections_to_truth(dets, row["objects"], W_PX, W_PX, 6.0)
            for i, j, _dist in pairs:
                p = dets[i]
                o = row["objects"][j]
                # colour (3) + pooled silhouette (64) = 67 dims, exactly the
                # engineered channels of the Phase 0B baseline.
                feat = np.concatenate([p.color.astype(np.float32), pool_shape(p.shape, 16, 8)])
                feats.append(feat)
                meta.append(
                    {
                        "episode_id": ep["episode_id"],
                        "step": t,
                        "track_id": o["track_id"],
                        "true_color": o["color"],
                        "true_shape": o["shape"],
                        "radius": o["radius"],
                        "x_norm": o["position"][0],
                        "y_norm": o["position"][1],
                        "unseen_combo": bool(o.get("combo_unseen_in_train", False)),
                        "background": row.get("background", {}).get("name"),
                        "suite": row.get("suite"),
                    }
                )
    return {
        "features": {"hand": np.stack(feats, axis=0) if feats else np.zeros((0, 67), dtype=np.float32)},
        "meta": meta,
    }


def hand_probe_suite(root: str | Path, progress=None) -> dict:
    from ..dataset import read_jsonl

    root = Path(root)
    tables = {}
    moved = {}
    for name, split in (("train", "train"), ("val", "val"), ("base_test", "test")):
        rows = read_jsonl(root / "data/base/oracle" / f"object_truth.{split}.jsonl")
        if progress:
            progress(f"[hand-probe] {name}")
        tables[name] = extract_hand_features(root / "data/base/visible" / split, rows)
        moved[name] = make_moved_map(read_jsonl(root / "data/base/oracle" / f"meaning_truth.{split}.jsonl"))
    for suite in G2_SUITES:
        if progress:
            progress(f"[hand-probe] {suite}")
        tables[suite] = extract_hand_features(
            root / "data" / suite / "visible/test",
            read_jsonl(root / "data" / suite / "oracle/object_truth.jsonl"),
        )
        moved[suite] = make_moved_map(
            read_jsonl(root / "data" / suite / "oracle/meaning_truth.jsonl")
        )
    eval_tbls = {k: v for k, v in tables.items() if k not in ("train", "val")}
    attr = attribute_probe_report(tables["train"], tables["val"], eval_tbls, feature_keys=("hand",))
    identity = {k: identity_probe(tables[k], "hand", moved[k]) for k in ("base_test",) + G2_SUITES}
    return {
        "attributes": attr,
        "identity": identity,
        "n_objects": {k: len(v["meta"]) for k, v in tables.items()},
        "note": "Hand-designed colour+silhouette features, matched detections only; not a predictor. Same ridge-probe protocol.",
    }
