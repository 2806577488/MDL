"""Label-free concept discovery baseline.

Recipe (all decisions use visible data only):

1. Perceive every training frame (``mdl.perception``).
2. Represent each detection by two feature vectors: median RGB (colour axis)
   and an 8x8 position/size-normalised silhouette (shape axis).
3. Leader clustering with fixed distance tolerances discovers an unknown
   number of prototypes on each axis.
4. A few k-means refinement iterations stabilise the prototypes.

The model stores prototypes only; it has no access to attribute names.  The
evaluator later names the clusters by matching them to hidden-truth labels.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from ..dataset import load_split
from ..perception import (
    PerceptionConfig,
    Percept,
    detect_objects,
    load_rgb,
)


@dataclass(frozen=True)
class ConceptConfig:
    color_tol: float = 25.0
    # Chosen on training-only probes (seeds 5/77/11): soft-8 shape distances
    # split small circles out at 2.1 but separate the four shape classes over
    # 2.4-2.6 and start merging classes at >=2.8.  See docs/PHASE0-REPORT.md.
    shape_tol: float = 2.5
    shape_src: int = 16  # descriptor size produced by perception
    shape_grid: int = 8  # pooled grid used for concepts
    refinement_iters: int = 6
    perception: dict = None  # type: ignore[assignment]

    def __post_init__(self):
        if self.perception is None:
            object.__setattr__(self, "perception", asdict(PerceptionConfig()))


def pool_shape(desc: np.ndarray, src: int = 16, dst: int = 8) -> np.ndarray:
    """Mean-pool a soft silhouette descriptor to a coarser rotation-fixed grid."""
    k = src // dst
    return desc.reshape(src, src).reshape(dst, k, dst, k).mean(axis=(1, 3)).reshape(-1).astype(np.float32)


def _leader_cluster(X: np.ndarray, tau: float):
    centers: list[np.ndarray] = []
    counts: list[int] = []
    for x in X:
        if centers:
            d = np.linalg.norm(np.stack(centers) - x[None, :], axis=1)
            j = int(np.argmin(d))
            if d[j] < tau:
                counts[j] += 1
                centers[j] = centers[j] + (x - centers[j]) / counts[j]
                continue
        centers.append(x.copy())
        counts.append(1)
    return np.stack(centers).astype(np.float32), np.asarray(counts, dtype=np.int64)


def _refine_kmeans(X: np.ndarray, centers: np.ndarray, iters: int):
    C = centers.astype(np.float32).copy()
    labels = np.zeros(len(X), dtype=np.int64)
    for _ in range(iters):
        # Squared distances via the norm identity (X and C are float32).
        d2 = (
            (X * X).sum(axis=1)[:, None]
            + (C * C).sum(axis=1)[None, :]
            - 2.0 * X @ C.T
        )
        new_labels = np.argmin(d2, axis=1)
        newC = C.copy()
        for k in range(len(C)):
            sel = X[new_labels == k]
            if len(sel) > 0:
                newC[k] = sel.mean(axis=0)
        if np.array_equal(new_labels, labels) and np.allclose(newC, C, atol=1e-6):
            labels = new_labels
            C = newC
            break
        labels, C = new_labels, newC
    counts = np.bincount(labels, minlength=len(C)).astype(np.int64)
    return C, labels, counts


def _cluster(X: np.ndarray, tau: float, iters: int):
    centers, counts = _leader_cluster(X, tau)
    before = len(centers)
    centers, labels, counts = _refine_kmeans(X, centers, iters)
    # Drop clusters that became empty during refinement.
    keep = [k for k in range(len(centers)) if counts[k] > 0]
    if len(keep) != len(centers):
        remap = {old: new for new, old in enumerate(keep)}
        centers = centers[keep]
        labels = np.array([remap[int(l)] for l in labels], dtype=np.int64)
        counts = counts[keep]
    # Drop prototypes that are closer than the tolerance after refinement
    # (merge the smaller into the larger; deterministic order).
    merged = True
    while merged and len(centers) > 1:
        merged = False
        D = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
        np.fill_diagonal(D, np.inf)
        i, j = np.unravel_index(np.argmin(D), D.shape)
        if D[i, j] < tau:
            a, b = (i, j) if counts[i] >= counts[j] else (j, i)
            total = counts[a] + counts[b]
            centers[a] = (centers[a] * counts[a] + centers[b] * counts[b]) / total
            counts[a] = total
            keep = [k for k in range(len(centers)) if k != b]
            centers = centers[keep]
            counts = counts[keep]
            merged = True
    return centers, counts, {"leader_clusters": before, "final_clusters": len(centers)}


class ConceptModel:
    def __init__(
        self,
        color_prototypes: np.ndarray,
        shape_prototypes: np.ndarray,
        color_counts: np.ndarray,
        shape_counts: np.ndarray,
        config: ConceptConfig,
        training: Optional[dict] = None,
        diagnostics: Optional[dict] = None,
    ):
        self.color_prototypes = np.asarray(color_prototypes, dtype=np.float32)
        self.shape_prototypes = np.asarray(shape_prototypes, dtype=np.float32)
        self.color_counts = np.asarray(color_counts, dtype=np.int64)
        self.shape_counts = np.asarray(shape_counts, dtype=np.int64)
        self.config = config
        self.training = training or {}
        self.diagnostics = diagnostics or {}
        self._perception_cfg = PerceptionConfig(**config.perception)

    # -- inference -------------------------------------------------------
    def color_distances(self, color: np.ndarray) -> np.ndarray:
        return np.linalg.norm(self.color_prototypes - color[None, :], axis=1)

    def shape_distances(self, shape16: np.ndarray) -> np.ndarray:
        g = pool_shape(shape16, self.config.shape_src, self.config.shape_grid)
        return np.linalg.norm(self.shape_prototypes - g[None, :], axis=1)

    def assign(self, percept: Percept) -> dict:
        cd = self.color_distances(percept.color)
        sd = self.shape_distances(percept.shape)
        ci = int(np.argmin(cd))
        si = int(np.argmin(sd))
        return {
            "color_cluster": ci,
            "shape_cluster": si,
            "color_distance": float(cd[ci]),
            "shape_distance": float(sd[si]),
            "color_known": bool(cd[ci] <= self.config.color_tol),
            "shape_known": bool(sd[si] <= self.config.shape_tol),
        }

    # -- persistence -----------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "format": "mdl-concept-baseline-v0.1",
            "config": asdict(self.config),
            "color_prototypes": self.color_prototypes.tolist(),
            "shape_prototypes": self.shape_prototypes.tolist(),
            "color_counts": self.color_counts.tolist(),
            "shape_counts": self.shape_counts.tolist(),
            "training": self.training,
            "diagnostics": self.diagnostics,
            "note": "Prototypes are unlabeled; cluster names are assigned only by the evaluator.",
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, path: str | Path) -> "ConceptModel":
        with Path(path).open("r", encoding="utf-8") as f:
            d = json.load(f)
        if d.get("format") != "mdl-concept-baseline-v0.1":
            raise ValueError("not an mdl concept baseline model")
        cfg = ConceptConfig(**d["config"])
        return cls(
            color_prototypes=np.asarray(d["color_prototypes"], dtype=np.float32),
            shape_prototypes=np.asarray(d["shape_prototypes"], dtype=np.float32),
            color_counts=np.asarray(d["color_counts"], dtype=np.int64),
            shape_counts=np.asarray(d["shape_counts"], dtype=np.int64),
            config=cfg,
            training=d.get("training"),
            diagnostics=d.get("diagnostics"),
        )


def fit_concepts(
    visible_dir: str | Path,
    cfg: Optional[ConceptConfig] = None,
    progress=None,
) -> ConceptModel:
    """Learn colour/shape prototypes from the visible training split only."""
    cfg = cfg or ConceptConfig()
    t0 = time.time()
    visible_dir = Path(visible_dir)
    per_cfg = PerceptionConfig(**cfg.perception)
    episodes = load_split(visible_dir / "train")
    colors: list[np.ndarray] = []
    shapes: list[np.ndarray] = []
    n_frames = 0
    for ei, ep in enumerate(episodes):
        for fp in ep["frames"]:
            dets = detect_objects(load_rgb(fp), per_cfg)
            for d in dets:
                colors.append(d.color.astype(np.float32))
                shapes.append(pool_shape(d.shape, cfg.shape_src, cfg.shape_grid))
            n_frames += 1
        if progress and ((ei + 1) % 100 == 0 or ei + 1 == len(episodes)):
            progress(f"[learn] perceived {ei + 1}/{len(episodes)} training episodes")
    Xc = np.stack(colors)
    Xs = np.stack(shapes)
    Cc, nCc, diag_c = _cluster(Xc, cfg.color_tol, cfg.refinement_iters)
    Cs, nCs, diag_s = _cluster(Xs, cfg.shape_tol, cfg.refinement_iters)

    # Diagnostics computed from visible data only (no truth labels).
    def _max_radius(X: np.ndarray, C: np.ndarray) -> float:
        if len(C) == 0 or len(X) == 0:
            return 0.0
        d2 = (X * X).sum(axis=1)[:, None] + (C * C).sum(axis=1)[None, :] - 2.0 * X @ C.T
        labels = np.argmin(d2, axis=1)
        radii = []
        for k in range(len(C)):
            sel = X[labels == k]
            if len(sel):
                radii.append(float(np.max(np.linalg.norm(sel - C[k], axis=1))))
        return max(radii) if radii else 0.0

    diag = {
        "color": {
            **diag_c,
            "counts": nCc.tolist(),
            "n_observations": int(len(Xc)),
            "max_radius": _max_radius(Xc, Cc),
        },
        "shape": {
            **diag_s,
            "counts": nCs.tolist(),
            "n_observations": int(len(Xs)),
            "max_radius": _max_radius(Xs, Cs),
        },
        "n_training_frames": n_frames,
    }
    model = ConceptModel(
        color_prototypes=Cc,
        shape_prototypes=Cs,
        color_counts=nCc,
        shape_counts=nCs,
        config=cfg,
        training={
            "visible_dir": str(visible_dir),
            "split": "train",
            "n_training_frames": n_frames,
            "n_detections": int(len(Xc)),
            "elapsed_sec": round(time.time() - t0, 2),
        },
        diagnostics=diag,
    )
    return model
