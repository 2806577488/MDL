"""Frozen-encoder representation probes.

Probes read oracle labels, but only after the pixel model has been trained.
They never feed labels back into the representation or the predictor.

Primary feature map: ``h`` (20x20x64, spatial).  The bottleneck ``z``
(10x10x128, used for dynamics) is probed too.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np

W_PX = 80
H_PX = 80
DEFAULT_LAMS = (0.01, 0.1, 1.0, 10.0, 100.0)


def sample_feature_map(feat: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Bilinear sampling of a (C,hf,wf) feature map at pixel coordinates.

    Normalised coordinates map the 80-px canvas onto the feature grid extent;
    this is a fixed convention shared by all objects and folds.
    """
    C, hf, wf = feat.shape
    u = np.clip(np.asarray(xs, dtype=np.float32) / (W_PX - 1) * (wf - 1), 0, wf - 1)
    v = np.clip(np.asarray(ys, dtype=np.float32) / (H_PX - 1) * (hf - 1), 0, hf - 1)
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    x1 = np.minimum(x0 + 1, wf - 1)
    y1 = np.minimum(y0 + 1, hf - 1)
    wx = (u - x0)[:, None]
    wy = (v - y0)[:, None]
    f00 = feat[:, y0, x0].T
    f01 = feat[:, y0, x1].T
    f10 = feat[:, y1, x0].T
    f11 = feat[:, y1, x1].T
    return (
        f00 * (1 - wx) * (1 - wy)
        + f01 * wx * (1 - wy)
        + f10 * (1 - wx) * wy
        + f11 * wx * wy
    ).astype(np.float32)


def extract_object_features(
    model,
    loaded,
    truth_rows: list[dict],
    device,
    batch_size: int = 64,
    feature_keys: tuple = ("h", "z"),
):
    """Return object-instance features sampled at oracle object centres.

    ``truth_rows`` is used only to know *where* objects are for the probe.
    """
    import torch

    truth_map = {(r["episode_id"], r["step"]): r for r in truth_rows}
    entries = []
    for ep in loaded.episodes:
        for t in range(ep["n_frames"]):
            row = truth_map.get((ep["episode_id"], t))
            if row is None:
                continue
            entries.append((ep["start"] + t, ep["episode_id"], t, row))

    feats: dict[str, list[np.ndarray]] = {k: [] for k in feature_keys}
    meta: list[dict] = []
    model.eval()
    with torch.no_grad():
        for s in range(0, len(entries), batch_size):
            batch = entries[s : s + batch_size]
            idx = np.asarray([e[0] for e in batch], dtype=np.int64)
            x = torch.from_numpy(loaded.frames[idx].astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
            h, z = model.encode(x)
            maps = {"h": h.cpu().numpy(), "z": z.cpu().numpy()}
            for j, (_fi, ep_id, t, row) in enumerate(batch):
                objs = row["objects"]
                if not objs:
                    continue
                xs = np.asarray([o["position"][0] * (W_PX - 1) for o in objs], dtype=np.float32)
                ys = np.asarray([o["position"][1] * (H_PX - 1) for o in objs], dtype=np.float32)
                for key in feature_keys:
                    feats[key].append(sample_feature_map(maps[key][j], xs, ys))
                for o in objs:
                    meta.append(
                        {
                            "episode_id": ep_id,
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
    out = {
        "features": {k: (np.concatenate(v, axis=0) if v else np.zeros((0, 0), dtype=np.float32)) for k, v in feats.items()},
        "meta": meta,
    }
    return out


def _labels(meta: list[dict], attr: str) -> np.ndarray:
    return np.asarray([m[f"true_{attr}"] for m in meta])


def _standardize(Xtr, Xeval_list):
    mu = Xtr.mean(axis=0, keepdims=True)
    sd = Xtr.std(axis=0, keepdims=True) + 1e-6
    out_tr = np.concatenate([(Xtr - mu) / sd, np.ones((len(Xtr), 1), dtype=Xtr.dtype)], axis=1)
    outs = []
    for X in Xeval_list:
        outs.append(np.concatenate([(X - mu) / sd, np.ones((len(X), 1), dtype=X.dtype)], axis=1))
    return out_tr, outs


def _transform_fit_stats(Xtr):
    mu = np.asarray(Xtr, dtype=np.float64).mean(axis=0, keepdims=True)
    sd = np.asarray(Xtr, dtype=np.float64).std(axis=0, keepdims=True) + 1e-6
    return mu, sd


class RidgeClassifier:
    def __init__(self, Xtr, ytr, Xval, yval, lams=DEFAULT_LAMS):
        self.classes = sorted(set(np.asarray(ytr).tolist()))
        self.cls_idx = {c: i for i, c in enumerate(self.classes)}
        Xtr = np.asarray(Xtr, dtype=np.float64)
        Xval = np.asarray(Xval, dtype=np.float64)
        self.mu, self.sd = _transform_fit_stats(Xtr)
        Ytr = np.zeros((len(ytr), len(self.classes)), dtype=np.float64)
        Ytr[np.arange(len(ytr)), [self.cls_idx[v] for v in ytr]] = 1.0

        def tx(X):
            Xn = (np.asarray(X, dtype=np.float64) - self.mu) / self.sd
            return np.concatenate([Xn, np.ones((len(Xn), 1))], axis=1)

        Xt = tx(Xtr)
        Xv = tx(Xval)
        yv = np.asarray([self.cls_idx.get(v, -1) for v in yval])
        known_val = yv >= 0
        best = None
        for lam in lams:
            W = np.linalg.solve(Xt.T @ Xt + lam * np.eye(Xt.shape[1]), Xt.T @ Ytr)
            if known_val.any():
                acc = float((((Xv @ W).argmax(axis=1) == yv) & known_val).sum() / known_val.sum())
            else:
                acc = float("nan")
            if best is None or acc > best[0] + 1e-12:
                best = (acc, float(lam), W)
        self.val_acc, self.lam, self.W = best
        self.val = yval

    def scores(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        Xn = (X - self.mu) / self.sd
        Xb = np.concatenate([Xn, np.ones((len(Xn), 1))], axis=1)
        return Xb @ self.W

    def predict(self, X):
        s = self.scores(X)
        idx = s.argmax(axis=1)
        return np.asarray([self.classes[i] for i in idx])

    def predict_and_confidence(self, X):
        s = self.scores(X)
        # temperature-scaled softmax over ridge scores (diagnostic only)
        z = s - s.max(axis=1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        return self.predict(X), p.max(axis=1)


class RidgeRegressor:
    def __init__(self, Xtr, Ytr, Xval, Yval, lams=DEFAULT_LAMS):
        Xtr = np.asarray(Xtr, dtype=np.float64)
        Ytr = np.asarray(Ytr, dtype=np.float64).reshape(len(Xtr), -1)
        self.mu, self.sd = _transform_fit_stats(Xtr)

        def tx(X):
            Xn = (np.asarray(X, dtype=np.float64) - self.mu) / self.sd
            return np.concatenate([Xn, np.ones((len(Xn), 1))], axis=1)

        Xt = tx(Xtr)
        Xv = tx(Xval)
        Yv = np.asarray(Yval, dtype=np.float64).reshape(len(Xval), -1)
        best = None
        for lam in lams:
            W = np.linalg.solve(Xt.T @ Xt + lam * np.eye(Xt.shape[1]), Xt.T @ Ytr)
            mse = float(np.mean((Xv @ W - Yv) ** 2))
            if best is None or mse < best[0]:
                best = (mse, float(lam), W)
        self.val_mse, self.lam, self.W = best

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        Xn = (X - self.mu) / self.sd
        Xb = np.concatenate([Xn, np.ones((len(Xn), 1))], axis=1)
        return Xb @ self.W


def attribute_probe_report(
    train_tbl: dict,
    val_tbl: dict,
    eval_tbls: dict[str, dict],
    feature_keys: Iterable[str] = ("h", "z"),
    lams=DEFAULT_LAMS,
) -> dict:
    """Fit colour/shape linear probes on base train; evaluate on all tables."""
    report: dict = {}
    for fk in feature_keys:
        res: dict = {}
        models = {}
        for attr in ("color", "shape"):
            Xtr = train_tbl["features"][fk]
            ytr = _labels(train_tbl["meta"], attr)
            Xval = val_tbl["features"][fk]
            yval = _labels(val_tbl["meta"], attr)
            # only classes present (should be all)
            clf = RidgeClassifier(Xtr, ytr, Xval, yval, lams=lams)
            models[attr] = clf
            res[attr] = {"lambda": clf.lam, "val_accuracy": round(clf.val_acc, 4)}
        for name, tbl in eval_tbls.items():
            meta = tbl["meta"]
            preds = {}
            for attr in ("color", "shape"):
                preds[attr] = models[attr].predict(tbl["features"][fk])
            yc = _labels(meta, "color")
            ys = _labels(meta, "shape")
            c_ok = preds["color"] == yc
            s_ok = preds["shape"] == ys
            both = c_ok & s_ok
            entry = {
                "n_objects": len(meta),
                "color_acc": round(float(c_ok.mean()), 4) if len(meta) else None,
                "shape_acc": round(float(s_ok.mean()), 4) if len(meta) else None,
                "both_acc": round(float(both.mean()), 4) if len(meta) else None,
            }
            unseen = np.asarray([m["unseen_combo"] for m in meta], dtype=bool)
            if unseen.any():
                entry["unseen_combo"] = {
                    "n": int(unseen.sum()),
                    "both_acc": round(float(both[unseen].mean()), 4),
                    "color_acc": round(float(c_ok[unseen].mean()), 4),
                    "shape_acc": round(float(s_ok[unseen].mean()), 4),
                }
                seen = ~unseen
                entry["seen_combo"] = {
                    "n": int(seen.sum()),
                    "both_acc": round(float(both[seen].mean()), 4) if seen.any() else None,
                }
            res.setdefault("eval", {})[name] = entry

        # cross-attribute generalisation (leave one attribute-value out)
        Xtr = train_tbl["features"][fk]
        meta_tr = train_tbl["meta"]
        test_tbl = eval_tbls.get("base_test")
        if test_tbl is not None:
            Xte = test_tbl["features"][fk]
            mte = test_tbl["meta"]
            # shape probe trained without one colour -> evaluated on that colour
            loo_shape = {}
            for c in sorted({m["true_color"] for m in meta_tr}):
                tr_sel = np.asarray([m["true_color"] != c for m in meta_tr])
                te_sel = np.asarray([m["true_color"] == c for m in mte])
                # use random subset of val as inner selection set? fixed lambda grid is
                # selected using a val partition excluding the colour if possible.
                val_meta = val_tbl["meta"]
                val_sel = np.asarray([m["true_color"] != c for m in val_meta])
                if val_sel.sum() < 10 or te_sel.sum() == 0:
                    continue
                clf = RidgeClassifier(
                    Xtr[tr_sel],
                    _labels([m for m, s in zip(meta_tr, tr_sel) if s], "shape"),
                    val_tbl["features"][fk][val_sel],
                    _labels([m for m, s in zip(val_meta, val_sel) if s], "shape"),
                    lams=lams,
                )
                pred = clf.predict(Xte[te_sel])
                acc = (pred == np.asarray([m["true_shape"] for m, s in zip(mte, te_sel) if s])).mean()
                loo_shape[c] = round(float(acc), 4)
            loo_color = {}
            for s in sorted({m["true_shape"] for m in meta_tr}):
                tr_sel = np.asarray([m["true_shape"] != s for m in meta_tr])
                te_sel = np.asarray([m["true_shape"] == s for m in mte])
                val_meta = val_tbl["meta"]
                val_sel = np.asarray([m["true_shape"] != s for m in val_meta])
                if val_sel.sum() < 10 or te_sel.sum() == 0:
                    continue
                clf = RidgeClassifier(
                    Xtr[tr_sel],
                    _labels([m for m, sel in zip(meta_tr, tr_sel) if sel], "color"),
                    val_tbl["features"][fk][val_sel],
                    _labels([m for m, sel in zip(val_meta, val_sel) if sel], "color"),
                    lams=lams,
                )
                pred = clf.predict(Xte[te_sel])
                acc = (pred == np.asarray([m["true_color"] for m, sel in zip(mte, te_sel) if sel])).mean()
                loo_color[s] = round(float(acc), 4)
            res["leave_one_color_out_shape_acc"] = loo_shape
            res["leave_one_shape_out_color_acc"] = loo_color

        # continuous readouts: position and radius from the same frozen features
        Xtr = train_tbl["features"][fk]
        Xval = val_tbl["features"][fk]
        Xte = eval_tbls["base_test"]["features"][fk] if "base_test" in eval_tbls else None
        reg_metrics = {}
        if Xte is not None:
            for target_name, getter in (
                ("x", lambda m: [m["x_norm"] for m in m]),
                ("y", lambda m: [m["y_norm"] for m in m]),
                ("radius", lambda m: [m["radius"] for m in m]),
            ):
                Ytr = np.asarray(getter(train_tbl["meta"]), dtype=np.float64).reshape(-1, 1)
                Yval = np.asarray(getter(val_tbl["meta"]), dtype=np.float64).reshape(-1, 1)
                Yte = np.asarray(getter(eval_tbls["base_test"]["meta"]), dtype=np.float64).reshape(-1, 1)
                reg = RidgeRegressor(Xtr, Ytr, Xval, Yval, lams=lams)
                pred = reg.predict(Xte)
                ss_res = float(((pred - Yte) ** 2).sum())
                ss_tot = float(((Yte - Yte.mean()) ** 2).sum())
                reg_metrics[target_name] = {
                    "lambda": reg.lam,
                    "r2_test": round(1.0 - ss_res / ss_tot, 4) if ss_tot > 0 else None,
                    "mae_test": round(float(np.abs(pred - Yte).mean()), 4),
                }
        res["continuous_readouts"] = reg_metrics
        report[fk] = res
    return report


def identity_probe(table: dict, feature_key: str, moved_map: dict | None = None) -> dict:
    """Top-1 same-object matching between feature vectors in consecutive frames."""
    from collections import defaultdict

    meta = table["meta"]
    feats = table["features"][feature_key]
    groups = defaultdict(list)
    for i, m in enumerate(meta):
        groups[(m["episode_id"], m["step"])].append(i)
    total = 0
    correct = 0
    mv_total = 0
    mv_correct = 0
    for (ep, step), idx0 in list(groups.items()):
        idx1 = groups.get((ep, step + 1))
        if not idx1:
            continue
        F0 = feats[idx0].astype(np.float64)
        F1 = feats[idx1].astype(np.float64)
        F0 = F0 / (np.linalg.norm(F0, axis=1, keepdims=True) + 1e-8)
        F1 = F1 / (np.linalg.norm(F1, axis=1, keepdims=True) + 1e-8)
        sim = F0 @ F1.T
        nearest = sim.argmax(axis=1)
        moved = (moved_map or {}).get((ep, step), set())
        for i, j in enumerate(nearest):
            ok = int(meta[idx0[i]]["track_id"] == meta[idx1[j]]["track_id"])
            total += 1
            correct += ok
            if meta[idx0[i]]["track_id"] in moved:
                mv_total += 1
                mv_correct += ok
    return {
        "top1_same_object_acc": round(correct / total, 4) if total else None,
        "n_object_frame_pairs": total,
        "moving_subset": {
            "top1_same_object_acc": round(mv_correct / mv_total, 4) if mv_total else None,
            "n_pairs": mv_total,
        },
    }


def make_moved_map(meaning_rows: list[dict]) -> dict:
    out = {}
    for m in meaning_rows:
        out[(m["episode_id"], m["step"])] = {x["track_id"] for x in m["moved"]}
    return out
