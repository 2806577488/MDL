"""Oracle-side evaluation of a label-free ConceptModel.

The evaluator is the only place where predictions and hidden truth meet.  It
derives cluster names from the *training* split (Hungarian matching against
truth labels) and then reports whether those same prototypes cover objects in
val/test, including shape-colour combinations never present in training.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

from .. import FORMAT_VERSION
from ..dataset import load_split, read_jsonl, read_spec
from ..learner.concepts import ConceptModel
from ..learner.tracking import OnlineTracker
from ..perception import PerceptionConfig, detect_objects, load_rgb
from .metrics import (
    adjusted_rand_index,
    best_label_mapping,
    match_detections_to_truth,
    normalized_mutual_info,
)

SPLITS = ("train", "val", "test")
MATCH_GATE_PX = 6.0


def _r(x: float, nd: int = 4) -> float:
    return round(float(x), nd)


def _mean(xs) -> Optional[float]:
    xs = list(xs)
    return _r(sum(xs) / len(xs)) if xs else None


def _mode(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    c = Counter(vals)
    return max(c.items(), key=lambda kv: (kv[1], str(kv[0])))[0]


def _empty_cont():
    return {"pairs": 0, "correct": 0, "switch": 0, "missing": 0}


def _cont_summary(c: dict) -> dict:
    pairs = c["pairs"]
    return {
        "object_frame_pairs": pairs,
        "correct": c["correct"],
        "id_switch": c["switch"],
        "unmatched": c["missing"],
        "continuity_accuracy": _r(c["correct"] / pairs) if pairs else None,
    }


def _obj_summary(objs: list[dict]) -> dict:
    n = len(objs)
    if n == 0:
        return {
            "n_objects": 0,
            "color_accuracy": None,
            "shape_accuracy": None,
            "both_accuracy": None,
        }
    return {
        "n_objects": n,
        "color_accuracy": _r(sum(o["color_ok"] for o in objs) / n),
        "shape_accuracy": _r(sum(o["shape_ok"] for o in objs) / n),
        "both_accuracy": _r(sum(o["both_ok"] for o in objs) / n),
    }


def evaluate(
    run_dir: str | Path,
    model_path: str | Path,
    out_dir: str | Path | None = None,
    progress=None,
) -> dict:
    run = Path(run_dir)
    visible = run / "visible"
    oracle = run / "oracle"
    t0 = time.time()
    model = ConceptModel.load(model_path)
    spec = read_spec(visible)
    W, H = spec["canvas"][0], spec["canvas"][1]
    per_cfg = PerceptionConfig(**model.config.perception)
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))

    truth_by: dict = {}
    meaning_by: dict = {}
    for split in SPLITS:
        for r in read_jsonl(oracle / f"object_truth.{split}.jsonl"):
            truth_by[(split, r["episode_id"], r["step"])] = r
        for r in read_jsonl(oracle / f"meaning_truth.{split}.jsonl"):
            meaning_by[(split, r["episode_id"], r["step"])] = r
    concept_truth = {r["split"]: r for r in read_jsonl(oracle / "concept_truth.jsonl")}

    records: list[dict] = []
    truth_meta: dict = {}
    detect_stats = {
        s: {"frames": 0, "truth_objects": 0, "detections": 0, "matched": 0} for s in SPLITS
    }
    cont = {s: _empty_cont() for s in SPLITS}
    cont_moving = {s: _empty_cont() for s in SPLITS}
    outcome_counts = {s: Counter() for s in SPLITS}
    test_unseen_episodes: set[str] = set()

    for split in SPLITS:
        episodes = load_split(visible / split)
        for ei, ep in enumerate(episodes):
            ep_id = ep["episode_id"]
            tracker = OnlineTracker()
            maps: list[dict] = []
            for t, fp in enumerate(ep["frames"]):
                dets = detect_objects(load_rgb(fp), per_cfg)
                track_ids = tracker.update(dets)
                tr = truth_by[(split, ep_id, t)]
                objs = tr["objects"]
                for o in objs:
                    key = (split, ep_id, o["track_id"])
                    if key not in truth_meta:
                        truth_meta[key] = {
                            "split": split,
                            "episode_id": ep_id,
                            "truth_track": o["track_id"],
                            "true_color": o["color"],
                            "true_shape": o["shape"],
                            "unseen_combo": bool(o["combo_unseen_in_train"]),
                            "background": tr["background"]["name"],
                            "initial_radius": o["radius"],
                        }
                pairs = match_detections_to_truth(dets, objs, W, H, MATCH_GATE_PX)
                fmap = {o["track_id"]: None for o in objs}
                for i, j, d in pairs:
                    p = dets[i]
                    o = objs[j]
                    a = model.assign(p)
                    fmap[o["track_id"]] = track_ids[i]
                    records.append(
                        {
                            "split": split,
                            "episode_id": ep_id,
                            "step": t,
                            "truth_track": o["track_id"],
                            "true_color": o["color"],
                            "true_shape": o["shape"],
                            "unseen_combo": bool(o["combo_unseen_in_train"]),
                            "background": tr["background"]["name"],
                            "color_cluster": a["color_cluster"],
                            "shape_cluster": a["shape_cluster"],
                            "color_distance": a["color_distance"],
                            "shape_distance": a["shape_distance"],
                            "color_known": a["color_known"],
                            "shape_known": a["shape_known"],
                            "match_distance_px": d,
                        }
                    )
                    if split == "test" and o["combo_unseen_in_train"]:
                        test_unseen_episodes.add(ep_id)
                maps.append(fmap)
                st = detect_stats[split]
                st["frames"] += 1
                st["truth_objects"] += len(objs)
                st["detections"] += len(dets)
                st["matched"] += len(pairs)

            for t in range(len(maps) - 1):
                m = meaning_by[(split, ep_id, t)]
                outcome_counts[split][m["outcome"]] += 1
                moved = {x["track_id"] for x in m["moved"]}
                for tid, prev_id in maps[t].items():
                    if tid not in maps[t + 1]:
                        continue
                    next_id = maps[t + 1][tid]
                    for c in (cont[split],):
                        c["pairs"] += 1
                        if prev_id is None or next_id is None:
                            c["missing"] += 1
                        elif prev_id == next_id:
                            c["correct"] += 1
                        else:
                            c["switch"] += 1
                    if tid in moved:
                        c = cont_moving[split]
                        c["pairs"] += 1
                        if prev_id is None or next_id is None:
                            c["missing"] += 1
                        elif prev_id == next_id:
                            c["correct"] += 1
                        else:
                            c["switch"] += 1
            if progress and ((ei + 1) % 100 == 0 or ei + 1 == len(episodes)):
                progress(f"[evaluate] scanned {split}: {ei + 1}/{len(episodes)} episodes")

    # ---- cluster naming: fit ONLY on train, then freeze ---------------------
    train_recs = [r for r in records if r["split"] == "train"]
    map_color = best_label_mapping(
        [r["color_cluster"] for r in train_recs], [r["true_color"] for r in train_recs]
    )
    map_shape = best_label_mapping(
        [r["shape_cluster"] for r in train_recs], [r["true_shape"] for r in train_recs]
    )
    for r in records:
        r["pred_color"] = map_color.get(r["color_cluster"])
        r["pred_shape"] = map_shape.get(r["shape_cluster"])
        r["color_ok"] = r["pred_color"] == r["true_color"]
        r["shape_ok"] = r["pred_shape"] == r["true_shape"]
        r["both_ok"] = r["color_ok"] and r["shape_ok"]

    # ---- detection quality ---------------------------------------------------
    detection = {}
    for s in SPLITS:
        st = detect_stats[s]
        detection[s] = {
            "frames": st["frames"],
            "truth_objects": st["truth_objects"],
            "detections": st["detections"],
            "matched": st["matched"],
            "precision": _r(st["matched"] / st["detections"]) if st["detections"] else None,
            "recall": _r(st["matched"] / st["truth_objects"]) if st["truth_objects"] else None,
        }

    # ---- attribute clusters --------------------------------------------------
    def _concept_summary(attr: str, mapping: dict, n_protos: int) -> dict:
        by_split = {}
        for s in SPLITS:
            rs = [r for r in records if r["split"] == s]
            preds = [r[f"{attr}_cluster"] for r in rs]
            trues = [r[f"true_{attr}"] for r in rs]
            dists = [r[f"{attr}_distance"] for r in rs]
            acc = _mean(1.0 if r[f"{attr}_ok"] else 0.0 for r in rs)
            by_split[s] = {
                "n_matched_detections": len(rs),
                "accuracy": acc,
                "ari": _r(adjusted_rand_index(preds, trues)) if len(rs) > 1 else None,
                "nmi": _r(normalized_mutual_info(preds, trues)) if len(rs) > 1 else None,
                "mean_distance_to_prototype": _mean(dists),
                "within_novelty_tolerance": _mean(
                    1.0 if r[f"{attr}_known"] else 0.0 for r in rs
                ),
            }
        return {
            "n_prototypes": n_protos,
            "cluster_to_label": {str(k): v for k, v in sorted(mapping.items())},
            "by_split": by_split,
        }

    concept = {
        "color": _concept_summary("color", map_color, len(model.color_prototypes)),
        "shape": _concept_summary("shape", map_shape, len(model.shape_prototypes)),
    }

    # ---- object-level aggregation (majority vote over matched frames) --------
    groups: dict = defaultdict(list)
    for r in records:
        groups[(r["split"], r["episode_id"], r["truth_track"])].append(r)
    objects = []
    for key, meta in truth_meta.items():
        rs = groups.get(key, [])
        pc = _mode([map_color.get(r["color_cluster"]) for r in rs])
        ps = _mode([map_shape.get(r["shape_cluster"]) for r in rs])
        objects.append(
            {
                **meta,
                "n_matched_frames": len(rs),
                "pred_color": pc,
                "pred_shape": ps,
                "color_ok": pc == meta["true_color"],
                "shape_ok": ps == meta["true_shape"],
                "both_ok": (pc == meta["true_color"]) and (ps == meta["true_shape"]),
            }
        )

    test_objs = [o for o in objects if o["split"] == "test"]
    object_level = {
        "train": _obj_summary([o for o in objects if o["split"] == "train"]),
        "val": _obj_summary([o for o in objects if o["split"] == "val"]),
        "test": {
            "overall": _obj_summary(test_objs),
            "unseen_combo": _obj_summary([o for o in test_objs if o["unseen_combo"]]),
            "seen_combo": _obj_summary([o for o in test_objs if not o["unseen_combo"]]),
            "by_initial_radius": {
                str(k): _obj_summary([o for o in test_objs if o["initial_radius"] == k])
                for k in sorted({o["initial_radius"] for o in test_objs})
            },
            "by_background": {
                k: _obj_summary([o for o in test_objs if o["background"] == k])
                for k in sorted({o["background"] for o in test_objs})
            },
        },
    }

    continuity = {
        "note": "object_frame_pairs counts truth objects present in consecutive frames. correct requires a matched detection in both frames AND the same predicted track id.",
        "by_split": {s: _cont_summary(cont[s]) for s in SPLITS},
        "moving_objects": {s: _cont_summary(cont_moving[s]) for s in SPLITS},
    }

    unseen_objs = [o for o in test_objs if o["unseen_combo"]]
    dataset = {
        "config": manifest.get("config", {}),
        "counts": manifest.get("splits", {}),
        "outcome_counts": {s: dict(sorted(outcome_counts[s].items())) for s in SPLITS},
        "test_unseen_objects": len(unseen_objs),
        "test_unseen_episodes": len({o["episode_id"] for o in unseen_objs}),
        "test_unseen_combos_present": sorted(
            {f"{o['true_shape']}|{o['true_color']}" for o in unseen_objs}
        ),
        "test_unseen_combos_expected": sorted(
            "|".join(c) for c in concept_truth["test"]["held_out_combinations_not_in_train"]
        ),
    }

    report = {
        "format": FORMAT_VERSION,
        "generated_by": "mdl.evaluation.evaluate",
        "run_dir": str(run),
        "model_path": str(model_path),
        "elapsed_sec": round(time.time() - t0, 2),
        "dataset": dataset,
        "model": {
            "format": "mdl-concept-baseline-v0.1",
            "n_color_prototypes": int(len(model.color_prototypes)),
            "n_shape_prototypes": int(len(model.shape_prototypes)),
            "config": model.config.__dict__ if hasattr(model.config, "__dict__") else None,
            "training": model.training,
            "diagnostics": model.diagnostics,
        },
        "cluster_to_label": {
            "color": {str(k): v for k, v in sorted(map_color.items())},
            "shape": {str(k): v for k, v in sorted(map_shape.items())},
        },
        "detection": detection,
        "concept": concept,
        "object_level": object_level,
        "continuity": continuity,
        "caveats": [
            "This is a hand-designed perception + prototype-clustering baseline, not a neural or autonomous concept-formation model.",
            "The perceptual axes (median RGB as colour, normalized silhouette as shape) were chosen by the engineer; the model did not discover that colour and shape are separable dimensions.",
            "Colour and shape are statistically independent by construction in the generator, so held-out combination performance mainly checks that the two feature channels were kept separate.",
            "No language, relations, events, dynamics prediction or causal learning is evaluated here.",
            "Oracle isolation in this prototype is logical (separate directories and imports, trainer only receives visible/), not OS-level permission isolation.",
            "Test accuracy is measured against hidden truth; the model only ever saw visible/ data.",
        ],
    }
    # config may contain a PerceptionConfig dict; make plain JSON-safe.
    report["model"]["config"] = json.loads(
        json.dumps(report["model"]["config"], default=lambda o: o.__dict__)
    )

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "eval_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
        )
        (out / "eval_report.md").write_text(render_markdown(report), encoding="utf-8", newline="\n")
    if progress:
        progress(f"[evaluate] done in {report['elapsed_sec']}s")
    return report


def _pct(x) -> str:
    return "—" if x is None else f"{100.0 * x:.2f}%"


def render_markdown(report: dict) -> str:
    L: list[str] = []
    L.append("# MDL Phase 0/1 baseline evaluation report")
    L.append("")
    L.append(
        "This report is generated by `python -m mdl.cli evaluate`. Numbers below come from the "
        "hidden-truth evaluator; the learner itself never reads `oracle/`."
    )
    L.append("")
    L.append("## Dataset")
    L.append("")
    L.append("| split | episodes | transitions | frames |")
    L.append("|---|---:|---:|---:|")
    for s in SPLITS:
        c = report["dataset"]["counts"].get(s, {})
        L.append(f"| {s} | {c.get('episodes', '—')} | {c.get('transitions', '—')} | {c.get('frames', '—')} |")
    L.append("")
    L.append(
        f"Test objects with a shape-colour combination unseen in training: "
        f"**{report['dataset']['test_unseen_objects']}** across "
        f"**{report['dataset']['test_unseen_episodes']}** episodes; combos present: "
        f"{', '.join(report['dataset']['test_unseen_combos_present'])}."
    )
    L.append("")
    L.append("## Learned prototypes (no labels used during learning)")
    L.append("")
    L.append(
        f"- colour prototypes: **{report['model']['n_color_prototypes']}**; "
        f"shape prototypes: **{report['model']['n_shape_prototypes']}**"
    )
    L.append(f"- colour cluster → name (named by evaluator on train only): `{report['cluster_to_label']['color']}`")
    L.append(f"- shape cluster → name: `{report['cluster_to_label']['shape']}`")
    L.append("")
    L.append("## Detection quality (centroid matching, gate 6 px)")
    L.append("")
    L.append("| split | precision | recall | matched / detections / truth objects |")
    L.append("|---|---:|---:|---|")
    for s in SPLITS:
        d = report["detection"][s]
        L.append(
            f"| {s} | {_pct(d['precision'])} | {_pct(d['recall'])} | {d['matched']} / {d['detections']} / {d['truth_objects']} |"
        )
    L.append("")
    L.append("## Attribute clusters vs hidden truth")
    L.append("")
    L.append("| attribute | split | matched detections | accuracy | ARI | NMI | mean cluster distance |")
    L.append("|---|---|---:|---:|---:|---:|---:|")
    for attr in ("color", "shape"):
        c = report["concept"][attr]
        for s in SPLITS:
            x = c["by_split"][s]
            L.append(
                f"| {attr} | {s} | {x['n_matched_detections']} | {_pct(x['accuracy'])} | "
                f"{x['ari']} | {x['nmi']} | {x['mean_distance_to_prototype']} |"
            )
    L.append("")
    L.append("## Object-level accuracy (majority vote per object)")
    L.append("")
    L.append("| split / subset | objects | colour | shape | both |")
    L.append("|---|---:|---:|---:|---:|")
    ol = report["object_level"]
    rows = [
        ("train", ol["train"]),
        ("val", ol["val"]),
        ("test overall", ol["test"]["overall"]),
        ("test · unseen combo", ol["test"]["unseen_combo"]),
        ("test · seen combo", ol["test"]["seen_combo"]),
    ]
    for name, x in rows:
        L.append(
            f"| {name} | {x['n_objects']} | {_pct(x['color_accuracy'])} | {_pct(x['shape_accuracy'])} | {_pct(x['both_accuracy'])} |"
        )
    L.append("")
    L.append("Test breakdown by initial radius: " + "; ".join(
        f"r={k}: n={v['n_objects']}, colour {_pct(v['color_accuracy'])}, shape {_pct(v['shape_accuracy'])}, both {_pct(v['both_accuracy'])}"
        for k, v in ol["test"]["by_initial_radius"].items()
    ))
    L.append("")
    L.append("Test breakdown by background: " + "; ".join(
        f"{k}: n={v['n_objects']}, both {_pct(v['both_accuracy'])}"
        for k, v in ol["test"]["by_background"].items()
    ))
    L.append("")
    L.append("## Object continuity (identity stable across consecutive frames)")
    L.append("")
    L.append("| split | all object-frame pairs | continuity | id switches | unmatched | moving objects: pairs | moving: continuity |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for s in SPLITS:
        c = report["continuity"]["by_split"][s]
        cm = report["continuity"]["moving_objects"][s]
        L.append(
            f"| {s} | {c['object_frame_pairs']} | {_pct(c['continuity_accuracy'])} | {c['id_switch']} | {c['unmatched']} | {cm['object_frame_pairs']} | {_pct(cm['continuity_accuracy'])} |"
        )
    L.append("")
    L.append("## Data coverage (oracle event outcomes)")
    L.append("")
    for s in SPLITS:
        L.append(f"- {s}: `{report['dataset']['outcome_counts'][s]}`")
    L.append("")
    L.append("## Caveats")
    L.append("")
    for c in report["caveats"]:
        L.append(f"- {c}")
    L.append("")
    return "\n".join(L)
