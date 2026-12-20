"""Phase 0C evaluation: prediction, multi-step rollout, interventions, probes."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Optional

import numpy as np

from ..dataset import read_jsonl
from .data import G2_SUITES, PHASE0C_FORMAT
from .data_arrays import LoadedSplit, load_split_arrays
from .model import PixelWorldModel
from .probes import (
    attribute_probe_report,
    extract_object_features,
    identity_probe,
    make_moved_map,
)
from .train import batch_tensors

CHANGE_THRESHOLD = 0.03
ROLLOUT_HORIZON = 5


def _round(x, nd=4):
    return None if x is None else round(float(x), nd)


def load_eval_data(root: str | Path, include_train: bool = True) -> dict:
    root = Path(root)
    data = {"base": {}, "interventions": {}, "g2": {}}
    for split in ("train", "val", "test"):
        if split == "train" and not include_train:
            continue
        data["base"][split] = {
            "ds": load_split_arrays(root / "data/base/visible" / split, f"base_{split}"),
            "object_truth": read_jsonl(root / "data/base/oracle" / f"object_truth.{split}.jsonl"),
            "meaning_truth": read_jsonl(root / "data/base/oracle" / f"meaning_truth.{split}.jsonl"),
        }
        data["interventions"][split] = {
            "ds": load_split_arrays(root / "data/interventions/visible" / split, f"interventions_{split}"),
            "object_truth": read_jsonl(root / "data/interventions/oracle" / f"object_truth.{split}.jsonl"),
            "meaning_truth": read_jsonl(root / "data/interventions/oracle" / f"meaning_truth.{split}.jsonl"),
            "group_truth": read_jsonl(root / "data/interventions/oracle" / f"intervention_truth.{split}.jsonl"),
        }
    for suite in G2_SUITES:
        data["g2"][suite] = {
            "ds": load_split_arrays(root / "data" / suite / "visible/test", suite),
            "object_truth": read_jsonl(root / "data" / suite / "oracle/object_truth.jsonl"),
            "meaning_truth": read_jsonl(root / "data" / suite / "oracle/meaning_truth.jsonl"),
        }
    return data


def _to_rgb01(frames: np.ndarray) -> np.ndarray:
    return frames.astype(np.float32).transpose(0, 3, 1, 2) / 255.0


def _import_torch():
    import torch

    return torch


def transition_metrics(model: PixelWorldModel, ds: LoadedSplit, device, batch_size: int = 128) -> dict:
    torch = _import_torch()
    model.eval()
    n = len(ds)
    sums = {
        "mse_all": 0.0,
        "copy_mse_all": 0.0,
        "mse_changed": 0.0,
        "copy_mse_changed": 0.0,
        "eff_mae_px": 0.0,
        "hold_correct": 0.0,
    }
    changed_sum = 0.0
    iou_sum = 0.0
    iou_n = 0
    total_px = 0
    with torch.no_grad():
        for s in range(0, n, batch_size):
            idx = np.arange(s, min(n, s + batch_size))
            b = batch_tensors(ds, idx, device)
            out = model(b["frame"], b["sensors"], b["action"])
            pred, tgt, cur = out["next_frame"], b["next_frame"], b["frame"]
            bs = len(idx)
            sq = (pred - tgt) ** 2
            sqc = (cur - tgt) ** 2
            sums["mse_all"] += float(sq.mean(dim=[1, 2, 3]).sum())
            sums["copy_mse_all"] += float(sqc.mean(dim=[1, 2, 3]).sum())
            mask = (tgt - cur).abs().max(dim=1).values > CHANGE_THRESHOLD
            sums["mse_changed"] += float((sq.mean(dim=1) * mask).sum())
            sums["copy_mse_changed"] += float((sqc.mean(dim=1) * mask).sum())
            changed_sum += float(mask.float().sum())
            total_px += int(mask.numel())
            pred_change = (pred - cur).abs().max(dim=1).values > CHANGE_THRESHOLD
            inter = (pred_change & mask).float().sum(dim=[1, 2])
            union = (pred_change | mask).float().sum(dim=[1, 2])
            valid = union > 0
            iou_sum += float((inter[valid] / union[valid]).sum())
            iou_n += int(valid.sum())
            eff_pred = torch.sigmoid(out["sensors"][:, :2])
            sums["eff_mae_px"] += float(((eff_pred - b["next_sensors"][:, :2]).abs().mean(dim=1) * 79.0).sum())
            hold_pred = (out["sensors"][:, 2] > 0).float()
            hold_true = (b["next_sensors"][:, 2] > 0.5).float()
            sums["hold_correct"] += float((hold_pred == hold_true).float().sum())
    return {
        "n_transitions": n,
        "mse_all": _round(sums["mse_all"] / n, 6),
        "copy_mse_all": _round(sums["copy_mse_all"] / n, 6),
        "mse_changed_region": _round(sums["mse_changed"] / max(changed_sum, 1.0), 6),
        "copy_mse_changed_region": _round(sums["copy_mse_changed"] / max(changed_sum, 1.0), 6),
        "changed_pixel_fraction": _round(changed_sum / max(total_px, 1), 6),
        "change_iou": _round(iou_sum / iou_n, 4) if iou_n else None,
        "effector_mae_px": _round(sums["eff_mae_px"] / n, 4),
        "holding_acc": _round(sums["hold_correct"] / n, 4),
    }


def rollout_dataset(
    model: PixelWorldModel,
    ds: LoadedSplit,
    device,
    horizon: int = ROLLOUT_HORIZON,
):
    """Open-loop rollout from each episode's initial observation."""
    torch = _import_torch()
    model.eval()
    per_ep: dict[str, dict] = {}
    agg: dict[int, dict] = {
        h: {
            "mse_all": 0.0, "copy_mse_all": 0.0, "mse_changed": 0.0, "copy_mse_changed": 0.0,
            "changed_px": 0.0, "eff_mae_px": 0.0, "hold_correct": 0.0, "n": 0, "n_eps": 0,
            "changed_episodes": 0,
        }
        for h in range(1, horizon + 1)
    }
    with torch.no_grad():
        for ep in ds.episodes:
            s = ep["start"]
            n = ep["n_frames"]
            H = min(horizon, n - 1)
            if H <= 0:
                continue
            cur = torch.from_numpy(_to_rgb01(ds.frames[s : s + 1])).to(device)
            sens = torch.from_numpy(ds.sensors[s : s + 1]).to(device)
            init = cur.clone()
            preds, trues = [], []
            pred_sensors = []
            for h in range(H):
                a = torch.zeros((1, 8), dtype=torch.float32, device=device)
                a[0, ep["action_ids"][h]] = 1.0
                nf, sraw = model.predict_next(cur, sens, a)
                next_sens = torch.cat(
                    [torch.sigmoid(sraw[:, :2]), (torch.sigmoid(sraw[:, 2:3]) > 0.5).float()], dim=1
                )
                cur, sens = nf, next_sens
                preds.append(cur.cpu().numpy()[0])
                trues.append(_to_rgb01(ds.frames[s + 1 + h : s + 2 + h])[0])
                pred_sensors.append(sens.cpu().numpy()[0])
            init_np = init.cpu().numpy()[0]
            for h in range(H):
                true = trues[h]
                pred = preds[h]
                mask = np.abs(true - init_np).max(axis=0) > CHANGE_THRESHOLD
                sq = ((pred - true) ** 2).mean()
                sqc = ((init_np - true) ** 2).mean()
                a = agg[h + 1]
                a["mse_all"] += float(sq)
                a["copy_mse_all"] += float(sqc)
                a["mse_changed"] += float((((pred - true) ** 2).mean(axis=0) * mask).sum())
                a["copy_mse_changed"] += float((((init_np - true) ** 2).mean(axis=0) * mask).sum())
                a["changed_px"] += float(mask.sum())
                true_sens = ds.sensors[s + 1 + h]
                pred_sens = pred_sensors[h]
                a["eff_mae_px"] += float(np.abs(pred_sens[:2] - true_sens[:2]).mean() * 79.0)
                a["hold_correct"] += float((pred_sens[2] > 0.5) == (true_sens[2] > 0.5))
                a["n"] += 1
                if mask.any():
                    a["changed_episodes"] += 1
            for h in range(1, horizon + 1):
                agg[h]["n_eps"] += 1 if h <= H else 0
            per_ep[ep["episode_id"]] = {"pred": preds, "true": trues, "initial": init_np}
    metrics = {}
    for h in range(1, horizon + 1):
        a = agg[h]
        n_rows = a["n"]
        if n_rows == 0:
            continue
        metrics[f"horizon_{h}"] = {
            "episode_count": a["n_eps"],
            "episodes_with_changed_pixels": a["changed_episodes"],
            "changed_pixels": int(a["changed_px"]),
            "mse_all": _round(a["mse_all"] / n_rows, 6),
            "copy_mse_all": _round(a["copy_mse_all"] / n_rows, 6),
            "mse_changed_region": _round(a["mse_changed"] / max(a["changed_px"], 1.0), 6),
            "copy_mse_changed_region": _round(a["copy_mse_changed"] / max(a["changed_px"], 1.0), 6),
            "effector_mae_px": _round(a["eff_mae_px"] / n_rows, 4),
            "holding_acc": _round(a["hold_correct"] / n_rows, 4),
        }
    return metrics, per_ep


def counterfactual_metrics(groups: list[dict], per_ep: dict, horizon: int = ROLLOUT_HORIZON) -> dict:
    """Compare predicted vs true A-minus-B frame differences for paired branches."""
    out = {}
    for h in range(1, horizon + 1):
        cos_list, mse_list, ratio_list, resp = [], [], [], []
        for g in groups:
            e0, e1 = g["branch_episode_ids"]
            if e0 not in per_ep or e1 not in per_ep:
                continue
            pe0, pe1 = per_ep[e0], per_ep[e1]
            if h > len(pe0["pred"]):
                continue
            td = pe0["true"][h - 1] - pe1["true"][h - 1]
            pd = pe0["pred"][h - 1] - pe1["pred"][h - 1]
            mask = np.abs(td).max(axis=0) > CHANGE_THRESHOLD
            if not mask.any():
                continue
            aa = pd.reshape(-1).astype(np.float64)
            bb = td.reshape(-1).astype(np.float64)
            na, nb = np.linalg.norm(aa), np.linalg.norm(bb)
            cos = float(np.dot(aa, bb) / (na * nb)) if na > 1e-12 and nb > 1e-12 else 0.0
            mse = float(((pd - td) ** 2).mean())
            te = float(np.abs(td).mean())
            pe = float(np.abs(pd).mean())
            cos_list.append(cos)
            mse_list.append(mse)
            ratio_list.append(pe / te if te > 1e-12 else None)
            resp.append(bool(np.abs(pd).max() > 0.01))
        out[f"horizon_{h}"] = {
            "n_pairs_with_true_visual_difference": len(cos_list),
            "mean_direction_cosine_pred_vs_true": _round(float(np.mean(cos_list)), 4) if cos_list else None,
            "mean_predicted_minus_true_difference_mse": _round(float(np.mean(mse_list)), 6) if mse_list else None,
            "mean_energy_ratio_pred_over_true": _round(
                float(np.mean([r for r in ratio_list if r is not None])), 4
            ) if any(r is not None for r in ratio_list) else None,
            "fraction_of_pairs_model_predicts_some_difference": _round(float(np.mean(resp)), 4) if resp else None,
        }
    return out


def _moved_from_truth(rows: list[dict]) -> dict:
    return make_moved_map(rows)


def probe_suite(
    model: PixelWorldModel,
    data: dict,
    device,
    progress=None,
    feature_keys=("h", "z"),
) -> dict:
    """Extract frozen-encoder features and run attribute + identity probes."""
    import torch

    tables = {}
    moved_maps = {}
    name_map = [
        ("train", data["base"]["train"]),
        ("val", data["base"]["val"]),
        ("base_test", data["base"]["test"]),
    ]
    for name, part in name_map:
        if progress:
            progress(f"[probe] features {name}")
        tables[name] = extract_object_features(model, part["ds"], part["object_truth"], device, feature_keys=feature_keys)
        moved_maps[name] = _moved_from_truth(part["meaning_truth"])
    for suite in G2_SUITES:
        part = data["g2"][suite]
        if progress:
            progress(f"[probe] features {suite}")
        tables[suite] = extract_object_features(model, part["ds"], part["object_truth"], device, feature_keys=feature_keys)
        moved_maps[suite] = _moved_from_truth(part["meaning_truth"])
    eval_tbls = {k: tables[k] for k in tables if k not in ("train", "val")}
    attr = attribute_probe_report(tables["train"], tables["val"], eval_tbls, feature_keys=feature_keys)
    identity = {}
    for k in ("base_test",) + G2_SUITES:
        identity[k] = {
            fk: identity_probe(tables[k], fk, moved_maps[k]) for fk in feature_keys
        }
    return {"attributes": attr, "identity": identity, "n_objects": {k: len(v["meta"]) for k, v in tables.items()}}


def evaluate_model(
    model: PixelWorldModel,
    data: dict,
    device,
    progress=None,
    with_probes: bool = True,
    rollout_horizon: int = ROLLOUT_HORIZON,
) -> dict:
    t0 = time.time()
    pred = {}
    # base val/test and intervention val/test transition metrics
    for split in ("val", "test"):
        if progress:
            progress(f"[eval] transition metrics base/{split}")
        pred[f"base_{split}"] = transition_metrics(model, data["base"][split]["ds"], device)
        if progress:
            progress(f"[eval] transition metrics interventions/{split}")
        pred[f"interventions_{split}"] = transition_metrics(model, data["interventions"][split]["ds"], device)
    for suite in G2_SUITES:
        if progress:
            progress(f"[eval] transition metrics {suite}")
        pred[suite] = transition_metrics(model, data["g2"][suite]["ds"], device)

    roll, roll_per_ep = rollout_dataset(model, data["base"]["test"]["ds"], device, rollout_horizon)
    inter_roll, inter_per_ep = rollout_dataset(model, data["interventions"]["test"]["ds"], device, rollout_horizon)
    g2_roll = {}
    for suite in G2_SUITES:
        if progress:
            progress(f"[eval] rollout {suite}")
        r, _ = rollout_dataset(model, data["g2"][suite]["ds"], device, rollout_horizon)
        g2_roll[suite] = r
    cf = counterfactual_metrics(
        data["interventions"]["test"]["group_truth"], inter_per_ep, horizon=rollout_horizon
    )

    probes = None
    if with_probes:
        if progress:
            progress("[eval] probes")
        probes = probe_suite(model, data, device, progress=progress)

    return {
        "prediction": pred,
        "rollout": {"base_test": roll, "interventions_test": inter_roll, "g2": g2_roll},
        "counterfactual": cf,
        "probes": probes,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def _pct(x):
    return "—" if x is None else f"{100.0 * x:.1f}%"


def _fmt(x, nd=5):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return out


def render_report_markdown(report: dict) -> str:
    L: list[str] = []
    L.append("# Phase 0C 实验结果：原始像素 + 动作 → 学习到的内部表示")
    L.append("")
    L.append("本报告由 `python -m mdl.phase0c eval` 从 `phase0c_report.json` 生成。")
    L.append("")
    L.append("## 1. 模型与训练设置")
    L.append("")
    setup = report["setup"]
    L.append(
        f"- Phase 0C 格式：`{report['format']}`；数据种子：{setup['seed']}；"
        f"模型训练种子：{setup.get('train_seed')}；随机种子只影响训练初始化/批顺序"
    )
    L.append(f"- 设备：{setup['device']}；torch {setup['torch']}；参数量：{setup['params']:,}")
    L.append(f"- 每个模型：epochs ≤ {setup['epochs']}，batch {setup['batch_size']}，AdamW lr {setup['lr']}，early stop patience {setup['patience']}")
    L.append("- 训练数据：base train（500 场景，含 holding 传感器）+ interventions train（300 组×2 分支）；验证：base val + interventions val")
    L.append("- 两个模型架构/参数量/训练预算完全相同，唯一差别：`action` 输入是否被置零（no_action 为不看动作的对照）")
    L.append("")
    for name in ("action", "no_action"):
        m = report["models"][name]
        L.append(f"- {name}: best epoch {m.get('best_epoch')}, params {m.get('params'):,}, 训练耗时 {m.get('elapsed_sec')} s")
    L.append("")
    L.append("## 2. 单步预测：动作条件模型 vs 对照")
    L.append("")
    for dname in ("base_test", "interventions_test"):
        L.append(f"### {dname}")
        rows = []
        for name in ("action", "no_action", "copy"):
            if name == "copy":
                m = report["prediction"][dname]["action"]
                rows.append(["copy previous frame", _fmt(m["copy_mse_all"], 6), _fmt(m["copy_mse_changed_region"], 6), "—", "—", "—", "—"])
            else:
                m = report["prediction"][dname][name]
                rows.append([name, _fmt(m["mse_all"], 6), _fmt(m["mse_changed_region"], 6), _fmt(m.get("change_iou"), 4), str(m["n_transitions"]), _fmt(m["effector_mae_px"], 2), _pct(m["holding_acc"])])
        L += _table(["predictor", "MSE all px", "MSE 真值变化区域", "change IoU", "n transitions", "effector MAE px", "holding acc"], rows)
        L.append("")
    L.append("### G2 迁移测试（只在 test 上；从未参与训练/选模）")
    L.append("")
    rows = []
    for suite in G2_SUITES:
        a = report["prediction"][suite]["action"]
        n = report["prediction"][suite]["no_action"]
        rows.append([suite, str(a["n_transitions"]), _fmt(a["copy_mse_changed_region"], 5), _fmt(a["mse_changed_region"], 5), _fmt(n["mse_changed_region"], 5), _fmt(a["change_iou"], 3), _pct(a["holding_acc"])])
    L += _table(["suite", "n", "copy MSE 变化区", "action MSE 变化区", "no_action MSE 变化区", "change IoU", "holding acc"], rows)
    L.append("")
    L.append("## 3. 开环多步 rollout（从每场景首帧出发，输入动作序列，预测反馈为输入）")
    L.append("")
    rows = []
    for h in range(1, ROLLOUT_HORIZON + 1):
        ba = report["rollout"]["base_test"]["action"].get(f"horizon_{h}")
        bn = report["rollout"]["base_test"]["no_action"].get(f"horizon_{h}")
        ia = report["rollout"]["interventions_test"]["action"].get(f"horizon_{h}")
        inn = report["rollout"]["interventions_test"]["no_action"].get(f"horizon_{h}")
        if not (ba and bn and ia and inn):
            continue
        def _chg(x, key="mse_changed_region"):
            return _fmt(x[key], 5) if x.get("changed_pixels", 1) > 0 else "— (无真实变化像素)"

        rows.append([str(h), str(ba.get("changed_pixels")), _chg(ba, "copy_mse_changed_region"), _chg(ba), _chg(bn), _fmt(ia["mse_changed_region"], 5), _fmt(inn["mse_changed_region"], 5), _fmt(ba["copy_mse_all"], 5), _fmt(ba["mse_all"], 5)])
    L += _table(["horizon", "base 真实变化像素数", "base copy 变化区", "base action 变化区", "base no_action 变化区", "G3 action 变化区", "G3 no_action 变化区", "base copy MSE all", "base action MSE all"], rows)
    L.append("")
    L.append("注意：copy 基线在 horizon h 预测的是**首帧原样复制**；rollout 使用模型自己预测的帧/effector/holding 作为下一步输入。base 场景以 1–2 步 noop 热身，因此 horizon 1–2 没有真实变化像素，变化区 MSE 在数学上无定义（显示为 —）；此时 all-pixel MSE 显示模型输出有轻微重建误差，而 copy 精确为 0。不能把这两个 0 当成模型完美预测变化区。")
    L.append("")
    L.append("## 4. G3 成对干预（相同初态、仅首动作不同、后续动作相同）")
    L.append("")
    rows = []
    for name in ("action", "no_action"):
        for h in range(1, ROLLOUT_HORIZON + 1):
            c = report["counterfactual"][name].get(f"horizon_{h}")
            if not c:
                continue
            rows.append([name, str(h), str(c["n_pairs_with_true_visual_difference"]), _fmt(c["mean_direction_cosine_pred_vs_true"], 4), _pct(c["fraction_of_pairs_model_predicts_some_difference"])])
    L += _table(["model", "horizon", "有真实视觉差异的配对数", "预测差异方向 vs 真实方向 余弦", "预测出差异的配对比例"], rows)
    L.append("")
    L.append("copy 与 no_action 对两分支给出相同预测，故预测差异恒为 0、方向余弦记 0（无正向反事实敏感性）。")
    L.append("")
    L.append("## 5. 表示探针（冻结编码器；线性/岭探针；oracle 只用于训练后的评估）")
    L.append("")
    for name in ("action", "no_action"):
        p = report["probes"][name]["attributes"].get("h")
        if p is None:
            continue
        L.append(f"### {name}（feature h: 20×20×64）")
        L.append("")
        rows = []
        ev = p.get("eval", {})
        for k in ("base_test",) + G2_SUITES:
            if k not in ev:
                continue
            e = ev[k]
            rows.append([k, str(e["n_objects"]), _pct(e["color_acc"]), _pct(e["shape_acc"]), _pct(e["both_acc"]), str(e.get("unseen_combo", {}).get("both_acc", "—"))])
        L += _table(["table", "objects", "colour acc", "shape acc", "both acc", "unseen combo both"], rows)
        L.append("")
        L.append(f"- leave-one-colour-out shape acc: `{p.get('leave_one_color_out_shape_acc')}`")
        L.append(f"- leave-one-shape-out colour acc: `{p.get('leave_one_shape_out_color_acc')}`")
        L.append(f"- continuous readouts: `{p.get('continuous_readouts')}`")
        L.append("")
    L.append("### 对象身份探针（相邻帧特征 top-1 匹配同一对象；h）")
    L.append("")
    rows = []
    for name in ("action", "no_action"):
        ip = report["probes"][name]["identity"]
        for k in ("base_test",) + G2_SUITES:
            x = ip[k]["h"]
            rows.append([name, k, _pct(x["top1_same_object_acc"]), str(x["n_object_frame_pairs"]), _pct(x["moving_subset"]["top1_same_object_acc"])])
    L += _table(["model", "table", "top-1 same object", "n pairs", "moving subset"], rows)
    L.append("")
    if "hand" in report.get("probes", {}):
        p = report["probes"]["hand"]["attributes"]["hand"]
        L.append("### E3 手工特征对照（Phase 0B 的 RGB 中位色彩 + 8×8 轮廓；同探针协议）")
        L.append("")
        rows = []
        for k in ("base_test",) + G2_SUITES:
            e = p.get("eval", {}).get(k)
            if e is None:
                continue
            rows.append([k, str(e["n_objects"]), _pct(e["color_acc"]), _pct(e["shape_acc"]), _pct(e["both_acc"])])
        L += _table(["table", "matched objects", "colour acc", "shape acc", "both acc"], rows)
        L.append("")
        L.append("该对照只包含手工感知能匹配到真值的对象（未匹配对象不计入分母），且它本身不是预测器；不可与像素模型的预测误差直接比较。")
        L.append("")
    L.append("## 6. 判读与限制")
    L.append("")
    for c in report.get("caveats", []):
        L.append(f"- {c}")
    L.append("")
    return "\n".join(L)
