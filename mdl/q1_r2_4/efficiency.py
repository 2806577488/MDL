"""Task 4: actual-observation efficiency/quality metrics (Oracle only for scoring)."""

from __future__ import annotations

import numpy as np


def _stats(vals) -> dict:
    a = np.asarray([float(v) for v in vals if v is not None and np.isfinite(float(v))], dtype=np.float64)
    if len(a) == 0:
        return {"n": 0, "mean": None, "median": None, "std": None, "min": None, "max": None}
    return {
        "n": int(len(a)), "mean": round(float(a.mean()), 5), "median": round(float(np.median(a)), 5),
        "std": round(float(a.std(ddof=1)), 5) if len(a) > 1 else 0.0,
        "min": round(float(a.min()), 5), "max": round(float(a.max()), 5),
    }


def efficiency_summary(episodes: list[dict]) -> dict:
    """Summarize what the camera actually observed; all oracle fields are scoring-only."""
    vis_px, full_px, vis_frac, clip_frac, occ_frac, bbox_side = [], [], [], [], [], []
    centre_x, centre_y, zoom_vals, panx_vals, pany_vals = [], [], [], [], []
    visible_frames = 0; in_view_frames = 0; edge_frames = 0; total_frames = 0
    for ep in episodes:
        for tr in ep["oracle"]["truth"]:
            total_frames += 1
            r = tr["r24"]
            vis = int(r["object_visible_pixels"]); full = max(int(r["object_area"]), 1)
            inview = int(r["object_area_in_view"])
            vis_px.append(vis); full_px.append(full); vis_frac.append(vis / full)
            clip_frac.append(1.0 - min(1.0, inview / full))
            occ_frac.append(float(r.get("object_occluded_fraction", 0.0)))
            if vis > 0:
                visible_frames += 1
            if inview > 0:
                in_view_frames += 1
            bbox = r.get("object_bbox")
            if bbox is not None:
                bbox_side.append(max(bbox[2] - bbox[0], bbox[3] - bbox[1]))
                if bbox[0] <= 2 or bbox[1] <= 2 or bbox[2] >= 78 or bbox[3] >= 78:
                    edge_frames += 1
            c = r.get("object_center")
            if c is not None:
                centre_x.append(float(c[0])); centre_y.append(float(c[1]))
            z = float(r["camera_true_state"]["zoom"])
            zoom_vals.append(z); panx_vals.append(float(r["camera_true_state"]["pan_x"])); pany_vals.append(float(r["camera_true_state"]["pan_y"]))
    z = np.asarray(zoom_vals, dtype=np.float64)
    unique_z = sorted(set(round(float(v), 3) for v in zoom_vals))
    # Coverage of zoom conditions: bins of 0.25 in [-1,1].
    bin_edges = np.linspace(-1.0, 1.0, 9)
    hist, _ = np.histogram(z, bins=bin_edges)
    zoom_hist = {f"{round(float(bin_edges[i]),2)}..{round(float(bin_edges[i+1]),2)}": int(hist[i]) for i in range(len(hist))}
    return {
        "format": "mdl-q1-r2.4-observation-efficiency-v1",
        "n_episodes": len(episodes), "n_observations": total_frames,
        "object_visible_rate": round(visible_frames / max(total_frames, 1), 4),
        "object_in_view_rate": round(in_view_frames / max(total_frames, 1), 4),
        "visible_object_pixels": _stats(vis_px),
        "full_projected_object_area_px": _stats(full_px),
        "visible_fraction_of_full_object": _stats(vis_frac),
        "clipping_fraction_mean": round(float(np.mean(clip_frac)), 4),
        "occlusion_fraction_mean": round(float(np.mean(occ_frac)), 4),
        "object_bbox_max_side_px": _stats(bbox_side),
        "object_center_normalized": {"x": _stats(centre_x), "y": _stats(centre_y)},
        "object_center_positions": {"x_mean": _stats(centre_x)["mean"], "y_mean": _stats(centre_y)["mean"],
                                    "x_std": _stats(centre_x)["std"], "y_std": _stats(centre_y)["std"]},
        "frames_object_bbox_touches_frame_edge": int(edge_frames),
        "edge_touch_rate": round(edge_frames / max(len([b for b in bbox_side]), 1), 4),
        "zoom": {**_stats(zoom_vals), "unique_rounded_values": len(unique_z), "unique_values_first20": unique_z[:20],
                 "fraction_nonzero": round(float(np.mean(z != 0.0)), 4), "histogram_0.25_bins": zoom_hist,
                 "q10": round(float(np.quantile(z, 0.1)), 4), "q50": round(float(np.quantile(z, 0.5)), 4),
                 "q90": round(float(np.quantile(z, 0.9)), 4)},
        "pan_x": _stats(panx_vals), "pan_y": _stats(pany_vals),
    }
