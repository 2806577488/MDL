"""R2 objective-design sweep on INDEPENDENT tuning probe pools (offset +50000).

Never used as the final test numbers; final probes stay at their default seeds.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mdl.r1.experience import generate_experience_bank
from mdl.r1.perception import (
    EncoderConfig,
    encode_frames,
    representation_report,
    train_temporal_encoder,
)
from mdl.r1.probes import build_probe_pools


def main() -> int:
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    bank = generate_experience_bank(range(1000, 1300), n_steps=8, backgrounds=("dark", "slate", "light"), bg_change_prob=0.6, start_attached_prob=0.5)
    pools = build_probe_pools(n_per_combo=6, seed_offset=50000)
    print("[tune] bank", len(bank), "pools", {k: len(v) for k, v in pools.items()}, "gen", round(time.perf_counter() - t0, 2), flush=True)
    variants = {
        "v3_action_0.5": dict(rec_weight=0.0, action_weight=0.5, edge_weight=0.0, focal_gamma=0.0),
        "v3_action_1.0": dict(rec_weight=0.0, action_weight=1.0, edge_weight=0.0, focal_gamma=0.0),
        "v3_action_0.5_recon_0.5": dict(rec_weight=0.5, action_weight=0.5, edge_weight=0.0, focal_gamma=0.0),
        "v3_recon_1_edge_5": dict(rec_weight=1.0, action_weight=0.0, edge_weight=5.0, focal_gamma=0.0),
        "v3_action_0.5_recon_1_edge_5": dict(rec_weight=1.0, action_weight=0.5, edge_weight=5.0, focal_gamma=0.0),
    }
    results = {}
    for name, kw in variants.items():
        t1 = time.perf_counter()
        cfg = EncoderConfig(steps=800, seed=1000, **kw)
        model, tr = train_temporal_encoder(bank, cfg, device=device, seed=1000, verbose=False)
        embs = {k: encode_frames(model, p.frames, device=device) for k, p in pools.items()}
        rep = representation_report(embs, pools)
        results[name] = {"config": {**cfg.__dict__, "channels": list(cfg.channels)}, "train": tr, "report": rep, "elapsed_sec": round(time.perf_counter() - t1, 2)}
        print(
            f"[tune] {name}: loss={tr['loss_last']:.3f} acc={tr['nce_acc_last20']:.3f} params={tr['params']} "
            f"base C/S/B={rep['suites']['base']['color_acc']}/{rep['suites']['base']['shape_acc']}/{rep['suites']['base']['both_acc']} "
            f"rank={rep['embedding_stats']['effective_rank_probe_fit']} time={results[name]['elapsed_sec']}s",
            flush=True,
        )
    out = ROOT / "runs/r1/r2_tuning_results.json"
    out.write_text(json.dumps({"format": "mdl-phase0d-r1-r2-tuning-v0.1", "probe_seed_offset": 50000, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[tune] wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
