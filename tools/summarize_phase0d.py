"""Aggregate formal Phase 0D per-seed result.json files into summary.json + console tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pct(x):
    return "—" if x is None else f"{x * 100:.1f}%"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "runs/phase0d"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    args = ap.parse_args()
    root = Path(args.root)
    results = []
    for seed in args.seeds:
        p = root / f"seed-{seed}" / "result.json"
        if not p.is_file():
            print("MISSING", p)
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        results.append(r)
        inc = r["incremental"]
        print(f"\n===== seed {seed} =====")
        print("stream", inc["stream_length"], inc["segment_ends"], "missing", inc["missing_features"])
        for cp in inc["checkpoints"]:
            ev = cp["evals"].get("stage1") or cp["evals"].get("stage2")
            sub = {k: (v["both_acc"] if v else None) for k, v in ev["subsets"].items()}
            extra = ""
            if "variation" in cp["evals"]:
                extra = f" variation={pct(cp['evals']['variation']['both_acc'])}"
            print(
                f"  step {cp['step']:4d} {cp['segment']:<16s} protos={cp['prototype_counts']} comp={cp['composition_cells']} "
                f"acc C/S/B={pct(ev['color_acc'])}/{pct(ev['shape_acc'])}/{pct(ev['both_acc'])} subsets={sub}{extra}"
            )
        t = inc["timings"]
        for k in ("generation", "data_loading", "inference_perception_assignment", "learning_update", "evaluation"):
            print(f"  {k}: n={t[k].get('n')} mean_ms={t[k].get('mean_ms')} total_ms={t[k].get('total_ms')} p95={t[k].get('p95_ms')}")
        print("  loop_wall_ms", t["loop_wall_ms"], "stats", inc["stats"])
        print("  memory", inc["memory"])
        lvf = r["local_vs_full"]
        print("  --- local vs full ---")
        for cp in lvf["checkpoints"]:
            out = []
            for name in ("local", "full_refit"):
                x = cp[name]
                ev = x["evals"].get("stage1") or x["evals"].get("stage2")
                subs = {k: (v["both_acc"] if v else None) for k, v in ev["subsets"].items()}
                extra = ""
                if "variation" in x["evals"]:
                    extra = f" var={pct(x['evals']['variation']['both_acc'])}"
                out.append(
                    f"{name}: protos={x['prototype_counts']} comp={x['composition_cells']} C/S/B={pct(ev['color_acc'])}/{pct(ev['shape_acc'])}/{pct(ev['both_acc'])} subs={subs} stats={x['stats']}{extra}"
                )
            print(f"  step {cp['step']:4d} {cp['segment']}")
            for o in out:
                print("    " + o)
        print("  lvf timings", {k: lvf["timings"][k] for k in ("local_learning_update", "full_refit_update", "loop_wall_ms", "evaluation")})
        print("  lvf stats", lvf["stats"])
        print("  resume", r["resume"])
        print("  replay", r["replay"])
    summary = {"root": str(root), "seeds": args.seeds, "n_seeds": len(results), "results": results}
    out = root / "summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("\nwrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
