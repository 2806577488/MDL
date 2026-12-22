"""Run Q1-R2.2 Task 1: reload/recompute Q1 baseline and audit the experience stream.

Usage:
  .venv\\Scripts\\python.exe tools\\q1_r2_2_baseline_audit.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mdl.q1.experience import generate_q1_bank
from mdl.q1_r2_2.audit import data_audit, reload_baseline


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", default=str(ROOT / "runs/q1_r2_2"))
    ap.add_argument("--skip-baseline", action="store_true")
    ap.add_argument("--skip-data", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    result = {
        "format": "mdl-q1-r2.2-baseline-audit-v1",
        "device_requested": args.device,
        "platform": platform.platform(),
        "python": sys.version,
    }
    if not args.skip_baseline:
        print("[audit] reloading and re-evaluating 5 formal S3_SIL D_online checkpoints...", flush=True)
        tb = time.perf_counter()
        result["baseline_reload"] = reload_baseline(ROOT, device=args.device)
        result["baseline_reload"]["elapsed_sec"] = round(time.perf_counter() - tb, 3)
        print("[audit] baseline all_configs_ok=", result["baseline_reload"]["all_configs_ok"],
              "all_metrics_reproduced_within_1e4=", result["baseline_reload"]["all_metrics_reproduced_within_1e4"],
              "max_abs_diff=", result["baseline_reload"]["max_abs_metric_diff_all"], flush=True)
    if not args.skip_data:
        print("[audit] generating train/val/test episode banks and computing data audit...", flush=True)
        td = time.perf_counter()
        train, val, test = generate_q1_bank("train"), generate_q1_bank("val"), generate_q1_bank("test")
        result["data_audit"] = data_audit(train, val, test)
        result["data_audit"]["elapsed_sec"] = round(time.perf_counter() - td, 3)
        print("[audit] data budgets:", {k: v["budget"] for k, v in result["data_audit"]["per_split"].items()}, flush=True)
    result["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    out_path = out_dir / "baseline_audit.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[audit] wrote", out_path, "elapsed", result["elapsed_sec"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
