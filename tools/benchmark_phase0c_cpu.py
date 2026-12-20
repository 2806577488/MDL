"""Phase 0D Task 0D-1: CPU-only microbenchmark of the original Phase 0C CNN.

Run with the torch-enabled venv (never uses CUDA; CUDA_VISIBLE_DEVICES is cleared):
    set CUDA_VISIBLE_DEVICES=
    .venv\\Scripts\\python.exe tools\\benchmark_phase0c_cpu.py
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image

import torch

from mdl.phase0c.model import load_checkpoint, world_loss
from mdl.phase0d.bench import process_memory_bytes


def _load_transitions(split_dir: Path, n: int):
    rows = []
    with (split_dir / "transitions.jsonl").open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            rows.append(json.loads(line))
    return rows


def _frame(split_dir: Path, rel: str) -> np.ndarray:
    with Image.open(split_dir / rel) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def main() -> int:
    torch.set_num_threads(1)
    torch.manual_seed(0)
    run = ROOT / "runs/phase0c/seed-20261220"
    model_path = run / "models/action/model.pt"
    model, meta = load_checkpoint(model_path, map_location="cpu")
    model.eval()
    split_dir = run / "data/base/visible/test"
    rows = _load_transitions(split_dir, 16)
    frames0 = np.stack([_frame(split_dir, r["observation"]) for r in rows])
    frames1 = np.stack([_frame(split_dir, r["next_observation"]) for r in rows])
    sensors = np.asarray([[r["sensors"]["effector"][0], r["sensors"]["effector"][1], r["sensors"]["holding"]] for r in rows], dtype=np.float32)
    next_sensors = np.asarray([[r["next_sensors"]["effector"][0], r["next_sensors"]["effector"][1], r["next_sensors"]["holding"]] for r in rows], dtype=np.float32)
    actions = np.asarray([r["action"] for r in rows], dtype=np.float32)

    def tensor(rgb_u8):
        return torch.from_numpy(rgb_u8.astype(np.float32) / 255.0).permute(0, 3, 1, 2).contiguous()

    x_all, y_all = tensor(frames0), tensor(frames1)
    sens_all, nsens_all = torch.from_numpy(sensors), torch.from_numpy(next_sensors)
    act_all = torch.from_numpy(actions)

    mem0 = process_memory_bytes()
    n_params = int(model.n_params())
    state_bytes = int(sum(p.numel() * p.element_size() for p in model.state_dict().values()))
    file_bytes = int(model_path.stat().st_size)
    # Warm-up and single-transition CPU inference latency.
    with torch.no_grad():
        for _ in range(3):
            model(x_all[:1], sens_all[:1], act_all[:1])
        lat = []
        for _ in range(20):
            t0 = time.perf_counter_ns()
            model(x_all[:1], sens_all[:1], act_all[:1])
            lat.append((time.perf_counter_ns() - t0) / 1e6)
        wmse = float(world_loss(model(x_all[:4], sens_all[:4], act_all[:4]), {
            "frame": x_all[:4], "next_frame": y_all[:4], "next_sensors": nsens_all[:4]
        }, model.cfg)["pred_mse"].item())
    # CPU-only single optimizer step microbenchmark (batch 8; not a full training run).
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    step_ms = []
    for _ in range(2):
        t0 = time.perf_counter_ns()
        out = model(x_all[:8], sens_all[:8], act_all[:8])
        losses = world_loss(out, {"frame": x_all[:8], "next_frame": y_all[:8], "next_sensors": nsens_all[:8]}, model.cfg)
        opt.zero_grad(set_to_none=True)
        losses["loss"].backward()
        opt.step()
        step_ms.append((time.perf_counter_ns() - t0) / 1e6)
    mem1 = process_memory_bytes()
    # Historical training metadata (original GPU run; kept as reference).
    ts = json.loads((run / "models/action/train_summary.json").read_text(encoding="utf-8"))
    hist = {
        "device": ts.get("device"),
        "torch": ts.get("torch"),
        "params": ts.get("params"),
        "elapsed_sec": ts.get("elapsed_sec"),
        "epochs": ts["train_config"]["epochs"],
        "batch_size": ts["train_config"]["batch_size"],
        "train_examples": 10473 * ts["train_config"]["epochs"],
        "optimizer_steps": (117 + 47) * ts["train_config"]["epochs"],
        "source": "runs/phase0c/seed-20261220/models/action/train_summary.json (+ train logs)",
    }
    out = {
        "format": "mdl-phase0d-v0.1",
        "kind": "phase0c_cpu_microbenchmark",
        "model": str(model_path.relative_to(ROOT)),
        "device": "cpu",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_used": False,
        "torch": torch.__version__,
        "torch_num_threads": 1,
        "params": n_params,
        "state_dict_bytes": state_bytes,
        "model_file_bytes": file_bytes,
        "cpu_inference_batch1_ms": {
            "n": len(lat),
            "mean": round(statistics.mean(lat), 3),
            "median": round(statistics.median(lat), 3),
            "min": round(min(lat), 3),
            "max": round(max(lat), 3),
        },
        "cpu_training_step_batch8_ms": step_ms,
        "memory": {"before_model_load": mem0, "after_benchmark": mem1},
        "historical_gpu_training": hist,
        "note": "CPU-only inference/evaluation path is the existing Phase0C model with --device cpu. Full Phase0C training was not re-run on CPU; historical GPU training cost is reported separately and is not same-budget as Phase 0D online learners.",
    }
    path = ROOT / "runs/phase0d/phase0c_cpu_bench.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
