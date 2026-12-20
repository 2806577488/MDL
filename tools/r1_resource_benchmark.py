"""Phase 0D-R1 resource benchmark: CPU vs GPU for the Phase 0C CNN + CPU OPAL + handcrafted front-end.

Run from the MDL directory with the torch/CUDA-enabled venv:
    .venv\\Scripts\\python.exe tools\\r1_resource_benchmark.py
Output (default):
    runs/r1/resource_benchmark.json

What is measured (all numbers in the JSON come from this run unless a section is
explicitly marked as historical/reference):

* Phase 0C action CNN (checkpoint runs/phase0c/seed-20261220/models/action/model.pt)
  - CPU batch=1 forward latency after 3 warm-ups, >=20 timed repetitions (default 30).
  - CUDA batch=1 forward latency on the same input: synchronized wall time AND
    per-iteration CUDA event time (start.record() ... end.record(); synchronize).
  - CUDA batch=B (default 16) throughput: synchronized wall time and CUDA events,
    reported as batch total and per-example ms.
  - PyTorch CUDA peak allocated/reserved memory for this process (reset_peak_memory_stats
    after moving model+inputs to the device, before warm-ups + timed loops),
    whole-process peak working set (Windows) snapshots, and device-wide nvidia-smi memory.
  - Params / state_dict bytes / checkpoint file bytes + SHA-256.
* OPAL on CPU (mdl.phase0d): staged_stream(seed=7), full 1200-experience stream;
  generation, perception, assignment, learning update and evaluation timed separately;
  final stats (prototypes, composition cells, scalar/structure writes, state bytes) and
  a prefix summary for the first 300 experiences. Seed 7 is a microbenchmark stream only.
* Handcrafted front-end on CPU: single_object_features() per-frame timing over 100
  frames rendered before timing (generation excluded).
* Historical Phase 0C GPU training metadata read from saved train_summary.json files
  (NOT re-run here); derived examples/optimizer-step counts from saved transition files.
* Previous Phase 0D-1 CPU-only microbenchmark JSON, kept only as a comparison reference.

The script never clears CUDA_VISIBLE_DEVICES and does not print environment secrets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mdl.phase0d.bench import process_memory_bytes  # noqa: E402  (numpy only)

try:  # torch is optional for importing this module (e.g. bundled-Python tests)
    import torch
except Exception:  # pragma: no cover - depends on interpreter
    torch = None

FORMAT = "mdl-phase0d-r1-resource-benchmark-v0.1"
DEFAULT_OUT = "runs/r1/resource_benchmark.json"
MIB = 1024.0 * 1024.0


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _round(value: float, nd: int = 5) -> float:
    return round(float(value), nd)


def _mib(value: int | float | None) -> float | None:
    return None if value is None else round(float(value) / MIB, 3)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def summarize_ms(values_ms: list[float] | np.ndarray, *, raw_key: str = "each_ms", nd: int = 5) -> dict[str, Any]:
    """mean/median/p95/min/max/stdev/total in milliseconds plus rounded raw samples."""
    arr = np.asarray(values_ms, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0}
    out: dict[str, Any] = {
        "n": int(arr.size),
        "total_ms": _round(arr.sum(), nd),
        "mean_ms": _round(arr.mean(), nd),
        "median_ms": _round(np.median(arr), nd),
        "p95_ms": _round(np.percentile(arr, 95), nd),
        "min_ms": _round(arr.min(), nd),
        "max_ms": _round(arr.max(), nd),
        "stdev_ms": _round(arr.std(ddof=1), nd) if arr.size > 1 else 0.0,
    }
    out[raw_key] = [_round(v, nd) for v in arr.tolist()]
    return out


def _summary_ns(values_ns: list[int], *, raw_key: str = "each_ms") -> dict[str, Any]:
    return summarize_ms([v / 1e6 for v in values_ns], raw_key=raw_key)


def memory_snapshot() -> dict[str, Any]:
    """Whole-process working-set snapshot (Windows PeakWorkingSet; POSIX fallback = maxrss)."""
    snap = dict(process_memory_bytes())
    if snap.get("available"):
        for key in ("working_set_bytes", "peak_working_set_bytes"):
            if key in snap:
                snap[key.replace("_bytes", "_mib")] = _mib(snap[key])
    snap["scope"] = (
        "whole Python process, not model-only (Windows GetProcessMemoryInfo via mdl.phase0d.bench.process_memory_bytes)"
        if os.name == "nt"
        else "whole Python process maxrss fallback (POSIX)"
    )
    return snap


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def nvidia_smi_query() -> dict[str, Any]:
    """Device-wide nvidia-smi snapshot (not per-process attribution)."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
        if cp.returncode != 0:
            return {"available": False, "error": (cp.stderr or cp.stdout or "").strip()[:400]}
        gpus: list[dict[str, Any]] = []
        for line in cp.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 6:
                try:
                    gpus.append(
                        {
                            "index": int(parts[0]),
                            "name": parts[1],
                            "memory_total_mib": float(parts[2]),
                            "memory_used_mib": float(parts[3]),
                            "memory_free_mib": float(parts[4]),
                            "utilization_gpu_percent": float(parts[5]),
                        }
                    )
                    continue
                except ValueError:
                    pass
            if line.strip():
                gpus.append({"raw": line.strip()})
        return {
            "available": bool(gpus),
            "gpus": gpus,
            "source": "nvidia-smi; device-wide memory.used includes all processes (and desktop), not only this Python process",
        }
    except Exception as exc:  # nvidia-smi missing / timeout
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

def collect_environment_cpu() -> dict[str, Any]:
    env: dict[str, Any] = {
        "format": FORMAT,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_executable_kind": "venv" if sys.prefix != sys.base_prefix else "system/bundled",
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "numpy": np.__version__,
        "pillow": getattr(Image, "__version__", None),
        "torch": None if torch is None else torch.__version__,
        "torch_version_cuda": None if torch is None else torch.version.cuda,
        "torch_initial_num_threads": None if torch is None else int(torch.get_num_threads()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_used_for_which_measurements": "phase0c_cnn CUDA subsections only; OPAL and handcrafted are CPU-only numpy paths",
    }
    return env


def collect_environment_gpu(env: dict[str, Any]) -> None:
    if torch is None:
        env["cuda_available"] = False
        env["cuda_error"] = "PyTorch is not importable in this interpreter"
        return
    available = bool(torch.cuda.is_available())
    env["cuda_available"] = available
    env["cuda_device_count"] = int(torch.cuda.device_count()) if available else 0
    if not available:
        return
    props = torch.cuda.get_device_properties(0)
    env["gpu_name"] = props.name
    env["gpu_total_memory_bytes"] = int(props.total_memory)
    env["gpu_total_memory_mib"] = _mib(int(props.total_memory))
    env["gpu_compute_capability"] = f"{props.major}.{props.minor}"
    env["gpu_multiprocessor_count"] = int(getattr(props, "multi_processor_count", 0) or 0)
    try:
        env["cudnn_version"] = int(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None
    except Exception:
        env["cudnn_version"] = None


# ---------------------------------------------------------------------------
# Phase 0C CNN: CPU + CUDA
# ---------------------------------------------------------------------------

def _load_transitions(split_dir: Path, n: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with (split_dir / "transitions.jsonl").open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _read_frame(split_dir: Path, rel: str) -> np.ndarray:
    with Image.open(split_dir / rel) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def load_phase0c_context(root: Path, batch_size: int) -> dict[str, Any]:
    """Load the action checkpoint on CPU and build the fixed first-N test-transition batch."""
    if torch is None:
        raise RuntimeError("PyTorch is required (run with .venv\\Scripts\\python.exe)")
    from mdl.phase0c.model import load_checkpoint

    run = root / "runs/phase0c/seed-20261220"
    model_path = run / "models/action/model.pt"
    split_dir = run / "data/base/visible/test"
    n_rows = max(int(batch_size), 1)
    rows = _load_transitions(split_dir, n_rows)
    if len(rows) < n_rows:
        raise RuntimeError(f"only {len(rows)} test transitions available, need {n_rows}")
    frames0 = np.stack([_read_frame(split_dir, r["observation"]) for r in rows])
    frames1 = np.stack([_read_frame(split_dir, r["next_observation"]) for r in rows])
    sensors = np.asarray(
        [[r["sensors"]["effector"][0], r["sensors"]["effector"][1], r["sensors"]["holding"]] for r in rows],
        dtype=np.float32,
    )
    next_sensors = np.asarray(
        [[r["next_sensors"]["effector"][0], r["next_sensors"]["effector"][1], r["next_sensors"]["holding"]] for r in rows],
        dtype=np.float32,
    )
    actions = np.asarray([r["action"] for r in rows], dtype=np.float32)

    def nchw(rgb_u8: np.ndarray):
        return torch.from_numpy(rgb_u8.astype(np.float32) / 255.0).permute(0, 3, 1, 2).contiguous()

    x = nchw(frames0)
    y = nchw(frames1)
    model, meta = load_checkpoint(model_path, map_location="cpu")
    model.eval()
    ts = json.loads((run / "models/action/train_summary.json").read_text(encoding="utf-8"))
    state_bytes = int(sum(p.numel() * p.element_size() for p in model.state_dict().values()))
    return {
        "model": model,
        "meta": meta if isinstance(meta, dict) else {"raw": str(meta)},
        "x": x,
        "y": y,
        "sensors": torch.from_numpy(sensors),
        "next_sensors": torch.from_numpy(next_sensors),
        "actions": torch.from_numpy(actions),
        "n_rows": len(rows),
        "checkpoint_rel": str(model_path.relative_to(root)),
        "checkpoint_bytes": int(model_path.stat().st_size),
        "checkpoint_sha256": _sha256_file(model_path),
        "params": int(model.n_params()),
        "state_dict_bytes": state_bytes,
        "train_summary_model_config": ts.get("model_config"),
        "train_summary_epochs": int((ts.get("train_config") or {}).get("epochs", 0)),
        "test_split_rel": str(split_dir.relative_to(root)),
        "first_episode_id": rows[0].get("episode_id"),
        "first_step": rows[0].get("step"),
    }


def benchmark_phase0c_cpu(ctx: dict[str, Any], *, warmup: int, repeats: int, threads: int) -> None:
    """Batch=1 CPU forward latency. Mutates ctx (adds CPU outputs for CUDA parity)."""
    if torch is None:
        raise RuntimeError("PyTorch is required")
    torch.set_num_threads(int(threads))
    torch.manual_seed(0)
    model = ctx["model"].eval()
    x1 = ctx["x"][:1]
    s1 = ctx["sensors"][:1]
    a1 = ctx["actions"][:1]
    with torch.no_grad():
        for _ in range(int(warmup)):
            out = model(x1, s1, a1)
        wall_ms: list[float] = []
        # time.thread_time_ns() has coarse (~15.6 ms) granularity on Windows, so a
        # per-iteration thread-time sample is meaningless here.  Measure one aggregate
        # pair around the whole timed block instead and label it as coarse.
        thread0 = time.thread_time_ns()
        for _ in range(int(repeats)):
            t0 = time.perf_counter_ns()
            out = model(x1, s1, a1)
            t1 = time.perf_counter_ns()
            wall_ms.append((t1 - t0) / 1e6)
        thread1 = time.thread_time_ns()
    thread_total_ms = (thread1 - thread0) / 1e6
    ctx["cpu_out_frame"] = out["next_frame"].detach().clone()
    ctx["cpu_out_sensors"] = out["sensors"].detach().clone()
    ctx["cpu_infer_ms"] = summarize_ms(wall_ms)
    ctx["cpu_infer_thread_time_ms"] = {
        "n": int(repeats),
        "aggregate_total_ms": _round(thread_total_ms, 3),
        "aggregate_mean_ms": _round(thread_total_ms / float(repeats), 5),
        "scope": "one coarse time.thread_time_ns() pair around the whole N-repeat timed block on the calling thread; Windows thread_time granularity is ~15.6 ms, so this is NOT used as per-iteration latency",
    }
    ctx["cpu_timing"] = {
        "n": int(repeats),
        "warmup": int(warmup),
        "batch_size": 1,
        "torch_num_threads": int(threads),
        "torch_num_interop_threads": int(torch.get_num_interop_threads()),
        "wall_timer": "time.perf_counter_ns around each model(...) forward; CPU only, no CUDA initialised yet",
        "thread_timer": "coarse aggregate time.thread_time_ns() over the whole timed block (calling thread); per-iteration thread_time is quantised on Windows and is not reported",
        "device": "cpu",
    }


def benchmark_phase0c_cuda(ctx: dict[str, Any], *, warmup: int, repeats: int, batch_size: int) -> None:
    """CUDA batch=1 and batch=B timing, VRAM peaks and CPU/CUDA parity. Mutates ctx."""
    if torch is None:
        raise RuntimeError("PyTorch is required")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.cuda.set_device(0)
    torch.manual_seed(0)
    device = torch.device("cuda:0")
    model = ctx["model"].to(device).eval()
    x = ctx["x"].to(device)
    s = ctx["sensors"].to(device)
    a = ctx["actions"].to(device)
    x1, s1, a1 = x[:1], s[:1], a[:1]
    xb, sb, ab = x[:batch_size], s[:batch_size], a[:batch_size]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    vram_before = {
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "allocated_mib": _mib(int(torch.cuda.memory_allocated())),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "reserved_mib": _mib(int(torch.cuda.memory_reserved())),
        "note": "model inputs + model after .to(cuda); before warm-ups; reset_peak_memory_stats() was called just before this snapshot",
    }
    wall1: list[float] = []
    event1: list[float] = []
    wallb: list[float] = []
    eventb: list[float] = []
    with torch.no_grad():
        for _ in range(int(warmup)):
            out1 = model(x1, s1, a1)
            outb = model(xb, sb, ab)
        torch.cuda.synchronize()
        for _ in range(int(repeats)):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            e0.record()
            out1 = model(x1, s1, a1)
            e1.record()
            torch.cuda.synchronize()
            t1 = time.perf_counter_ns()
            wall1.append((t1 - t0) / 1e6)
            event1.append(float(e0.elapsed_time(e1)))
        for _ in range(int(repeats)):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            e0.record()
            outb = model(xb, sb, ab)
            e1.record()
            torch.cuda.synchronize()
            t1 = time.perf_counter_ns()
            wallb.append((t1 - t0) / 1e6)
            eventb.append(float(e0.elapsed_time(e1)))
        torch.cuda.synchronize()

    peak_alloc = int(torch.cuda.max_memory_allocated())
    peak_reserved = int(torch.cuda.max_memory_reserved())

    gpu_frame = out1["next_frame"].detach().to("cpu", torch.float32)
    gpu_sensors = out1["sensors"].detach().to("cpu", torch.float32)
    diff_frame = float((gpu_frame - ctx["cpu_out_frame"].to(torch.float32)).abs().max().item())
    diff_sensors = float((gpu_sensors - ctx["cpu_out_sensors"].to(torch.float32)).abs().max().item())

    per_ex_wall = [v / float(batch_size) for v in wallb]
    per_ex_event = [v / float(batch_size) for v in eventb]
    mean_batch_wall = float(np.mean(wallb))
    cuda_single = summarize_ms(wall1)
    cuda_single["cuda_event"] = summarize_ms(event1)
    cuda_single["timer"] = (
        "each repetition: torch.cuda.synchronize() -> perf_counter_ns -> CUDA event start.record() -> model(...) -> "
        "event end.record() -> torch.cuda.synchronize() -> perf_counter_ns; 'each_ms' is synchronized wall time, "
        "'cuda_event' is CUDA event elapsed time"
    )
    batch = summarize_ms(per_ex_wall)
    batch.update(
        {
            "batch_size": int(batch_size),
            "throughput_examples_per_sec": round(float(batch_size) / (mean_batch_wall / 1000.0), 2),
            "batch_total_ms": summarize_ms(wallb),
            "cuda_event_total_ms": summarize_ms(eventb),
            "cuda_event_per_example_ms": summarize_ms(per_ex_event),
            "timer": "same synchronized wall clock as cuda_infer_ms, forward on a fixed batch of B test transitions; per-example = total / B",
        }
    )

    ctx["model"] = model
    ctx["x"] = x
    ctx["sensors"] = s
    ctx["actions"] = a
    ctx["cuda_infer_ms"] = cuda_single
    ctx["cuda_batch_per_example_ms"] = batch
    ctx["peak_vram_allocated"] = {"bytes": peak_alloc, "mib": _mib(peak_alloc)}
    ctx["peak_vram_reserved"] = {"bytes": peak_reserved, "mib": _mib(peak_reserved)}
    ctx["vram_before_inference"] = vram_before
    ctx["vram_measurement"] = (
        "torch.cuda.reset_peak_memory_stats() after moving model+inputs to cuda and before warm-ups + timed loops; "
        "torch.cuda.max_memory_allocated() / max_memory_reserved() read after torch.cuda.synchronize(); "
        "PyTorch current-process CUDA allocations only (context/allocator pool semantics apply)"
    )
    ctx["cuda_parity"] = {
        "max_abs_diff_next_frame": round(diff_frame, 8),
        "max_abs_diff_sensors": round(diff_sensors, 8),
        "note": "same checkpoint + same row-0 input, float32 CPU forward vs CUDA forward; small numeric differences are expected",
    }
    ctx["cuda_device_name"] = torch.cuda.get_device_name(0)


# ---------------------------------------------------------------------------
# OPAL on CPU (Phase 0D module) + handcrafted front-end
# ---------------------------------------------------------------------------

def benchmark_opal_cpu(*, seed: int = 7, eval_checkpoints: tuple[int, ...] = (600, 750, 1050, 1200)) -> dict[str, Any]:
    """Measure OPAL on one full staged stream (seed 7 = microbenchmark seed, not a formal 0D seed)."""
    from mdl.phase0d.eval import build_eval_pools
    from mdl.phase0d.experiments import checkpoint_eval
    from mdl.phase0d.features import single_object_features
    from mdl.phase0d.opal import OnlinePrototypeLearner, OpalConfig
    from mdl.phase0d.streams import staged_stream

    mem_before = memory_snapshot()
    cfg = OpalConfig()
    pools_t0 = time.perf_counter_ns()
    pools = build_eval_pools()
    pools_build_ms = (time.perf_counter_ns() - pools_t0) / 1e6
    stream = staged_stream(seed)
    learner = OnlinePrototypeLearner(cfg)
    gen_ns: list[int] = []
    perc_ns: list[int] = []
    assign_ns: list[int] = []
    update_ns: list[int] = []
    eval_ns: list[int] = []
    eval_events: list[dict[str, Any]] = []
    missing = 0
    stats_at_300: dict[str, Any] | None = None
    loop_t0 = time.perf_counter_ns()
    for i in range(stream.length):
        t0 = time.perf_counter_ns()
        frame, _truth = stream.experience(i)
        t1 = time.perf_counter_ns()
        gen_ns.append(t1 - t0)
        feats = single_object_features(frame)
        t2 = time.perf_counter_ns()
        perc_ns.append(t2 - t1)
        if feats is None:
            missing += 1
        else:
            a0 = time.perf_counter_ns()
            learner.assign(feats)
            a1 = time.perf_counter_ns()
            assign_ns.append(a1 - a0)
            b0 = time.perf_counter_ns()
            learner.learn(feats, frame)
            b1 = time.perf_counter_ns()
            update_ns.append(b1 - b0)
        if i + 1 == 300:
            stats_at_300 = learner.stats()
        if i + 1 in eval_checkpoints:
            e0 = time.perf_counter_ns()
            ev = checkpoint_eval(learner, i + 1, pools)
            e1 = time.perf_counter_ns()
            eval_ns.append(e1 - e0)
            compact: dict[str, Any] = {"step": i + 1, "ms": _round((e1 - e0) / 1e6, 4), "segments": {}}
            for seg_name, seg_eval in ev.items():
                compact["segments"][seg_name] = {
                    "n_test": seg_eval.get("n_test"),
                    "color_acc": seg_eval.get("color_acc"),
                    "shape_acc": seg_eval.get("shape_acc"),
                    "both_acc": seg_eval.get("both_acc"),
                    "n_color_prototypes": seg_eval.get("n_color_prototypes"),
                    "n_shape_prototypes": seg_eval.get("n_shape_prototypes"),
                    "n_composition_cells": seg_eval.get("n_composition_cells"),
                }
            eval_events.append(compact)
    loop_wall_ms = (time.perf_counter_ns() - loop_t0) / 1e6
    stats = learner.stats()
    mem_after = memory_snapshot()

    color_protos = np.asarray(learner.color_protos)
    shape_protos = np.asarray(learner.shape_protos)
    replay_bytes = int(sum(e["frame"].nbytes for e in learner.replay))
    derived = {
        "color_prototype_floats": int(color_protos.size),
        "shape_prototype_floats": int(shape_protos.size),
        "prototype_floats_total": int(color_protos.size + shape_protos.size),
        "prototype_bytes_total": int(color_protos.nbytes + shape_protos.nbytes),
        "replay_frame_bytes": replay_bytes,
        "replay_entries": len(learner.replay),
        "composition_cells": len(learner.composition),
        "structure_writes_per_experience": round(stats["structure_writes"] / max(stats["experiences"], 1), 4),
        "scalar_writes_per_experience": round(stats["scalar_writes"] / max(stats["experiences"], 1), 4),
        "update_mean_ms_per_experience": _round(np.mean(update_ns) / 1e6, 5) if update_ns else None,
    }

    def prefix(n: int) -> dict[str, Any]:
        return {
            "n_experiences": min(n, len(update_ns)),
            "note": "prefix of the same 1200-experience run; not a separate run",
            "generation_ms": _summary_ns(gen_ns[:n]),
            "perception_ms": _summary_ns(perc_ns[:n]),
            "prototype_assignment_ms": _summary_ns(assign_ns[:n]),
            "learning_update_ms": _summary_ns(update_ns[:n]),
        }

    return {
        "device": "cpu",
        "implementation": "mdl.phase0d.opal.OnlinePrototypeLearner (non-gradient local prototype EMA; numpy only)",
        "config": asdict(cfg),
        "stream": {
            "seed": int(seed),
            "name": "staged",
            "length": int(stream.length),
            "segments": {"stage1": 600, "novel_combo": 150, "new_values": 300, "slight_variation": 150},
            "note": "seed 7 is an R1 microbenchmark stream, not one of the formal 0D seeds 101/202/303; evaluation uses the fixed mdl.phase0d.eval pools",
        },
        "eval_checkpoints": list(eval_checkpoints),
        "pools_build_ms": _round(pools_build_ms, 3),
        "pool_seeds": {
            "cal_stage1": 9101,
            "test_stage1": 9102,
            "cal_stage2": 9103,
            "test_stage2": 9104,
            "test_variation": 9105,
        },
        "missing_features": int(missing),
        "timings": {
            "generation": _summary_ns(gen_ns),
            "perception": _summary_ns(perc_ns),
            "prototype_assignment": _summary_ns(assign_ns),
            "learning_update": _summary_ns(update_ns),
            "evaluation": _summary_ns(eval_ns),
            "loop_wall_ms": _round(loop_wall_ms, 3),
        },
        "timing_notes": {
            "generation": "stream.experience(i): in-memory render of one frame + hidden truth; cost belongs to the environment, not the learner",
            "perception": "single_object_features(frame): background estimation -> connected components -> median RGB + 8x8 silhouette; no prototype lookup",
            "prototype_assignment": "learner.assign(feat): nearest colour/shape prototype lookup only (diagnostic; learner.learn() performs its own assignment internally again, and that internal cost is inside learning_update)",
            "learning_update": "learner.learn(feat, frame): internal assign + matched-prototype EMA / creation + composition cell + bounded replay copy",
            "evaluation": "checkpoint_eval(learner, step, pools) at the four stage checkpoints; oracle-side and excluded from update timings",
            "loop_wall_ms": "whole Python loop including generation, perception, assignment, update and evaluation; excludes pool construction (reported separately)",
            "timer": "time.perf_counter_ns; no GPU involved",
        },
        "evaluation_events": eval_events,
        "stats": stats,
        "derived": derived,
        "state_hash_include_replay": learner.state_hash(),
        "first_300_experiences": {**prefix(300), "stats_at_300": stats_at_300},
        "first_600_experiences": prefix(600),
        "process_memory_before": mem_before,
        "process_memory_after": mem_after,
        "memory_note": "whole Python process working set; in this benchmark the process has already run the CPU Phase 0C section, so this is not an isolated OPAL-only memory number",
    }


def benchmark_handcrafted_cpu(*, seed: int = 7, n_frames: int = 100) -> dict[str, Any]:
    """Per-frame timing of the handcrafted Phase 0B front-end (generation excluded)."""
    from mdl.phase0d.features import single_object_features
    from mdl.phase0d.streams import staged_stream

    stream = staged_stream(seed)
    n = min(int(n_frames), stream.length)
    mem_before = memory_snapshot()
    frames = [stream.experience(i)[0] for i in range(n)]
    warmup = min(5, n)
    for f in frames[:warmup]:
        single_object_features(f)
    wall_ns: list[int] = []
    missing = 0
    for f in frames:
        t0 = time.perf_counter_ns()
        feat = single_object_features(f)
        t1 = time.perf_counter_ns()
        wall_ns.append(t1 - t0)
        if feat is None:
            missing += 1
    mem_after = memory_snapshot()
    return {
        "device": "cpu",
        "feature_fn": "mdl.phase0d.features.single_object_features",
        "description": "Phase 0B handcrafted label-free object features: median RGB (3) + pooled 8x8 silhouette (64) + geometry; shared by OPAL",
        "n_frames": n,
        "seed": int(seed),
        "warmup_frames": int(warmup),
        "missing_features": int(missing),
        "generation_excluded": True,
        "per_frame_ms": _summary_ns(wall_ns),
        "note": "100 frames are rendered by staged_stream(seed=7) before timing; this measures only the feature front-end, not learning",
        "process_memory_before": mem_before,
        "process_memory_after": mem_after,
    }


# ---------------------------------------------------------------------------
# Historical metadata + previous CPU microbenchmark reference
# ---------------------------------------------------------------------------

def _count_lines(path: Path) -> int | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _gpu_name_from_train_log(path: Path) -> str | None:
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "[train] device=" in line and "(" in line and line.rstrip().endswith(")"):
            return line[line.rfind("(") + 1 : -1].strip() or None
    return None


def collect_historical_training(root: Path = ROOT) -> dict[str, Any]:
    """Read saved Phase 0C training metadata. This does NOT re-run any training."""
    run = root / "runs/phase0c/seed-20261220"
    out: dict[str, Any] = {
        "source_kind": "historical GPU training metadata read from saved files; NOT re-run by the R1 resource benchmark",
        "source_files": [
            "runs/phase0c/seed-20261220/models/action/train_summary.json",
            "runs/phase0c/seed-20261220/models/no_action/train_summary.json",
            "runs/phase0c/seed-20261220/data/{base,interventions}/visible/{train,val}/transitions.jsonl (line counts only)",
            "runs/phase0c_train_action.log (GPU name line only)",
        ],
        "gpu_used": True,
    }
    try:
        summaries: dict[str, Any] = {}
        for name in ("action", "no_action"):
            ts = json.loads((run / f"models/{name}/train_summary.json").read_text(encoding="utf-8"))
            tc = ts.get("train_config") or {}
            summaries[name] = {
                "device": ts.get("device"),
                "torch": ts.get("torch"),
                "params": ts.get("params"),
                "elapsed_sec": ts.get("elapsed_sec"),
                "best_epoch": ts.get("best_epoch"),
                "best_val": ts.get("best_val"),
                "epochs": tc.get("epochs"),
                "history_epochs": len(ts.get("history") or []),
                "batch_size": tc.get("batch_size"),
                "lr": tc.get("lr"),
                "weight_decay": tc.get("weight_decay"),
                "seed": tc.get("seed"),
                "train_config": tc,
                "model_config": ts.get("model_config"),
            }
        out["action"] = summaries["action"]
        out["no_action"] = summaries["no_action"]
        out["gpu_name_from_train_log"] = _gpu_name_from_train_log(root / "runs/phase0c_train_action.log")
        out["dataset"] = {
            "base_train": _count_lines(run / "data/base/visible/train/transitions.jsonl"),
            "interventions_train": _count_lines(run / "data/interventions/visible/train/transitions.jsonl"),
            "base_val": _count_lines(run / "data/base/visible/val/transitions.jsonl"),
            "interventions_val": _count_lines(run / "data/interventions/visible/val/transitions.jsonl"),
        }
        train_counts = [out["dataset"]["base_train"], out["dataset"]["interventions_train"]]
        val_counts = [out["dataset"]["base_val"], out["dataset"]["interventions_val"]]
        epochs = int(summaries["action"]["epochs"] or 0)
        batch = int(summaries["action"]["batch_size"] or 1)
        out["derived"] = {
            "train_transitions": int(sum(c for c in train_counts if c is not None)) if all(train_counts) else None,
            "val_transitions": int(sum(c for c in val_counts if c is not None)) if all(val_counts) else None,
            "batches_per_epoch": int(sum(math.ceil(c / batch) for c in train_counts)) if all(train_counts) else None,
            "examples_presented": int(sum(train_counts) * epochs) if all(train_counts) else None,
            "optimizer_steps": int(sum(math.ceil(c / batch) for c in train_counts) * epochs) if all(train_counts) else None,
            "note": "derived from transitions line counts and train_config.batch_size/epochs; matches the values recorded in runs/phase0d/phase0c_cpu_bench.json",
        }
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def collect_previous_cpu_reference(root: Path = ROOT) -> dict[str, Any]:
    rel = "runs/phase0d/phase0c_cpu_bench.json"
    path = root / rel
    try:
        prev = json.loads(path.read_text(encoding="utf-8"))
        return {
            "source": rel,
            "kind": "previous Phase 0D-1 CPU-only microbenchmark (CUDA_VISIBLE_DEVICES cleared in that run)",
            "torch": prev.get("torch"),
            "torch_num_threads": prev.get("torch_num_threads"),
            "gpu_used": prev.get("gpu_used"),
            "cpu_inference_batch1_ms": prev.get("cpu_inference_batch1_ms"),
            "cpu_training_step_batch8_ms": prev.get("cpu_training_step_batch8_ms"),
            "memory": prev.get("memory"),
            "historical_gpu_training": prev.get("historical_gpu_training"),
            "note": "reference only, measured in a different process/round; compare orders of magnitude, not exact values",
        }
    except Exception as exc:
        return {"source": rel, "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_benchmark(
    root: Path = ROOT,
    *,
    out_path: Path | None = None,
    repeats: int = 30,
    warmup: int = 3,
    batch_size: int = 16,
    threads: int = 1,
    opal_seed: int = 7,
    handcrafted_frames: int = 100,
) -> dict[str, Any]:
    root = Path(root).resolve()
    out_path = Path(out_path) if out_path is not None else root / DEFAULT_OUT
    if repeats < 1 or warmup < 0:
        raise ValueError("repeats must be >= 1 and warmup >= 0")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    env = collect_environment_cpu()
    mem_start = memory_snapshot()
    phase0c: dict[str, Any] = {}
    ctx: dict[str, Any] | None = None
    cuda_error: str | None = None
    nvidia_before: dict[str, Any] | None = None
    nvidia_after: dict[str, Any] | None = None

    # ---- Phase 0C CPU phase (before any CUDA initialisation) --------------
    if torch is None:
        phase0c["error"] = "PyTorch is not importable in this interpreter; run with .venv\\Scripts\\python.exe"
        env["cuda_available"] = False
    else:
        try:
            ctx = load_phase0c_context(root, batch_size)
            mem_before_load = mem_start
            benchmark_phase0c_cpu(ctx, warmup=warmup, repeats=repeats, threads=threads)
            mem_after_cpu = memory_snapshot()
            phase0c = {
                "checkpoint": ctx["checkpoint_rel"],
                "checkpoint_sha256": ctx["checkpoint_sha256"],
                "file_bytes": ctx["checkpoint_bytes"],
                "params": ctx["params"],
                "state_dict_bytes": ctx["state_dict_bytes"],
                "train_summary_epochs": ctx["train_summary_epochs"],
                "train_summary_model_config": ctx["train_summary_model_config"],
                "input_batch": {
                    "split": ctx["test_split_rel"],
                    "rows_loaded": ctx["n_rows"],
                    "first_episode_id": ctx["first_episode_id"],
                    "first_step": ctx["first_step"],
                    "preprocessing": "PIL RGB uint8 -> float32 / 255 -> NCHW; labels not used",
                },
                "cpu_infer_ms": ctx["cpu_infer_ms"],
                "cpu_infer_thread_time_ms": ctx["cpu_infer_thread_time_ms"],
                "cpu_timing": ctx["cpu_timing"],
            }
            peak_rss = mem_after_cpu.get("peak_working_set_bytes")
            phase0c["cpu_peak_rss"] = {
                "bytes": peak_rss,
                "mib": _mib(peak_rss),
                "scope": "whole Python process PeakWorkingSetSize (Windows) after the CPU Phase 0C phase, before OPAL/handcrafted sections and before CUDA initialisation; not model-only",
            }
            phase0c["process_memory_before_model_load"] = mem_before_load
            phase0c["process_memory_after_cpu_phase"] = mem_after_cpu
        except Exception as exc:
            phase0c["error"] = f"CPU phase 0C failed: {type(exc).__name__}: {exc}"
            ctx = None

    # ---- OPAL and handcrafted front-end (CPU only) ------------------------
    opal_error: str | None = None
    handcrafted_error: str | None = None
    try:
        opal = benchmark_opal_cpu(seed=opal_seed)
    except Exception as exc:
        opal = {"error": f"{type(exc).__name__}: {exc}"}
        opal_error = opal["error"]
    try:
        handcrafted = benchmark_handcrafted_cpu(seed=opal_seed, n_frames=handcrafted_frames)
    except Exception as exc:
        handcrafted = {"error": f"{type(exc).__name__}: {exc}"}
        handcrafted_error = handcrafted["error"]
    mem_cpu_end = memory_snapshot()

    # ---- Phase 0C CUDA phase ---------------------------------------------
    if ctx is not None and torch is not None:
        nvidia_before = nvidia_smi_query()
        try:
            if not torch.cuda.is_available():
                raise RuntimeError("torch.cuda.is_available() is False")
            benchmark_phase0c_cuda(ctx, warmup=warmup, repeats=repeats, batch_size=batch_size)
            phase0c["cuda_infer_ms"] = ctx["cuda_infer_ms"]
            phase0c["cuda_batch_per_example_ms"] = ctx["cuda_batch_per_example_ms"]
            phase0c["peak_vram_allocated"] = ctx["peak_vram_allocated"]
            phase0c["peak_vram_reserved"] = ctx["peak_vram_reserved"]
            phase0c["vram_before_inference"] = ctx["vram_before_inference"]
            phase0c["vram_measurement"] = ctx["vram_measurement"]
            phase0c["cuda_parity"] = ctx["cuda_parity"]
            phase0c["cuda_device_name"] = ctx["cuda_device_name"]
        except Exception as exc:
            cuda_error = f"{type(exc).__name__}: {exc}"
            phase0c["cuda_error"] = cuda_error
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        try:
            nvidia_after = nvidia_smi_query()
        except Exception as exc:
            nvidia_after = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
        phase0c["nvidia_smi"] = {
            "before_gpu_phase": nvidia_before,
            "after_inference_while_model_tensors_resident": nvidia_after,
            "note": "device-wide memory.used from nvidia-smi includes other processes/desktop; not an attribution to this process",
        }
        collect_environment_gpu(env)
        mem_after_gpu = memory_snapshot()
        phase0c["process_memory_after_gpu_phase"] = mem_after_gpu
        peak_rss_gpu = mem_after_gpu.get("peak_working_set_bytes")
        phase0c["process_peak_rss_after_gpu_phase"] = {
            "bytes": peak_rss_gpu,
            "mib": _mib(peak_rss_gpu),
            "scope": "whole Python process peak working set after the CUDA phase; includes CUDA context/runtime and GPU benchmark allocations",
        }
    else:
        collect_environment_gpu(env)
        if torch is not None:
            nvidia_before = nvidia_smi_query()
            phase0c["nvidia_smi"] = {"before_gpu_phase": nvidia_before, "cuda_skipped_reason": "CPU phase 0C failed; GPU phase not run"}
        else:
            phase0c["cuda_error"] = "PyTorch is not importable; CUDA benchmark not run"
        mem_after_gpu = memory_snapshot()

    historical = collect_historical_training(root)
    previous = collect_previous_cpu_reference(root)

    result: dict[str, Any] = {
        "format": FORMAT,
        "kind": "r1_resource_benchmark",
        "generated_at_utc": _utc_now(),
        "script": "tools/r1_resource_benchmark.py",
        "output": DEFAULT_OUT,
        "measurement_settings": {
            "warmup": int(warmup),
            "repeats": int(repeats),
            "gpu_batch_size": int(batch_size),
            "torch_num_threads_cpu": int(threads),
            "seed": 0,
            "inputs": "first max(batch_size, 1) transitions of runs/phase0c/seed-20261220/data/base/visible/test/transitions.jsonl",
            "historical_training_rerun": False,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "environment": env,
        "phase0c_cnn": phase0c,
        "opal_cpu": opal,
        "handcrafted": handcrafted,
        "historical_phase0c_training": historical,
        "previous_phase0d_cpu_reference": previous,
        "process_memory": {
            "start_before_model_load": mem_start,
            "end_of_cpu_only_phase": mem_cpu_end,
            "after_gpu_phase": mem_after_gpu,
            "note": "all snapshots are whole-process working set / peak working set, not model-only; Windows PeakWorkingSetSize is monotonic for the process lifetime",
        },
        "errors": {
            "phase0c_cnn": phase0c.get("error"),
            "cuda": cuda_error,
            "opal_cpu": opal_error,
            "handcrafted": handcrafted_error,
        },
        "limitations": [
            "single machine, single process, single run; absolute timings depend on system load, clocks and drivers; treat as order-of-magnitude evidence",
            "CPU inference timings use torch.set_num_threads(1) (same as the previous Phase 0D-1 microbenchmark); GPU latency is measured with synchronized wall time and CUDA events",
            "process working set includes the Python interpreter, NumPy/Pillow/PyTorch and (after the CUDA phase) the CUDA context; it is not a pure model-memory measurement",
            "nvidia-smi memory.used is device-wide and includes other processes/desktop; only PyTorch allocated/reserved peaks are process-attributed",
            "historical Phase 0C training numbers are read from saved metadata and were not re-run by R1; they are not same-budget comparable with OPAL's online updates",
            "OPAL seed 7 is a microbenchmark stream, not a formal Phase 0D seed; its evaluation numbers are not a new pre-registered result",
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    return result


def print_summary(result: dict[str, Any], out_path: Path) -> None:
    env = result.get("environment", {})
    p = result.get("phase0c_cnn", {})
    print(f"[r1-resource-benchmark] wrote {out_path} ({out_path.stat().st_size} bytes)")
    print(
        "  environment: torch={} cuda_available={} gpu={} ({}) cpu={} logical_cores={} python={}".format(
            env.get("torch"),
            env.get("cuda_available"),
            env.get("gpu_name"),
            env.get("gpu_total_memory_mib"),
            env.get("processor"),
            env.get("cpu_count_logical"),
            env.get("python_version"),
        )
    )
    if "error" in p:
        print("  phase0c_cnn ERROR:", p["error"])
    else:
        cpu = p.get("cpu_infer_ms") or {}
        cuda = p.get("cuda_infer_ms") or {}
        batch = p.get("cuda_batch_per_example_ms") or {}
        pv = p.get("peak_vram_allocated") or {}
        pr = p.get("peak_vram_reserved") or {}
        rss = p.get("cpu_peak_rss") or {}
        print(
            "  phase0c_cnn: params={} cpu_mean_ms={} (median {}) cuda_mean_ms={} (median {}) "
            "cuda_batch{}_per_example_mean_ms={} peak_vram_allocated_mib={} peak_vram_reserved_mib={} cpu_peak_rss_mib={}".format(
                p.get("params"),
                cpu.get("mean_ms"),
                cpu.get("median_ms"),
                cuda.get("mean_ms"),
                cuda.get("median_ms"),
                batch.get("batch_size"),
                batch.get("mean_ms"),
                pv.get("mib"),
                pr.get("mib"),
                rss.get("mib"),
            )
        )
        if "cuda_error" in p:
            print("  phase0c_cnn CUDA ERROR:", p["cuda_error"])
    opal = result.get("opal_cpu", {})
    if "error" in opal:
        print("  opal_cpu ERROR:", opal["error"])
    else:
        t = opal.get("timings", {})
        d = opal.get("derived", {})
        s = opal.get("stats", {})
        print(
            "  opal_cpu: n={} update_mean_ms={} perception_mean_ms={} generation_mean_ms={} eval_total_ms={} "
            "prototypes={}/{} cells={} structure_writes={} scalar_writes={} state_bytes={}".format(
                s.get("experiences"),
                (t.get("learning_update") or {}).get("mean_ms"),
                (t.get("perception") or {}).get("mean_ms"),
                (t.get("generation") or {}).get("mean_ms"),
                (t.get("evaluation") or {}).get("total_ms"),
                s.get("color_prototypes"),
                s.get("shape_prototypes"),
                s.get("composition_cells"),
                s.get("structure_writes"),
                s.get("scalar_writes"),
                s.get("state_bytes"),
            )
        )
    hand = result.get("handcrafted", {})
    if "error" in hand:
        print("  handcrafted ERROR:", hand["error"])
    else:
        print(
            "  handcrafted: frames={} per_frame_mean_ms={} per_frame_median_ms={}".format(
                hand.get("n_frames"),
                (hand.get("per_frame_ms") or {}).get("mean_ms"),
                (hand.get("per_frame_ms") or {}).get("median_ms"),
            )
        )
    errs = result.get("errors", {})
    if any(errs.values()):
        print("  recorded errors:", {k: v for k, v in errs.items() if v})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="R1 CPU/GPU resource benchmark for Phase 0C CNN + CPU OPAL + handcrafted front-end")
    parser.add_argument("--out", default=None, help=f"output JSON path (default: {DEFAULT_OUT})")
    parser.add_argument("--repeats", type=int, default=30, help="timed repetitions after warm-up (default 30, must be >= 20 for the R1 protocol)")
    parser.add_argument("--warmup", type=int, default=3, help="warm-up repetitions (default 3)")
    parser.add_argument("--batch-size", type=int, default=16, help="GPU throughput batch size (default 16; 8 or 16 per R1)")
    parser.add_argument("--threads", type=int, default=1, help="torch CPU intra-op threads for CPU inference (default 1)")
    parser.add_argument("--opal-seed", type=int, default=7, help="OPAL microbenchmark stream seed (default 7)")
    parser.add_argument("--handcrafted-frames", type=int, default=100, help="number of frames for the handcrafted front-end timing (default 100)")
    args = parser.parse_args(argv)
    out_path = Path(args.out) if args.out else None
    result = run_benchmark(
        out_path=out_path,
        repeats=args.repeats,
        warmup=args.warmup,
        batch_size=args.batch_size,
        threads=args.threads,
        opal_seed=args.opal_seed,
        handcrafted_frames=args.handcrafted_frames,
    )
    final_out = out_path if out_path is not None else ROOT / DEFAULT_OUT
    print_summary(result, final_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
