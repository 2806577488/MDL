"""On-the-fly Phase 0D experience streams (no PNG corpus required).

Every experience is a single visible RGB frame 80x80x3 plus hidden truth kept
only by the experiment runner/evaluator.  Frames are rendered on demand from a
fixed seed and stream index, so any experience or prefix can be regenerated
exactly without storing an image dataset.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Iterator

import numpy as np

from ..world import (
    BG_RGB,
    CANVAS,
    COLOR_RGB,
    COLORS,
    SHAPES,
    SIZE_RADII,
    World,
    WorldObject,
    center_bounds,
)

# ---------------------------------------------------------------------------
# Phase 0D staged concept stream (single object; labels never shown)
# ---------------------------------------------------------------------------
STAGE1_COMBOS = (("red", "circle"), ("red", "square"), ("blue", "circle"))
HELDOUT_COMBO = ("blue", "square")
STAGE1_ALL_COMBOS = STAGE1_COMBOS + (HELDOUT_COMBO,)
STAGE2_NEW_VALUE_COMBOS = (
    ("green", "circle"),
    ("green", "square"),
    ("green", "triangle"),
    ("red", "triangle"),
    ("blue", "triangle"),
)
STAGE2_ALL_COMBOS = tuple(
    (c, s) for c in ("red", "blue", "green") for s in ("circle", "square", "triangle")
)
STAGE2_COLORS = ("red", "blue", "green")
STAGE2_SHAPES = ("circle", "square", "triangle")
VARIATION_RADII = (4, 6, 8, 10, 11)
STAGE1_SET = set(STAGE1_COMBOS)
NEW_VALUE_SET = set(STAGE2_NEW_VALUE_COMBOS)


@dataclass(frozen=True)
class ObjectStreamSpec:
    combos: tuple[tuple[str, str], ...]
    radii: tuple[int, ...] = SIZE_RADII
    backgrounds: tuple[str, ...] = tuple(BG_RGB)
    color_jitter: int = 8
    bg_jitter: int = 4
    noise_sigma: float = 0.0
    angle: float = 0.0
    weights: tuple[float, ...] | None = None


@dataclass(frozen=True)
class Segment:
    name: str
    spec: ObjectStreamSpec
    n: int


def _clamp_rgb(rgb):
    return tuple(int(max(0, min(255, c))) for c in rgb)


def _jitter(rgb, amount: int, rng: random.Random):
    return tuple(max(0, min(255, c + rng.randint(-amount, amount))) for c in rgb)


def render_object_view(spec: ObjectStreamSpec, rng: random.Random) -> tuple[np.ndarray, dict]:
    """Render one single-object experience. Returns (frame uint8 HWC, hidden truth)."""
    if spec.weights is not None:
        combo = rng.choices(spec.combos, weights=spec.weights, k=1)[0]
    else:
        combo = rng.choice(spec.combos)
    color, shape = combo
    radius = int(rng.choice(spec.radii))
    bg_name = rng.choice(spec.backgrounds)
    lo, hi = center_bounds(radius)
    x = rng.uniform(lo, hi)
    y = rng.uniform(lo, hi)
    rgb = _clamp_rgb(_jitter(COLOR_RGB[color], spec.color_jitter, rng))
    bg_rgb = _clamp_rgb(_jitter(BG_RGB[bg_name], spec.bg_jitter, rng))
    world = World(
        objects=[WorldObject(track_id=1, shape=shape, color=color, radius=radius, x=x, y=y, rgb=rgb, angle=spec.angle)],
        fx=CANVAS / 2,
        fy=CANVAS / 2,
        attached=None,
        bg_name=bg_name,
        bg_rgb=bg_rgb,
    )
    frame = world.render()
    if spec.noise_sigma > 0:
        nrng = np.random.default_rng(rng.getrandbits(63))
        noisy = frame.astype(np.float32) + nrng.normal(0.0, spec.noise_sigma, size=frame.shape).astype(np.float32)
        frame = np.clip(noisy, 0, 255).astype(np.uint8)
    truth = {
        "color": color,
        "shape": shape,
        "combo": combo,
        "radius": radius,
        "background": bg_name,
        "angle": spec.angle,
        "color_jitter": spec.color_jitter,
        "noise_sigma": spec.noise_sigma,
    }
    return frame, truth


class ConceptStream:
    """A deterministic, index-addressable concatenation of experience segments."""

    def __init__(self, seed: int, segments: list[Segment], name: str = "main"):
        self.seed = int(seed)
        self.segments = list(segments)
        self.name = name
        self.length = sum(s.n for s in self.segments)
        self._starts: list[int] = []
        acc = 0
        for s in self.segments:
            self._starts.append(acc)
            acc += s.n
        if self.length <= 0:
            raise ValueError("empty stream")

    def segment_at(self, index: int) -> tuple[Segment, int]:
        if not (0 <= index < self.length):
            raise IndexError(index)
        for i, s in enumerate(self.segments):
            start = self._starts[i]
            if start <= index < start + s.n:
                return s, index - start
        raise IndexError(index)

    def experience(self, index: int) -> tuple[np.ndarray, dict]:
        """Generate the frame at global stream index; hidden truth returned separately."""
        seg, local = self.segment_at(index)
        rng = random.Random(f"{self.seed}:{self.name}:{index}")
        frame, truth = render_object_view(seg.spec, rng)
        truth = dict(truth)
        truth["segment"] = seg.name
        truth["stream_index"] = int(index)
        truth["segment_index"] = int(local)
        return frame, truth

    def segment_end_indexes(self) -> dict[str, int]:
        out = {}
        for i, s in enumerate(self.segments):
            out[s.name] = self._starts[i] + s.n
        return out


def default_spec(**kw) -> ObjectStreamSpec:
    base = dict(combos=STAGE1_COMBOS)
    base.update(kw)
    return ObjectStreamSpec(**base)


def staged_segments(n_stage1: int = 600, n_novel: int = 150, n_new_values: int = 300, n_variation: int = 150) -> list[Segment]:
    """Pre-registered Phase 0D staged concept stream (single object per experience)."""
    return [
        Segment("stage1", ObjectStreamSpec(combos=STAGE1_COMBOS), n_stage1),
        Segment("novel_combo", ObjectStreamSpec(combos=(HELDOUT_COMBO,)), n_novel),
        Segment("new_values", ObjectStreamSpec(combos=STAGE2_NEW_VALUE_COMBOS), n_new_values),
        Segment(
            "slight_variation",
            ObjectStreamSpec(
                combos=STAGE1_ALL_COMBOS,
                radii=VARIATION_RADII,
                color_jitter=12,
            ),
            n_variation,
        ),
    ]


def staged_stream(seed: int = 101, **lengths) -> ConceptStream:
    return ConceptStream(seed=seed, segments=staged_segments(**lengths), name="staged")


def eval_pool_spec(colors: tuple[str, ...], shapes: tuple[str, ...], **kw) -> ObjectStreamSpec:
    combos = tuple((c, s) for c in colors for s in shapes)
    base = dict(combos=combos, radii=(5, 7, 9), backgrounds=tuple(BG_RGB), color_jitter=8)
    base.update(kw)
    return ObjectStreamSpec(**base)


def sample_pool(spec: ObjectStreamSpec, seed: int, n: int, name: str = "pool") -> list[tuple[np.ndarray, dict]]:
    """Fixed, independent evaluation/calibration pool (same spec, separate name/seed)."""
    stream = ConceptStream(seed=seed, segments=[Segment(name, spec, n)], name=name)
    return [stream.experience(i) for i in range(n)]


# ---------------------------------------------------------------------------
# 0D-4 scheduled surprise stream (warm-up + mixed known/slight/noise/novel events)
# ---------------------------------------------------------------------------
SCHED_EVENT_TYPES = ("known", "slight", "noise", "novel_combo", "novel_color", "novel_shape")
SCHED_WEIGHTS = (0.60, 0.12, 0.08, 0.06, 0.07, 0.07)
SCHED_WARMUP = 300
SCHED_N = 1200


def _sched_specs() -> dict[str, ObjectStreamSpec]:
    return {
        "known": ObjectStreamSpec(combos=STAGE1_COMBOS),
        "slight": ObjectStreamSpec(
            combos=STAGE1_COMBOS, radii=VARIATION_RADII, color_jitter=12, noise_sigma=4.0
        ),
        # One-off colour outliers that remain clean, valid object views (mild pixel
        # noise only).  Very heavy noise was found to break foreground segmentation,
        # so those frames were not a fair test of surprise scheduling.
        "noise": ObjectStreamSpec(combos=STAGE1_COMBOS, color_jitter=45, noise_sigma=4.0),
        "novel_combo": ObjectStreamSpec(combos=(HELDOUT_COMBO,)),
        "novel_color": ObjectStreamSpec(combos=(("green", "circle"), ("green", "square"))),
        "novel_shape": ObjectStreamSpec(combos=(("red", "triangle"), ("blue", "triangle"))),
    }


class SchedulingStream:
    """A mixed event stream; event_type is oracle-only and recorded with truth."""

    def __init__(self, seed: int, n: int = SCHED_N, plan_seed_extra: str = "sched-plan"):
        self.seed = int(seed)
        self.n = int(n)
        rng = random.Random(f"{seed}:{plan_seed_extra}")
        self.plan = rng.choices(SCHED_EVENT_TYPES, weights=SCHED_WEIGHTS, k=self.n)
        self.specs = _sched_specs()
        self.length = self.n

    def experience(self, index: int) -> tuple[np.ndarray, dict]:
        if not (0 <= index < self.n):
            raise IndexError(index)
        et = self.plan[index]
        rng = random.Random(f"{self.seed}:sched-event:{index}")
        frame, truth = render_object_view(self.specs[et], rng)
        truth = dict(truth)
        truth["event_type"] = et
        truth["stream_index"] = int(index)
        return frame, truth


def sched_warmup_stream(seed: int, n: int = SCHED_WARMUP) -> ConceptStream:
    """Shared stage1-only warm-up so every scheduler starts with the same 2x2 prototypes."""
    return ConceptStream(seed=int(seed), segments=[Segment("warmup", ObjectStreamSpec(combos=STAGE1_COMBOS), int(n))], name="sched-warmup")
