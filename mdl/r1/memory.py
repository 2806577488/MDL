"""R6: experience/provenance memory with recoverable raw evidence.

Every learned observation gets a lightweight record (provenance, action,
sensors, frame hash, concept links).  A bounded number of anchor frames are
kept raw; all other frames are recoverable through registered deterministic
regenerators or the stored raw anchor.  Lossy summaries (hashes alone) are
never treated as a substitute for raw experience.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional

import numpy as np


def frame_hash(frame: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(frame, dtype=np.uint8).tobytes()).hexdigest()


class RawExperienceUnavailable(RuntimeError):
    pass


class ExperienceMemory:
    def __init__(self, max_anchor_frames: int = 64):
        self.max_anchor_frames = int(max_anchor_frames)
        self.records: list[dict] = []
        self.anchors: dict[int, np.ndarray] = {}
        self.concept_index: dict[int, list[int]] = defaultdict(list)
        self.tag_index: dict[str, list[int]] = defaultdict(list)
        self.regenerators: dict[str, Callable[[dict], np.ndarray]] = {}
        self.next_id = 0

    def register_regenerator(self, kind: str, fn: Callable[[dict], np.ndarray]) -> None:
        """fn(provenance_params) -> uint8 HxWx3 frame; must be deterministic."""
        self.regenerators[str(kind)] = fn

    def add(
        self,
        provenance: dict,
        frame: Optional[np.ndarray],
        *,
        action=None,
        sensors=None,
        concept_ids=(),
        store_raw: bool = False,
        tags=(),
        kind: str = "observe",
    ) -> int:
        rid = self.next_id
        self.next_id += 1
        sha = None
        has_raw = False
        if frame is not None:
            frame = np.ascontiguousarray(frame, dtype=np.uint8)
            sha = frame_hash(frame)
            if store_raw or len(self.anchors) < self.max_anchor_frames:
                self.anchors[rid] = frame.copy()
                has_raw = True
        rec = {
            "id": rid,
            "kind": kind,
            "provenance": dict(provenance),
            "frame_sha256": sha,
            "has_raw": has_raw,
            "action": None if action is None else (int(action) if np.isscalar(action) else list(action)),
            "sensors": None if sensors is None else [float(v) for v in np.asarray(sensors).ravel()],
            "concept_links": [],
            "tags": list(tags),
        }
        self.records.append(rec)
        for c in concept_ids:
            self.link_concept(rid, int(c), "member")
        for t in tags:
            self.tag_index[str(t)].append(rid)
        return rid

    def link_concept(self, record_id: int, concept_id: int, relation: str = "member") -> None:
        rec = self.records[int(record_id)]
        rec["concept_links"].append({"concept": int(concept_id), "relation": str(relation)})
        self.concept_index[int(concept_id)].append(int(record_id))

    def tag(self, record_id: int, tag: str) -> None:
        rec = self.records[int(record_id)]
        if tag not in rec["tags"]:
            rec["tags"].append(str(tag))
            self.tag_index[str(tag)].append(int(record_id))

    def recall_concept(self, concept_id: int, k: int = 8, only_anchors: bool = False) -> list[dict]:
        ids = self.concept_index.get(int(concept_id), [])
        out = []
        for rid in reversed(ids):
            rec = self.records[rid]
            if only_anchors and not rec["has_raw"]:
                continue
            out.append(rec)
            if len(out) >= k:
                break
        return out

    def recall_by_tag(self, tag: str, k: int = 8) -> list[dict]:
        return [self.records[i] for i in list(reversed(self.tag_index.get(str(tag), [])))[:k]]

    def get_raw(self, record_id: int) -> np.ndarray:
        rid = int(record_id)
        rec = self.records[rid]
        if rid in self.anchors:
            frame = np.ascontiguousarray(self.anchors[rid], dtype=np.uint8)
        else:
            prov = rec.get("provenance", {})
            reg = prov.get("regenerator")
            if not reg:
                raise RawExperienceUnavailable(f"record {rid} has no raw frame and no regenerator descriptor")
            kind = reg.get("kind")
            fn = self.regenerators.get(kind)
            if fn is None:
                raise RawExperienceUnavailable(f"no regenerator registered for kind {kind!r}")
            params = {k: v for k, v in reg.items() if k != "kind"}
            frame = np.asarray(fn(params), dtype=np.uint8)
        if rec.get("frame_sha256") is not None and frame_hash(frame) != rec["frame_sha256"]:
            raise RawExperienceUnavailable(f"recovered frame hash mismatch for record {rid}")
        return frame.copy()

    def records_for_concept(self, concept_id: int) -> list[dict]:
        return [self.records[i] for i in self.concept_index.get(int(concept_id), [])]

    def summary(self) -> dict:
        anchor_bytes = int(sum(a.nbytes for a in self.anchors.values()))
        return {
            "records": len(self.records),
            "anchor_frames": len(self.anchors),
            "anchor_bytes": anchor_bytes,
            "max_anchor_frames": self.max_anchor_frames,
            "concepts_indexed": len(self.concept_index),
            "tags": {k: len(v) for k, v in self.tag_index.items()},
        }

    # -- persistence -----------------------------------------------------
    def save(self, directory: str | Path) -> dict:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        with (d / "records.jsonl").open("w", encoding="utf-8") as f:
            for rec in self.records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if self.anchors:
            ids = np.asarray(sorted(self.anchors), dtype=np.int64)
            arr = np.stack([self.anchors[int(i)] for i in ids], axis=0)
            np.savez_compressed(d / "anchors.npz", ids=ids, frames=arr)
        state = {
            "next_id": self.next_id,
            "max_anchor_frames": self.max_anchor_frames,
            "n_records": len(self.records),
        }
        (d / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        return {"records": len(self.records), "anchors": len(self.anchors), "dir": str(d)}

    @classmethod
    def load(cls, directory: str | Path) -> "ExperienceMemory":
        d = Path(directory)
        mem = cls(max_anchor_frames=json.loads((d / "state.json").read_text(encoding="utf-8"))["max_anchor_frames"])
        mem.records = [json.loads(line) for line in (d / "records.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        mem.next_id = int(json.loads((d / "state.json").read_text(encoding="utf-8"))["next_id"])
        for rec in mem.records:
            for link in rec.get("concept_links", []):
                mem.concept_index[int(link["concept"])].append(int(rec["id"]))
            for tag in rec.get("tags", []):
                mem.tag_index[str(tag)].append(int(rec["id"]))
        if (d / "anchors.npz").exists():
            npz = np.load(d / "anchors.npz", allow_pickle=False)
            ids, frames = npz["ids"], npz["frames"]
            mem.anchors = {int(i): np.ascontiguousarray(f, dtype=np.uint8) for i, f in zip(ids, frames)}
        return mem
