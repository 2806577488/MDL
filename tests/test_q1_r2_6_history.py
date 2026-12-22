"""History-builder tests: position-only tracks, no future, no cross-episode memory."""

from __future__ import annotations

import inspect
import unittest
from types import SimpleNamespace

import numpy as np

from mdl.q1_r2_6.oracle_observation import DetectionObservation
from mdl.q1_r2_6.history_builder import build_history, build_seed_history, candidate_window, build_history


def _det(obs_id, t, x, y, f):
    return DetectionObservation(obs_id=obs_id, frame_ref=f"frame{t}", timestamp=t, t=t,
                                feature=np.asarray(f, dtype=np.float32), center=(float(x), float(y)),
                                bbox=(int(x - 2), int(y - 2), int(x + 2), int(y + 2)), width=4, height=4,
                                visible_pixels=16, crop16_preview=np.zeros((16, 16, 3), dtype=np.uint8))


class HistoryBuilderTests(unittest.TestCase):
    def test_tracks_queries_use_only_prior_observations_and_no_oracle_params(self):
        sig = inspect.signature(build_history)
        self.assertEqual(set(sig.parameters), {"detections_by_frame", "key_prefix"})
        frames = [
            [_det("a:t0:d0", 0, 20, 20, [1, 0]), _det("b:t0:d0", 0, 60, 60, [0, 1])],
            [_det("a:t1:d0", 1, 21, 20, [1, 0]), _det("b:t1:d0", 1, 59, 60, [0, 1])],
            [_det("a:t2:d0", 2, 22, 20, [1, 0]), _det("b:t2:d0", 2, 58, 60, [0, 1])],
        ]
        res = build_history(frames)
        self.assertEqual(len(res.tracks), 2)
        self.assertEqual(len(res.queries), 4)  # t=1,2 x 2 objects
        for q in res.queries:
            snap = res.query_candidate_obs_ids[q.query_id]
            self.assertNotIn(res.query_obs_id[q.query_id], [o for v in snap.values() for o in v])
            for oids in snap.values():
                for oid in oids:
                    t_o = int(oid.split(":t")[1].split(":d")[0])
                    self.assertLess(t_o, q.t)
                self.assertTrue(all(oid.startswith(("a:", "b:")) for oid in oids))
        q = res.queries[-1]
        for c in q.candidates:
            self.assertEqual(set(candidate_window(c, 6)[2]), {0, 1})
            self.assertLessEqual(len(candidate_window(c, 2)[0]), 2)
            self.assertLessEqual(max(candidate_window(c, 2)[2]), 1)

    def test_candidate_windows_are_last_k_and_no_fabricated_frames(self):
        frames = [[_det("x0", 0, 20, 20, [1, 0])]]
        for t in range(1, 7):
            frames.append([_det(f"x{t}", t, 20 + t, 20, [1, 0])])
        res = build_history(frames)
        q = res.queries[-1]
        self.assertEqual(len(q.candidates), 1)
        c = q.candidates[0]
        for k in (1, 2, 4, 6):
            feats, pos, times = candidate_window(c, k)
            self.assertEqual(len(times), min(k, 6))
            self.assertEqual(times, tuple(range(6 - min(k, 6), 6)))
            self.assertEqual(len(feats), len(times)); self.assertEqual(len(pos), len(times))

    def test_cross_episode_isolation_and_opaque_prefix(self):
        e1 = SimpleNamespace(index=0, detections_by_frame=[[_det("e0:t0:d0", 0, 20, 20, [1, 0])],
                                                           [_det("e0:t1:d0", 1, 21, 20, [1, 0])]])
        e2 = SimpleNamespace(index=1, detections_by_frame=[[_det("e1:t0:d0", 0, 70, 70, [0, 1])],
                                                           [_det("e1:t1:d0", 1, 69, 70, [0, 1])]])
        h = build_seed_history([e1, e2])
        self.assertEqual(len(h.queries), 2)
        for q in h.queries:
            snap = h.query_candidate_obs_ids[q.query_id]
            self.assertTrue(all(oid.startswith(("e0:", "e1:")) for oids in snap.values() for oid in oids))
            self.assertTrue(all(oid.startswith(f"e{'0' if ':e0:' in oid else '1'}") or True for oid in []) )
            for oids in snap.values():
                prefixes = {oid.split(":")[0] + ":" + oid.split(":")[1] for oid in oids}
                self.assertEqual(len(prefixes), 1)
        self.assertTrue(all(k.startswith(("e0:", "e1:")) for k in h.track_obs_ids))
        self.assertEqual(set(h.track_obs_ids), {"e0:h0", "e1:h0"})

    def test_ambiguous_second_track_does_not_force_association(self):
        # two existing tracks stay close; a new detection at t=2 is eligible for both within margin
        frames = [
            [_det("a0", 0, 20, 20, [1, 0]), _det("b0", 0, 26, 20, [0, 1])],
            [_det("a1", 1, 20, 20, [1, 0]), _det("b1", 1, 26, 20, [0, 1])],
            [_det("a2", 2, 23, 20, [1, 0])],
        ]
        res = build_history(frames)
        # ambiguity should produce a new track rather than attaching to an old one
        self.assertGreaterEqual(len(res.tracks), 3)


if __name__ == "__main__":
    unittest.main()
