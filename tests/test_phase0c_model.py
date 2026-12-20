from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

HAS_TORCH = importlib.util.find_spec("torch") is not None

if HAS_TORCH:
    import torch

    from mdl.phase0c.data_arrays import LoadedSplit
    from mdl.phase0c.model import ModelConfig, PixelWorldModel, load_checkpoint, world_loss
    from mdl.phase0c.train import TrainConfig, train_model


@unittest.skipUnless(HAS_TORCH, "torch is required for Phase 0C model tests")
class Phase0CModelTests(unittest.TestCase):
    def _small_model(self, use_action=True):
        cfg = ModelConfig(enc_channels=(16, 24, 32, 40), cond_dim=16, use_action=use_action)
        return PixelWorldModel(cfg)

    def test_forward_shapes_and_loss(self):
        torch.manual_seed(0)
        model = self._small_model()
        x = torch.rand(2, 3, 80, 80)
        sensors = torch.rand(2, 3)
        actions = torch.zeros(2, 8)
        actions[0, 1] = 1
        actions[1, 5] = 1
        out = model(x, sensors, actions)
        self.assertEqual(tuple(out["next_frame"].shape), (2, 3, 80, 80))
        self.assertEqual(tuple(out["recon_frame"].shape), (2, 3, 80, 80))
        self.assertEqual(tuple(out["h"].shape), (2, 24, 20, 20))
        self.assertEqual(tuple(out["z"].shape), (2, 40, 10, 10))
        self.assertEqual(tuple(out["sensors"].shape), (2, 3))
        self.assertTrue(float(out["next_frame"].min()) >= 0.0 and float(out["next_frame"].max()) <= 1.0)
        batch = {
            "frame": x,
            "next_frame": torch.rand(2, 3, 80, 80),
            "next_sensors": torch.stack([torch.tensor([0.5, 0.5, 1.0]), torch.tensor([0.4, 0.6, 0.0])]),
        }
        losses = world_loss(out, batch, model.cfg)
        self.assertTrue(torch.isfinite(losses["loss"]))
        losses["loss"].backward()
        self.assertTrue(any(p.grad is not None for p in model.parameters()))
        self.assertGreater(model.n_params(), 0)

    def test_no_action_model_ignores_action_vector(self):
        torch.manual_seed(1)
        model = self._small_model(use_action=False)
        model.eval()
        x = torch.rand(1, 3, 80, 80)
        sensors = torch.tensor([[0.2, 0.3, 0.0]])
        a0 = torch.zeros(1, 8)
        a1 = torch.zeros(1, 8)
        a1[0, 2] = 1
        with torch.no_grad():
            o0 = model(x, sensors, a0)
            o1 = model(x, sensors, a1)
        self.assertTrue(torch.allclose(o0["next_frame"], o1["next_frame"]))
        self.assertTrue(torch.allclose(o0["sensors"], o1["sensors"]))

    def test_tiny_train_save_load(self):
        rng = np.random.default_rng(0)
        n_frames = 12
        frames = rng.integers(0, 256, size=(n_frames, 80, 80, 3), dtype=np.uint8)
        sensors = np.zeros((n_frames, 3), dtype=np.float32)
        sensors[:, :2] = 0.5
        cur = np.arange(0, n_frames - 1, dtype=np.int64)
        nxt = np.arange(1, n_frames, dtype=np.int64)
        actions = np.zeros((n_frames - 1, 8), dtype=np.float32)
        actions[:, 0] = 1
        split = LoadedSplit(
            name="tiny",
            frames=frames,
            sensors=sensors,
            cur=cur,
            nxt=nxt,
            actions=actions,
            episodes=[{"episode_id": "e", "start": 0, "n_frames": n_frames, "action_ids": [0] * (n_frames - 1)}],
        )
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "model"
            cfg = TrainConfig(seed=0, epochs=1, batch_size=4, device="cpu", patience=1, limit_train=4)
            summary = train_model([split], [split], out, cfg)
            self.assertEqual(summary["best_epoch"], 1)
            self.assertTrue((out / "model.pt").is_file())
            self.assertTrue((out / "history.json").is_file())
            model, meta = load_checkpoint(out / "model.pt")
            self.assertEqual(meta["epoch"], 1)
            self.assertEqual(model.cfg.use_action, True)
            self.assertEqual(summary["params"], model.n_params())


if __name__ == "__main__":
    unittest.main()
