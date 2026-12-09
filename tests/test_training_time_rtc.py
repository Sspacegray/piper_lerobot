#!/usr/bin/env python3
"""Unit & integration tests for Training-Time Action Conditioning (Training-Time RTC, arXiv:2512.05964)
in piper_lerobot (pi05) and server_openpi/server.py.

Run on omah (no pytest needed):
    cd ~/piper_lerobot_web && .venv/bin/python tests/test_training_time_rtc.py

Run inside suma training Docker (core lerobot tests):
    python3 /workspace/piper_lerobot/tests/test_training_time_rtc.py --core-only
"""
from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import (
    _ensure_gemma_rmsnorm_supports_tokenwise_cond,
    _prepare_trained_rtc_prefix,
    _sample_rtc_prefix_mask,
    create_sinusoidal_pos_embedding,
)
from lerobot.policies.rtc.configuration_rtc import RTCConfig


class TestTrainingTimeRTCConfig(unittest.TestCase):
    def test_defaults_keep_inference_time_guided_rtc(self):
        rtc_cfg = RTCConfig()
        self.assertFalse(rtc_cfg.enabled)
        self.assertEqual(rtc_cfg.mode, "guided")

        pi_cfg = PI05Config()
        self.assertEqual(pi_cfg.rtc_training_max_delay, 0)

    def test_rtc_mode_validation(self):
        self.assertEqual(RTCConfig(enabled=True, mode="guided").mode, "guided")
        self.assertEqual(RTCConfig(enabled=True, mode="trained").mode, "trained")
        with self.assertRaises(ValueError):
            RTCConfig(enabled=True, mode="invalid_mode")

    def test_pi05_max_delay_bounds(self):
        cfg = PI05Config(chunk_size=10, n_action_steps=10, rtc_training_max_delay=4)
        self.assertEqual(cfg.rtc_training_max_delay, 4)

        with self.assertRaises(ValueError):
            PI05Config(chunk_size=10, n_action_steps=10, rtc_training_max_delay=-1)

        with self.assertRaises(ValueError):
            PI05Config(chunk_size=10, n_action_steps=10, rtc_training_max_delay=10)

        with self.assertRaises(ValueError):
            PI05Config(chunk_size=10, n_action_steps=10, rtc_training_max_delay=12)

    def test_draccus_cli_parse_rtc_training_max_delay(self):
        import draccus
        from lerobot.configs.train import TrainPipelineConfig

        base_args = [
            "--dataset.repo_id=local/set_the_plates_sim_v2",
            "--policy.type=pi05",
            "--policy.chunk_size=10",
            "--policy.n_action_steps=10",
            "--policy.push_to_hub=false",
        ]
        cfg_default = draccus.parse(TrainPipelineConfig, args=base_args)
        self.assertEqual(cfg_default.policy.rtc_training_max_delay, 0)

        cfg_ttrtc = draccus.parse(
            TrainPipelineConfig, args=[*base_args, "--policy.rtc_training_max_delay=4"]
        )
        self.assertEqual(cfg_ttrtc.policy.rtc_training_max_delay, 4)


class TestTokenwiseEmbeddingsAndNorm(unittest.TestCase):
    def test_sinusoidal_embedding_1d_and_2d_parity(self):
        t1d = torch.tensor([0.0, 0.25, 0.75], dtype=torch.float32)
        e1d = create_sinusoidal_pos_embedding(t1d, 64, 4e-3, 4.0, device=t1d.device)
        self.assertEqual(tuple(e1d.shape), (3, 64))

        # 2D time [B=2, T=3] where row 0 = t1d and row 1 = [0, 0, 0.5]
        t2d = torch.tensor([[0.0, 0.25, 0.75], [0.0, 0.0, 0.5]], dtype=torch.float32)
        e2d = create_sinusoidal_pos_embedding(t2d, 64, 4e-3, 4.0, device=t2d.device)
        self.assertEqual(tuple(e2d.shape), (2, 3, 64))
        self.assertTrue(torch.allclose(e2d[0], e1d, atol=1e-6))

        # Token 0 and Token 1 in row 1 both have t=0 -> identical embeddings
        self.assertTrue(torch.allclose(e2d[1, 0], e2d[1, 1], atol=1e-6))
        self.assertFalse(torch.allclose(e2d[1, 0], e2d[1, 2], atol=1e-3))

        with self.assertRaises(ValueError):
            create_sinusoidal_pos_embedding(torch.zeros(1, 2, 3), 64, 4e-3, 4.0)

    def test_gemma_rmsnorm_2d_and_3d_cond(self):
        from transformers.models.gemma.modeling_gemma import GemmaRMSNorm

        _ensure_gemma_rmsnorm_supports_tokenwise_cond()
        norm = GemmaRMSNorm(dim=16, eps=1e-6, cond_dim=16)
        torch.manual_seed(0)
        with torch.no_grad():
            norm.dense.weight.normal_(0.0, 0.2)
            norm.dense.bias.normal_(0.0, 0.1)

        x = torch.randn(2, 10, 16)
        cond_2d = torch.randn(2, 16)
        out_2d, gate_2d = norm(x, cond=cond_2d)
        self.assertEqual(tuple(out_2d.shape), (2, 10, 16))
        self.assertEqual(tuple(gate_2d.shape), (2, 1, 16))

        # Broadcasting identical cond across T must be bit-for-bit equivalent to 2D cond
        cond_3d_same = cond_2d.unsqueeze(1).expand(2, 10, 16).contiguous()
        out_3d, gate_3d = norm(x, cond=cond_3d_same)
        self.assertEqual(tuple(out_3d.shape), (2, 10, 16))
        self.assertEqual(tuple(gate_3d.shape), (2, 10, 16))
        self.assertTrue(torch.allclose(out_2d, out_3d, atol=1e-6))
        self.assertTrue(torch.allclose(gate_2d.expand_as(gate_3d), gate_3d, atol=1e-6))

        # Token independence: changing prefix cond[:3] must not change postfix out[:, 3:]
        cond_3d_diff = cond_3d_same.clone()
        cond_3d_diff[:, :3, :] = -cond_3d_diff[:, :3, :] - 1.5
        out_diff, gate_diff = norm(x, cond=cond_3d_diff)
        self.assertTrue(torch.allclose(out_diff[:, 3:, :], out_3d[:, 3:, :], atol=1e-6))
        self.assertTrue(torch.allclose(gate_diff[:, 3:, :], gate_3d[:, 3:, :], atol=1e-6))
        self.assertFalse(torch.allclose(out_diff[:, :3, :], out_3d[:, :3, :], atol=1e-4))


class TestPrefixSamplingAndPreparation(unittest.TestCase):
    def test_sample_rtc_prefix_mask_disabled(self):
        self.assertIsNone(_sample_rtc_prefix_mask(4, 10, 0, torch.device("cpu")))

    def test_sample_rtc_prefix_mask_bounds_and_coverage(self):
        torch.manual_seed(123)
        mask = _sample_rtc_prefix_mask(2000, 10, 4, torch.device("cpu"))
        self.assertIsNotNone(mask)
        self.assertEqual(tuple(mask.shape), (2000, 10))
        self.assertEqual(mask.dtype, torch.bool)
        lengths = mask.sum(dim=1)
        self.assertEqual(int(lengths.min()), 0)
        self.assertEqual(int(lengths.max()), 4)
        # Every prefix must be contiguous from index 0
        for row_idx in range(50):
            d = int(lengths[row_idx])
            self.assertTrue(bool(mask[row_idx, :d].all()))
            self.assertFalse(bool(mask[row_idx, d:].any()))

    def test_prepare_trained_rtc_prefix(self):
        x_t = torch.randn(1, 10, 32)
        prev = torch.arange(6 * 7, dtype=torch.float32).reshape(6, 7) + 1.0

        # Cold start cases
        self.assertEqual(_prepare_trained_rtc_prefix(x_t, None, 2, 4), (None, None))
        self.assertEqual(_prepare_trained_rtc_prefix(x_t, prev, 0, 4), (None, None))

        # Valid hard prefix d=3 -> dims 0..6 filled, dims 7..31 zero-padded, mask[:3]=True
        pref_acts, pref_mask = _prepare_trained_rtc_prefix(x_t, prev, 3, 4)
        self.assertEqual(tuple(pref_acts.shape), (1, 10, 32))
        self.assertEqual(tuple(pref_mask.shape), (1, 10))
        self.assertEqual(int(pref_mask.sum()), 3)
        self.assertTrue(torch.allclose(pref_acts[0, :3, :7], prev[:3, :7]))
        self.assertTrue(torch.all(pref_acts[0, :3, 7:] == 0.0))
        self.assertTrue(torch.all(pref_acts[0, 3:, :] == 0.0))

        # Leftover shorter than delay -> capped to leftover len
        short_prev = prev[:2]
        pref_acts2, pref_mask2 = _prepare_trained_rtc_prefix(x_t, short_prev, 3, 4)
        self.assertEqual(int(pref_mask2.sum()), 2)
        self.assertTrue(torch.allclose(pref_acts2[0, :2, :7], short_prev))

        # Delay exceeding checkpoint training_max_delay -> explicit ValueError
        with self.assertRaises(ValueError):
            _prepare_trained_rtc_prefix(x_t, prev, 5, 4)

        # Negative delay -> explicit ValueError
        with self.assertRaises(ValueError):
            _prepare_trained_rtc_prefix(x_t, prev, -1, 4)


class TestBackwardsCompatAndServerModes(unittest.TestCase):
    def test_existing_checkpoint_config_loads_with_max_delay_zero(self):
        ckpt = Path("/home/omah/piper_lerobot_web/checkpoints/pi05_real_all_mcap_20261119_base_30k_v1/030000/pretrained_model")
        if not ckpt.exists():
            self.skipTest(f"checkpoint not present at {ckpt}")
        cfg = PreTrainedConfig.from_pretrained(str(ckpt))
        self.assertEqual(cfg.type, "pi05")
        self.assertEqual(cfg.rtc_training_max_delay, 0)

    def test_server_arg_parser_defaults_to_guided(self):
        srv_dir = Path(__file__).resolve().parent.parent / "server_openpi"
        if not (srv_dir / "server.py").exists():
            self.skipTest("server_openpi/server.py not present in this checkout")
        if str(srv_dir) not in sys.path:
            sys.path.insert(0, str(srv_dir))
        import server as openpi_server

        args = openpi_server.build_arg_parser().parse_args(["--ckpt", "dummy", "--rtc"])
        self.assertTrue(args.rtc)
        self.assertEqual(args.rtc_mode, "guided")

        rtc_cfg, sched = openpi_server.make_rtc_config(7, 10.0, "EXP", mode="trained")
        self.assertEqual(rtc_cfg.mode, "trained")
        self.assertEqual(sched, "EXP")

        # Validate Server metadata & healthz expose rtc_mode without loading real weights
        class DummyPolicy:
            pass

        dummy = openpi_server.LeRobotPolicyWrapper.from_parts(
            policy=DummyPolicy(), pre=lambda x: x, post=lambda x: x, torch_mod=torch, rtc_enabled=True
        )
        dummy.rtc_mode = "trained"
        dummy.rtc_training_max_delay = 4
        dummy.compiled = True
        dummy.compile_mode = "default"

        import tempfile

        with tempfile.TemporaryDirectory() as tmpd:
            s_args = openpi_server.build_arg_parser().parse_args(
                ["--ckpt", "dummy", "--rtc", "--rtc-mode", "trained", "--log-dir", tmpd]
            )
            srv = openpi_server.Server(s_args, model=dummy)
            try:
                self.assertEqual(srv.metadata["rtc"]["mode"], "trained")
                self.assertEqual(srv.metadata["rtc"]["training_max_delay"], 4)
            finally:
                srv.log_f.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--core-only", action="store_true", help="skip omah server_openpi tests")
    known, rest = ap.parse_known_args()
    if known.core_only:
        suite = unittest.TestSuite()
        for cls in (TestTrainingTimeRTCConfig, TestTokenwiseEmbeddingsAndNorm, TestPrefixSamplingAndPreparation):
            suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        sys.exit(0 if res.wasSuccessful() else 1)
    unittest.main(argv=[sys.argv[0], *rest], verbosity=2)
