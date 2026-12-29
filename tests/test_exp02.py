"""Tests unitarios en CPU para EXP-02 (optimizadores geométricos, calendarios, regularización y HF)."""
from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "experimentos" / "exp02_optimizadores"


def _load_module(mod_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


if str(ROOT / "baseline") not in sys.path:
    sys.path.insert(0, str(ROOT / "baseline"))
if str(EXP_DIR) not in sys.path:
    sys.path.append(str(EXP_DIR))  # append (no insert) para no sombrear baseline/train.py

from model import GPT  # noqa: E402
from optimizers import (  # noqa: E402
    NS_CLASSIC_5,
    OPTIMIZER_PRESETS,
    POLAR_EXPRESS_5,
    POLAR_EXPRESS_6,
    build_optimizer,
    orthogonalize_polar,
    partition_baseline_params,
)
from regularization import LAWAWindow, QKClipController, compute_z_loss  # noqa: E402
from schedules import SCHEDULES, lr_multiplier, momentum_at  # noqa: E402

exp02_train = _load_module("exp02_train_mod", EXP_DIR / "train.py")


def _tiny_gpt():
    torch.manual_seed(42)
    return GPT(vocab=128, layers=2, width=32, heads=4, mlp=64, context=16)


class TestExp02Optimizers(unittest.TestCase):
    def test_partition_counts(self):
        net = _tiny_gpt()
        b = partition_baseline_params(net)
        self.assertEqual(len(b["qkv"]), 2)
        self.assertEqual(len(b["hidden_2d"]), 6)  # proj, up, down × 2 capas
        self.assertEqual(len(b["emb"]), 1)
        self.assertGreater(len(b["one_d"]), 0)
        total = sum(p.numel() for group in b.values() for p in group)
        self.assertEqual(total, sum(p.numel() for p in net.parameters()))

    def test_polar_express_beats_ns5_accuracy(self):
        torch.manual_seed(0)
        g = torch.randn(32, 32)
        # Espectro normalizado por Frobenius con valores singulares en [1e-3, ~0.95] (rango de diseño Remez)
        u, _, vh = torch.linalg.svd(g)
        s = torch.logspace(-2.5, 0, 32)
        s = s / s.norm()  # ahora σ_min ≈ 1.4e-3 ∈ [1e-3, 1] tras normalización Frobenius
        m = u @ torch.diag(s) @ vh
        o_ns = orthogonalize_polar(m, coeffs=NS_CLASSIC_5, norm_safety=1.0)
        o_p5 = orthogonalize_polar(m, coeffs=POLAR_EXPRESS_5, norm_safety=1.02)
        o_p6 = orthogonalize_polar(m, coeffs=POLAR_EXPRESS_6, norm_safety=1.01)

        err_ns = (torch.linalg.svdvals(o_ns) - 1.0).abs().max().item()
        err_p5 = (torch.linalg.svdvals(o_p5) - 1.0).abs().max().item()
        err_p6 = (torch.linalg.svdvals(o_p6) - 1.0).abs().max().item()
        self.assertLess(err_p5, err_ns)
        self.assertLess(err_p6, 0.02)

    def test_all_optimizers_step_and_reduce_loss(self):
        torch.manual_seed(7)
        x = torch.randint(0, 128, (4, 15))
        y = torch.randint(0, 128, (4, 15))

        for name in sorted(OPTIMIZER_PRESETS):
            with self.subTest(optimizador=name):
                net = _tiny_gpt()
                kwargs = {}
                if name == "soap":
                    kwargs = {"soap_max_dim": 64, "soap_freq": 2}
                elif name == "psgd_kron":
                    kwargs = {"psgd_mode": "one_diag"}
                opt, _ = build_optimizer(net, name, **kwargs)

                losses = []
                for step in range(6):
                    opt.set_lr_multiplier(lr_multiplier(step, 6, schedule="cosine"))
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(net(x).flatten(0, 1), y.flatten())
                    loss.backward()
                    opt.step()
                    losses.append(loss.item())
                    for p in net.parameters():
                        self.assertTrue(torch.isfinite(p).all(), f"NaN/Inf en {name} paso {step}")

                self.assertLess(losses[-1], losses[0], f"{name} no redujo la pérdida: {losses}")

                # Verifica round-trip de state_dict (reanudación)
                sd = opt.state_dict()
                opt2, _ = build_optimizer(net, name, **kwargs)
                opt2.load_state_dict(sd)

    def test_lr_multiplier_preserves_distinct_group_lrs(self):
        net = _tiny_gpt()
        opt, _ = build_optimizer(net, "normuon_plus", lr_2d=0.02, lr_emb=0.002, lr_1d=0.001)
        opt.set_lr_multiplier(0.5)
        self.assertAlmostEqual(opt.opt_2d.param_groups[0]["lr"], 0.01)
        self.assertAlmostEqual(opt.opt_aux.param_groups[0]["lr"], 0.001)
        self.assertAlmostEqual(opt.opt_aux.param_groups[1]["lr"], 0.0005)


class TestExp02SchedulesAndReg(unittest.TestCase):
    def test_schedules_endpoints(self):
        for sched in SCHEDULES:
            with self.subTest(schedule=sched):
                m0 = lr_multiplier(0, 100, schedule=sched)
                self.assertGreater(m0, 0.0)
                m_end = lr_multiplier(99, 100, schedule=sched)
                expected_end = 0.1 if sched == "cosine" else 0.0
                self.assertAlmostEqual(m_end, expected_end, places=5)
        self.assertAlmostEqual(momentum_at(0, 1000, warmup_steps=200), 0.85)
        self.assertAlmostEqual(momentum_at(200, 1000, warmup_steps=200), 0.95)

    def test_z_loss_and_qk_clip_and_lawa(self):
        net = _tiny_gpt()
        # Infla qkv.weight y qkv.bias para forzar disparo de QK-Clip
        with torch.no_grad():
            net.blocks[0].qkv.weight.mul_(20.0)
            net.blocks[0].qkv.bias.fill_(2.0)

        ctrl = QKClipController(net, tau=5.0, clip_weights=True)
        x = torch.randint(0, 128, (2, 16))
        peak_before, clipped = ctrl.probe_and_clip(x)
        self.assertGreater(peak_before, 5.0)
        self.assertGreater(clipped, 0)
        peak_after, _ = ctrl.probe_and_clip(x)
        self.assertLess(peak_after, peak_before)

        # Z-loss
        logits = net(x).float().flatten(0, 1)
        zl = compute_z_loss(logits, 1e-4)
        self.assertGreater(zl.item(), 0.0)

        # LAWA
        lawa = LAWAWindow(max_snapshots=2)
        lawa.record(net)
        with torch.no_grad():
            net.emb.weight.add_(2.0)
        lawa.record(net)
        avg = lawa.averaged_state_dict()
        torch.testing.assert_close(avg["emb.weight"], net.emb.weight.cpu() - 1.0)

    def test_resume_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "resume.pt"
            args = exp02_train.parse_args(["--optimizador", "soap", "--pasos", "40", "--salida", tmp])
            cfg = exp02_train.run_config(args, 1, OPTIMIZER_PRESETS["soap"])
            state = {"config": cfg, "total": 40, "step": 10, "elapsed": 1.0, "model": {}, "opt": {}}
            torch.save(state, path)
            restored = exp02_train.load_resume(path, cfg, 40)
            self.assertEqual(restored["step"], 10)
            with self.assertRaisesRegex(ValueError, "optimizador"):
                exp02_train.load_resume(path, {**cfg, "optimizador": "psgd_kron"}, 40)


if __name__ == "__main__":
    unittest.main()
