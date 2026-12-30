"""Tests unitarios en CPU para Ternarios H1 (SOAP/NorMuon++ + Continual QAPT + Tequila)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experimentos.exp_ternarios_h1.model import (  # noqa: E402
    TernaryGPT,
    TernaryLinear,
    n_params,
    quantize_absmean_chunks,
    ternary_param_count,
)
from experimentos.exp_ternarios_h1.optimizers import build_optimizer  # noqa: E402
from experimentos.exp_ternarios_h1.schedules import qapt_lambda_at, wd_multiplier_at  # noqa: E402
from experimentos.exp_ternarios_h1.telemetry import TernaryTelemetry  # noqa: E402
from experimentos.exp_ternarios_h1.train import (  # noqa: E402
    to_hf_model,
    verify_exported_ternary_weights,
)

TINY_CFG = {"layers": 2, "width": 64, "heads": 4, "mlp": 128}
TINY_VOCAB = 128
TINY_CTX = 32


class TestTernariosH1(unittest.TestCase):
    def test_exact_param_counts_match_baseline(self):
        net = TernaryGPT(16384, 12, 768, 12, 3072, context=1000, ternary=True, split_qkv_scale=True)
        self.assertEqual(n_params(net), 97_638_912)
        self.assertEqual(ternary_param_count(net), 84_934_656)
        self.assertEqual(len(list(net.iter_ternary_modules())), 48)

    def test_separate_projection_scales_qkv(self):
        torch.manual_seed(7)
        layer = TernaryLinear(32, 96, scale_chunks=3, qapt_lambda=1.0, tequila_lambda=0.0)
        with torch.no_grad():
            layer.weight[:32].mul_(0.5)
            layer.weight[32:64].mul_(2.0)
            layer.weight[64:].mul_(5.0)
        w_q, codes, alpha = quantize_absmean_chunks(layer.weight, scale_chunks=3)
        self.assertEqual(alpha.shape, (3, 1, 1))
        a_q, a_k, a_v = alpha.view(-1).tolist()
        self.assertLess(a_q, a_k)
        self.assertLess(a_k, a_v)
        self.assertTrue(set(torch.unique(codes).tolist()).issubset({-1, 0, 1}))
        for c_idx, chunk in enumerate(w_q.chunk(3, dim=0)):
            uniq = torch.unique(chunk)
            self.assertLessEqual(uniq.numel(), 3)
            expected = torch.tensor([-alpha[c_idx].item(), 0.0, alpha[c_idx].item()])
            for v in uniq:
                self.assertLess((expected - v).abs().min().item(), 1e-6)

    def test_ste_and_tequila_exact_gradients(self):
        torch.manual_seed(11)
        x = torch.randn(4, 16)
        # Caso 1: STE sin Tequila -> gradiente exacto dL/dW = dL/dY^T @ X incluso en zona muerta
        layer_ste = TernaryLinear(16, 8, bias=True, scale_chunks=1, qapt_lambda=1.0, tequila_lambda=0.0)
        y = layer_ste(x)
        loss = y.sum()
        loss.backward()
        expected_ste = torch.ones_like(y).T @ x
        self.assertTrue(torch.allclose(layer_ste.weight.grad, expected_ste, atol=1e-5))

        # Caso 2: STE + Tequila -> pesos en zona muerta reciben además λ_teq * sum_b dL/dY_{b,j}
        lam_teq = 0.05
        layer_teq = TernaryLinear(16, 8, bias=True, scale_chunks=1, qapt_lambda=1.0, tequila_lambda=lam_teq)
        layer_teq.load_state_dict(layer_ste.state_dict())
        _, codes, _ = quantize_absmean_chunks(layer_teq.weight, scale_chunks=1)
        dead_mask = (codes == 0).view_as(layer_teq.weight)
        self.assertGreater(int(dead_mask.sum().item()), 0)

        y2 = layer_teq(x)
        y2.sum().backward()
        dy_sum = torch.ones_like(y2).sum(dim=0, keepdim=True).T  # (8, 1) = batch_size
        expected_teq = expected_ste + lam_teq * dy_sum * dead_mask.float()
        self.assertTrue(torch.allclose(layer_teq.weight.grad, expected_teq, atol=1e-5))

    def test_hf_export_parity_and_quantized_weights_with_tequila(self):
        for teq in (0.0, 1e-2):
            with self.subTest(tequila_lambda=teq):
                torch.manual_seed(42)
                net = TernaryGPT(
                    TINY_VOCAB,
                    context=TINY_CTX,
                    ternary=True,
                    split_qkv_scale=True,
                    qapt_lambda=1.0,
                    tequila_lambda=teq,
                    **TINY_CFG,
                ).eval()
                sd_exp = net.export_state_dict_for_hf()
                info = verify_exported_ternary_weights(sd_exp, layers=TINY_CFG["layers"], split_qkv_scale=True)
                # 2 capas × (3 proyecciones Q,K,V + proj + up + down) = 12 proyecciones
                self.assertEqual(info["checked_projections"], 12)
                self.assertLessEqual(info["max_unique_values"], 3)

                hf = to_hf_model(
                    net, model_cfg=TINY_CFG, vocab=TINY_VOCAB, ctx=TINY_CTX, assert_ternary_if_full=True
                ).eval()
                idx = torch.randint(0, TINY_VOCAB, (2, 16))
                with torch.no_grad():
                    diff = (net(idx) - hf(idx).logits).abs().max().item()
                self.assertLess(diff, 1e-4)

    def test_qapt_and_wd_cooldown_schedules(self):
        total = 3906
        # Antes del 20% (paso 781): BF16 puro
        self.assertEqual(qapt_lambda_at(0, total, enabled=True, start_frac=0.20, ramp_frac=0.04), 0.0)
        self.assertEqual(qapt_lambda_at(780, total, enabled=True, start_frac=0.20, ramp_frac=0.04), 0.0)
        # Mitad de rampa (paso 859): ~0.5
        mid = qapt_lambda_at(859, total, enabled=True, start_frac=0.20, ramp_frac=0.04)
        self.assertTrue(0.45 < mid < 0.55)
        # Antes de ck_025 (paso 976): 100% ternario
        self.assertEqual(qapt_lambda_at(976, total, enabled=True, start_frac=0.20, ramp_frac=0.04), 1.0)
        # Desactivado: 1.0 desde el paso 0
        self.assertEqual(qapt_lambda_at(0, total, enabled=False), 1.0)

        # Cooldown wd=0
        self.assertEqual(wd_multiplier_at(1000, total, schedule="wsd_1sqrt", decay_frac=0.35, zero_in_cooldown=True), 1.0)
        self.assertEqual(wd_multiplier_at(3500, total, schedule="wsd_1sqrt", decay_frac=0.35, zero_in_cooldown=True), 0.0)

    def test_optimizers_step_wd_cooldown_and_resume(self):
        for opt_name in ("adamw", "soap", "normuon_plus"):
            with self.subTest(opt=opt_name):
                torch.manual_seed(101)
                net = TernaryGPT(
                    TINY_VOCAB,
                    context=TINY_CTX,
                    ternary=True,
                    split_qkv_scale=True,
                    qapt_lambda=1.0,
                    tequila_lambda=1e-3,
                    **TINY_CFG,
                )
                opt, _ = build_optimizer(net, opt_name, soap_max_dim=128, soap_freq=2)
                idx = torch.randint(0, TINY_VOCAB, (4, 17))
                losses = []
                for step in range(4):
                    opt.set_lr_multiplier(1.0)
                    opt.set_wd_multiplier(0.0 if step >= 2 else 1.0, only_2d=True)
                    if step >= 2:
                        for g in (opt.opt_2d.param_groups if opt.opt_2d else opt.opt_aux.param_groups[:1]):
                            self.assertEqual(g["weight_decay"], 0.0)
                    opt.zero_grad()
                    logits = net(idx[:, :-1])
                    loss = F.cross_entropy(logits.flatten(0, 1), idx[:, 1:].flatten())
                    loss.backward()
                    opt.step()
                    losses.append(loss.item())
                self.assertLess(losses[-1], losses[0])

                # Verifica round-trip de state_dict para reanudación
                saved_opt = opt.state_dict()
                saved_net = net.state_dict()
                net2 = TernaryGPT(
                    TINY_VOCAB, context=TINY_CTX, ternary=True, split_qkv_scale=True,
                    qapt_lambda=1.0, tequila_lambda=1e-3, **TINY_CFG,
                )
                opt2, _ = build_optimizer(net2, opt_name, soap_max_dim=128, soap_freq=2)
                net2.load_state_dict(saved_net)
                opt2.load_state_dict(saved_opt)
                opt2.zero_grad()
                F.cross_entropy(net2(idx[:, :-1]).flatten(0, 1), idx[:, 1:].flatten()).backward()
                opt2.step()

    def test_telemetry_detects_flips_and_deadzone(self):
        torch.manual_seed(3)
        net = TernaryGPT(
            TINY_VOCAB, context=TINY_CTX, ternary=True, split_qkv_scale=True,
            qapt_lambda=1.0, tequila_lambda=1e-2, **TINY_CFG,
        )
        tel = TernaryTelemetry(net)
        tel.capture_pre_step()
        # Invertimos signos de todos los pesos ternarios -> flip_rate_step debe ser alto (~1 - deadzone)
        with torch.no_grad():
            for _, m in net.iter_ternary_modules():
                m.weight.neg_()
        stats = tel.compute_post_step()
        self.assertGreater(stats["flip_rate_step"], 0.4)
        self.assertAlmostEqual(stats["flip_rate_step"], stats["flip_rate_window"], places=5)
        self.assertAlmostEqual(
            stats["deadzone_frac"] + stats["pos_frac"] + stats["neg_frac"],
            1.0,
            places=3,
        )
        self.assertGreater(stats["tequila_bias_rms"], 0.0)
        self.assertGreater(stats["step_snr"], 0.0)


if __name__ == "__main__":
    unittest.main()
