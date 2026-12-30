#!/usr/bin/env python3
"""Entrenamiento de Hipótesis 1: Modelos Ternarios 1,58-bit con SOAP / NorMuon++ + QAPT + Tequila.

Cumple todas las reglas fijas de Parámetro golfo (AGENTS.md):
  - Tokenizador oficial `spanislm-16k-baseline`
  - Dataset oficial `rubenfb23/parametro-golfo-train` (rev `afaac338583a34e7437504a26f2bfb12f7424285`)
  - Geometría exacta del baseline (`97.638.912` params, `2,929e17` FLOPs en Minigolfo)
  - Exportación 100 % nativa a `GPTNeoXForCausalLM` SIN `trust_remote_code`, guardando
    siempre pesos cuantizados reales `{-α, 0, +α}` (con escalas separadas Q, K, V, O, Up, Down)
    y sesgo de Tequila plegado de forma exacta.

Ejemplos:
  python experimentos/exp_ternarios_h1/train.py --verificar-hf
  python experimentos/exp_ternarios_h1/train.py --optimizador adamw --calendario cosine --pasos 400 --variante t0-lr15e4
  python experimentos/exp_ternarios_h1/train.py --optimizador soap --calendario wsd_1sqrt --qapt --wd-cooldown-zero --tequila-lambda 1e-3 --variante h1-soap-full
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent.parent.parent
EXP_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from .model import TernaryGPT, n_params, ternary_param_count
    from .optimizers import OPTIMIZER_PRESETS, build_optimizer
    from .schedules import (
        SCHEDULES,
        lr_multiplier,
        momentum_at,
        qapt_lambda_at,
        wd_multiplier_at,
    )
    from .telemetry import TernaryTelemetry
except ImportError:
    sys.path.insert(0, str(EXP_DIR))
    from model import TernaryGPT, n_params, ternary_param_count  # noqa: E402
    from optimizers import OPTIMIZER_PRESETS, build_optimizer  # noqa: E402
    from schedules import (  # noqa: E402
        SCHEDULES,
        lr_multiplier,
        momentum_at,
        qapt_lambda_at,
        wd_multiplier_at,
    )
    from telemetry import TernaryTelemetry  # noqa: E402

DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
STAGES = {
    "minigolfo": {"tokens": 500_000_000, "ficheros": 1},
    "golfo": {"tokens": 2_000_000_000, "ficheros": 4},
}
MODEL = {"layers": 12, "width": 768, "heads": 12, "mlp": 3072}
VOCAB, CTX, BATCH, SEED = 16384, 1000, 128, 101
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)


def load_rows(stage: str) -> np.ndarray:
    """Bloques de 1.001 tokens en el orden oficial de entrenamiento."""
    parts = []
    for i in range(STAGES[stage]["ficheros"]):
        path = hf_hub_download(
            DATASET,
            f"data/train-{i:05d}-of-00004.parquet",
            repo_type="dataset",
            revision=REVISION,
        )
        col = pq.read_table(path, columns=["tokens"]).column("tokens").combine_chunks()
        parts.append(col.flatten().to_numpy().reshape(-1, CTX + 1))
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def verify_exported_ternary_weights(
    sd: dict[str, torch.Tensor],
    *,
    layers: int,
    split_qkv_scale: bool,
) -> dict[str, int]:
    """Comprueba que todas las matrices ocultas exportadas tienen <= 3 valores distintos por proyección."""
    max_unique = 0
    checked_projections = 0
    for i in range(layers):
        for name, chunks in [
            (f"blocks.{i}.qkv.weight", 3 if split_qkv_scale else 1),
            (f"blocks.{i}.proj.weight", 1),
            (f"blocks.{i}.up.weight", 1),
            (f"blocks.{i}.down.weight", 1),
        ]:
            w = sd[name].detach().float()
            for chunk in w.chunk(chunks, dim=0):
                n_uniq = int(torch.unique(chunk).numel())
                max_unique = max(max_unique, n_uniq)
                checked_projections += 1
                if n_uniq > 3:
                    raise AssertionError(
                        f"Peso exportado no ternario en {name}: {n_uniq} valores distintos (esperado <= 3)"
                    )
    return {"checked_projections": checked_projections, "max_unique_values": max_unique}


def to_hf_model(
    net: TernaryGPT,
    *,
    model_cfg: dict | None = None,
    vocab: int = VOCAB,
    ctx: int = CTX,
    assert_ternary_if_full: bool = True,
) -> GPTNeoXForCausalLM:
    """Exporta `TernaryGPT` a `GPTNeoXForCausalLM` con pesos cuantizados reales y Tequila plegado."""
    mcfg = model_cfg or MODEL
    layers, width, heads = mcfg["layers"], mcfg["width"], mcfg["heads"]
    cfg = GPTNeoXConfig(
        vocab_size=vocab,
        hidden_size=width,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        intermediate_size=mcfg["mlp"],
        hidden_act="gelu",
        max_position_embeddings=ctx,
        use_parallel_residual=False,
        tie_word_embeddings=True,
        rope_theta=10000.0,
        rotary_pct=1.0,
        attention_bias=True,
        layer_norm_eps=1e-5,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        bos_token_id=0,
        eos_token_id=1,
    )

    sd = net.export_state_dict_for_hf()
    first_tm = next(iter(net.iter_ternary_modules()), (None, None))[1]
    is_full_ternary = net.ternary and first_tm is not None and first_tm.qapt_lambda >= 1.0 - 1e-6
    if assert_ternary_if_full and is_full_ternary:
        verify_exported_ternary_weights(sd, layers=layers, split_qkv_scale=net.split_qkv_scale)

    new = {
        "gpt_neox.embed_in.weight": sd["emb.weight"],
        "gpt_neox.final_layer_norm.weight": sd["ln.weight"],
        "gpt_neox.final_layer_norm.bias": sd["ln.bias"],
    }
    for i in range(layers):
        a, b = f"blocks.{i}.", f"gpt_neox.layers.{i}."
        for src, dst in [
            ("ln1", "input_layernorm"),
            ("ln2", "post_attention_layernorm"),
            ("proj", "attention.dense"),
            ("up", "mlp.dense_h_to_4h"),
            ("down", "mlp.dense_4h_to_h"),
        ]:
            for p_name in ("weight", "bias"):
                new[f"{b}{dst}.{p_name}"] = sd[f"{a}{src}.{p_name}"]
        for p_name in ("weight", "bias"):
            # [Q|K|V] -> orden por cabeza esperado por GPT-NeoX
            t = sd[f"{a}qkv.{p_name}"]
            t = t.reshape(3, heads, width // heads, *t.shape[1:]).transpose(0, 1).reshape(t.shape)
            new[f"{b}attention.query_key_value.{p_name}"] = t.contiguous()

    hf = GPTNeoXForCausalLM(cfg)
    missing, unexpected = hf.load_state_dict(new, strict=False)
    hf.tie_weights()
    assert not unexpected and set(missing) <= {"embed_out.weight", "lm_head.weight"}, (missing, unexpected)
    return hf


def save_hf(net: TernaryGPT, out: Path) -> None:
    """Guarda el checkpoint en formato Hugging Face nativo junto al tokenizador oficial."""
    hf = to_hf_model(net)
    hf.save_pretrained(out)
    tok = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    PreTrainedTokenizerFast(
        tokenizer_file=str(tok),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(out)


def verify_hf_parity(tequila_lambda: float = 1e-3) -> None:
    """Verificación completa en CPU/GPU: paridad de logits + pesos ternarios + Tequila plegado."""
    torch.manual_seed(0)
    net = TernaryGPT(
        VOCAB,
        context=CTX,
        ternary=True,
        split_qkv_scale=True,
        qapt_lambda=1.0,
        tequila_lambda=tequila_lambda,
        **MODEL,
    ).eval()
    hf = to_hf_model(net, assert_ternary_if_full=True).eval()

    idx = torch.randint(0, VOCAB, (2, 32))
    with torch.no_grad():
        logits_local = net(idx)
        logits_hf = hf(idx).logits
    max_diff = (logits_local - logits_hf).abs().max().item()
    assert max_diff < 1e-4, f"Divergencia local vs HF demasiado alta: {max_diff}"
    total_p = n_params(net)
    tern_p = ternary_param_count(net)
    assert total_p == 97_638_912, f"Parámetros inesperados: {total_p}"
    assert tern_p == 84_934_656, f"Parámetros ternarios inesperados: {tern_p}"
    print(
        f"OK paridad HF ternario (tequila={tequila_lambda}): "
        f"max_abs_diff={max_diff:.2e}, params={total_p:,}, ternarios={tern_p:,} (87.0%)",
        flush=True,
    )


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Entrenamiento Ternarios H1 (SOAP/NorMuon++ + QAPT + Tequila)")
    ap.add_argument("--etapa", choices=list(STAGES), default="minigolfo")
    ap.add_argument("--optimizador", choices=sorted(OPTIMIZER_PRESETS), default="soap")
    ap.add_argument("--calendario", choices=SCHEDULES, default="cosine")
    ap.add_argument("--variante", default="h1-base")
    ap.add_argument("--semilla", type=int, default=SEED)
    ap.add_argument("--salida", type=Path)
    ap.add_argument("--microbatch", type=int, default=16)
    ap.add_argument("--pasos", type=int, help="ablación corta con este número de pasos")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--verificar-hf", action="store_true")

    # Opciones de arquitectura / receta ternaria
    ap.add_argument("--denso", action="store_true", help="desactiva ternarización (control BF16)")
    ap.add_argument("--split-qkv-scale", dest="split_qkv_scale", action="store_true", default=True)
    ap.add_argument("--no-split-qkv-scale", dest="split_qkv_scale", action="store_false")
    ap.add_argument("--qapt", action="store_true", help="activa Continual QAPT (BF16 -> 1,58-bit)")
    ap.add_argument("--qapt-start", type=float, default=0.20, help="fracción de inicio de rampa QAPT")
    ap.add_argument("--qapt-ramp", type=float, default=0.04, help="duración de la rampa lineal QAPT")
    ap.add_argument("--tequila-lambda", type=float, default=0.0, help="reactiva zona muerta (p.ej. 1e-3)")
    ap.add_argument("--wd-cooldown-zero", action="store_true", help="fija wd=0 en matrices 2D en cooldown")

    # Overrides de optimizador y schedule
    ap.add_argument("--lr-2d", type=float, default=None)
    ap.add_argument("--lr-emb", type=float, default=None)
    ap.add_argument("--lr-1d", type=float, default=None)
    ap.add_argument("--wd-2d", type=float, default=None)
    ap.add_argument("--wd-emb", type=float, default=None)
    ap.add_argument("--cautious-wd", dest="cautious_wd", action="store_true", default=None)
    ap.add_argument("--no-cautious-wd", dest="cautious_wd", action="store_false")
    ap.add_argument("--split-qkv", dest="split_qkv", action="store_true", default=None)
    ap.add_argument("--no-split-qkv", dest="split_qkv", action="store_false")
    ap.add_argument("--ortho-mode", choices=("ns5", "polar5", "polar6"), default=None)
    ap.add_argument("--mars-gamma", type=float, default=None)
    ap.add_argument("--soap-max-dim", type=int, default=None)
    ap.add_argument("--soap-freq", type=int, default=None)
    ap.add_argument("--warmup", type=float, default=0.02)
    ap.add_argument("--floor", type=float, default=None)
    ap.add_argument("--decay-frac", type=float, default=0.35)
    ap.add_argument("--momentum-warmup", type=int, default=250)
    ap.add_argument("--clip-2d", type=float, default=1.0)
    ap.add_argument("--clip-aux", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--save-final-partial", action="store_true", default=True)
    ap.add_argument("--no-save-final-partial", dest="save_final_partial", action="store_false")

    args = ap.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.variante):
        ap.error("--variante debe empezar por letra o cifra y solo admite ASCII, punto, _ y -")
    if args.pasos is not None and args.pasos < 1:
        ap.error("--pasos debe ser positivo")
    if args.salida is None:
        name = f"{args.variante}-s{args.semilla}"
        if args.pasos is not None:
            name += f"-p{args.pasos}"
        args.salida = ROOT / "resultados" / "exp_ternarios_h1" / args.etapa / name
    return args


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def run_config(args, world: int, opt_cfg: dict) -> dict:
    return {
        "experimento": "exp_ternarios_h1",
        "etapa": args.etapa,
        "variante": args.variante,
        "optimizador": args.optimizador,
        "calendario": args.calendario,
        "semilla": args.semilla,
        "pasos": args.pasos,
        "dataset": DATASET,
        "revision": REVISION,
        "modelo": MODEL.copy(),
        "ternary": not args.denso,
        "split_qkv_scale": args.split_qkv_scale,
        "qapt": args.qapt,
        "qapt_start": args.qapt_start,
        "qapt_ramp": args.qapt_ramp,
        "tequila_lambda": args.tequila_lambda,
        "wd_cooldown_zero": args.wd_cooldown_zero,
        "model_sha256": file_sha256(EXP_DIR / "model.py"),
        "optimizers_sha256": file_sha256(EXP_DIR / "optimizers.py"),
        "schedules_sha256": file_sha256(EXP_DIR / "schedules.py"),
        "opt_cfg": opt_cfg,
        "vocab": VOCAB,
        "contexto": CTX,
        "lote": BATCH,
        "microbatch": args.microbatch,
        "gpus": world,
        "compile": not args.no_compile,
        "warmup": args.warmup,
        "floor": args.floor,
        "decay_frac": args.decay_frac,
        "momentum_warmup": args.momentum_warmup,
        "clip_2d": args.clip_2d,
        "clip_aux": args.clip_aux,
    }


def load_resume(path: Path, config: dict, total: int):
    if not path.exists():
        return None
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not isinstance(state.get("config"), dict):
        raise ValueError(f"{path} sin configuración. Usa otra --salida.")
    saved = state["config"]
    keys = config.keys() | saved.keys()
    changed = sorted(k for k in keys if k not in config or k not in saved or config[k] != saved[k])
    if state.get("total") != total:
        changed.append("total")
    if changed:
        raise ValueError(f"{path} incompatible ({', '.join(changed)}). Usa otra --salida.")
    return state


def main(argv=None):
    args = parse_args(argv)
    if args.verificar_hf:
        verify_hf_parity(tequila_lambda=0.0)
        verify_hf_parity(tequila_lambda=1e-3)
        return

    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    out = args.salida
    total = args.pasos or (STAGES[args.etapa]["tokens"] // (BATCH * CTX))

    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(local)
        torch.set_float32_matmul_precision("high")
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    main_rank = local == 0

    rows = load_rows(args.etapa)
    assert len(rows) >= total * BATCH, f"Faltan filas: {len(rows)} < {total * BATCH}"

    torch.manual_seed(args.semilla)
    init_qapt = qapt_lambda_at(0, total, enabled=args.qapt, start_frac=args.qapt_start, ramp_frac=args.qapt_ramp)
    net = TernaryGPT(
        VOCAB,
        context=CTX,
        ternary=not args.denso,
        split_qkv_scale=args.split_qkv_scale,
        qapt_lambda=init_qapt,
        tequila_lambda=args.tequila_lambda,
        **MODEL,
    ).to(device)

    opt, opt_cfg = build_optimizer(
        net,
        args.optimizador,
        lr_2d=args.lr_2d,
        lr_emb=args.lr_emb,
        lr_1d=args.lr_1d,
        wd_2d=args.wd_2d,
        wd_emb=args.wd_emb,
        cautious_wd=args.cautious_wd,
        split_qkv=args.split_qkv,
        ortho_mode=args.ortho_mode,
        mars_gamma=args.mars_gamma,
        soap_max_dim=args.soap_max_dim,
        soap_freq=args.soap_freq,
    )

    config = run_config(args, world, opt_cfg)
    resume = out / "resume.pt"
    state = load_resume(resume, config, total)

    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local]) if world > 1 else None
    forward = ddp or net
    if not args.no_compile and device.type == "cuda":
        forward = torch.compile(forward)

    if main_rank:
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    start, elapsed = 0, 0.0
    if state is not None:
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start, elapsed = state["step"], state["elapsed"]
        del state

    telemetry = TernaryTelemetry(net) if (main_rank and not args.denso) else None
    if args.pasos is None:
        cuts = {round(total * f): f"ck_{round(f * 100):03d}" for f in CHECKPOINTS}
    else:
        cuts = {total: f"ck_p{total}"} if args.save_final_partial else {}

    log = open(out / "log.jsonl" if main_rank else os.devnull, "a", encoding="utf-8")
    t0 = mark = time.time()
    window = torch.zeros((), device=device)
    steps_in_window = 0
    checkpoint_meta: dict[str, dict] = {}
    amp_ctx = (
        (lambda: torch.autocast("cuda", dtype=torch.bfloat16))
        if device.type == "cuda"
        else contextlib.nullcontext
    )

    for step in range(start, total):
        done = step + 1
        is_log_step = (done % args.log_every == 0) or (done == total)

        # 1. Calendarios de LR, momentum, QAPT y weight decay
        lr_mult = lr_multiplier(
            step,
            total,
            schedule=args.calendario,
            warmup_frac=args.warmup,
            floor=args.floor,
            decay_frac=args.decay_frac,
        )
        opt.set_lr_multiplier(lr_mult)
        if args.optimizador in ("muon", "normuon_plus", "mars_normuon"):
            opt.set_momentum_2d(momentum_at(step, total, warmup_steps=args.momentum_warmup))

        wd_mult = wd_multiplier_at(
            step,
            total,
            schedule=args.calendario,
            warmup_frac=args.warmup,
            decay_frac=args.decay_frac,
            zero_in_cooldown=args.wd_cooldown_zero,
        )
        opt.set_wd_multiplier(wd_mult, only_2d=True)

        qapt_lam = qapt_lambda_at(
            step,
            total,
            enabled=args.qapt,
            start_frac=args.qapt_start,
            ramp_frac=args.qapt_ramp,
        )
        if not args.denso:
            net.set_qapt_lambda(qapt_lam)

        # 2. Forward + Backward con acumulación de microbatches
        batch = torch.from_numpy(rows[step * BATCH : (step + 1) * BATCH].astype(np.int64))
        opt.zero_grad(set_to_none=True)
        chunks = batch[local::world].split(args.microbatch)
        for i, chunk in enumerate(chunks):
            chunk = chunk.to(device, non_blocking=(device.type == "cuda"))
            sync = ddp.no_sync() if ddp is not None and i < len(chunks) - 1 else contextlib.nullcontext()
            with sync:
                with amp_ctx():
                    logits = forward(chunk[:, :-1])
                    loss = F.cross_entropy(logits.float().flatten(0, 1), chunk[:, 1:].flatten())
                (loss * len(chunk) / len(batch) * world).backward()
            window += loss.detach() * len(chunk) / len(batch)

        # 3. Recorte de gradiente separado (2D vs auxiliar) + captura pre-step de telemetría
        gnorm_2d = float(torch.nn.utils.clip_grad_norm_(opt.params_2d, args.clip_2d).item())
        gnorm_aux = float(torch.nn.utils.clip_grad_norm_(opt.params_aux, args.clip_aux).item())

        if telemetry is not None and is_log_step:
            telemetry.capture_pre_step()
        opt.step()

        steps_in_window += 1
        if is_log_step:
            mean = window.clone()
            if world > 1:
                dist.all_reduce(mean)
            mean_val = mean.item() / steps_in_window
            if not math.isfinite(mean_val):
                raise RuntimeError(f"pérdida no finita en el paso {done}")
            tps = steps_in_window * BATCH * CTX / max(time.time() - mark, 1e-6)
            line = {
                "paso": done,
                "tokens": done * BATCH * CTX,
                "perdida": round(mean_val, 4),
                "lr_mult": round(lr_mult, 6),
                "lr_2d": round(opt_cfg["lr_2d"] * lr_mult, 7),
                "wd_mult": round(wd_mult, 4),
                "qapt_lambda": round(qapt_lam, 4),
                "grad_norm_2d": round(gnorm_2d, 4),
                "grad_norm_aux": round(gnorm_aux, 4),
                "upd_ratio_2d": round(opt.last_upd_ratio_2d, 6),
                "tokens_por_s": round(tps),
            }
            if telemetry is not None:
                line.update(telemetry.compute_post_step())
            if main_rank:
                print(json.dumps(line), file=log, flush=True)
                print(line, flush=True)
            window = torch.zeros((), device=device)
            steps_in_window = 0
            mark = time.time()

        if done in cuts and main_rank:
            ck_name = cuts[done]
            save_hf(net, out / ck_name)
            checkpoint_meta[ck_name] = {
                "paso": done,
                "tokens": done * BATCH * CTX,
                "qapt_lambda": round(qapt_lam, 4),
                "es_ternario_puro": (not args.denso) and (qapt_lam >= 1.0 - 1e-6),
            }
            tmp = resume.with_name("resume.tmp.pt")
            torch.save(
                {
                    "config": config,
                    "model": net.state_dict(),
                    "opt": opt.state_dict(),
                    "step": done,
                    "total": total,
                    "elapsed": elapsed + time.time() - t0,
                },
                tmp,
            )
            tmp.replace(resume)
            print(f"checkpoint {ck_name} ({done * BATCH * CTX:,} tokens, qapt={qapt_lam:.2f})", flush=True)

    log.close()
    if main_rank:
        seconds = elapsed + time.time() - t0
        tokens = total * BATCH * CTX
        params = n_params(net)
        summary = {
            "experimento": "exp_ternarios_h1",
            "etapa": args.etapa,
            "variante": args.variante,
            "optimizador": args.optimizador,
            "calendario": args.calendario,
            "ternary": not args.denso,
            "split_qkv_scale": args.split_qkv_scale,
            "qapt": args.qapt,
            "tequila_lambda": args.tequila_lambda,
            "wd_cooldown_zero": args.wd_cooldown_zero,
            "opt_cfg": opt_cfg,
            "parcial": args.pasos is not None,
            "semilla": args.semilla,
            "parametros": params,
            "parametros_ternarios": ternary_param_count(net),
            "tokens": tokens,
            "flops_6nd": 6 * params * tokens,
            "gpus": world,
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
            "segundos": round(seconds),
            "horas_gpu": round(seconds * world / 3600, 3),
            "tokens_por_s": round(tokens / max(seconds, 1e-6)),
            "vram_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else 0.0,
            "checkpoints": checkpoint_meta,
            "dataset": DATASET,
            "revision": REVISION,
            "torch": torch.__version__,
        }
        (out / "resumen.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(summary, flush=True)

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
