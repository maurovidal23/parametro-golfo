#!/usr/bin/env python3
"""Entrena EXP-02 (investigación de optimizadores geométricos) sobre el baseline oficial intacto.

Usa exactamente `baseline/model.py` (GPT denso 12L×768d, 97.638.912 params, exportable 1:1
a `GPTNeoXForCausalLM`), el mismo dataset y orden, y el mismo presupuesto de FLOPs.

Ejemplos desde la raíz del repositorio:
  python experimentos/exp02_optimizadores/train.py --verificar-hf
  torchrun --nproc_per_node=1 experimentos/exp02_optimizadores/train.py --optimizador soap --calendario cosine
  torchrun --nproc_per_node=1 experimentos/exp02_optimizadores/train.py --optimizador psgd_kron --calendario cosine
  torchrun --nproc_per_node=1 experimentos/exp02_optimizadores/train.py --optimizador normuon_plus --calendario cosine
  torchrun --nproc_per_node=1 experimentos/exp02_optimizadores/train.py --optimizador mars_normuon --calendario wsd_1sqrt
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
sys.path.insert(0, str(ROOT / "baseline"))
sys.path.insert(0, str(EXP_DIR))

from model import GPT, n_params  # noqa: E402
from optimizers import OPTIMIZER_PRESETS, build_optimizer  # noqa: E402
from regularization import LAWAWindow, QKClipController, compute_z_loss  # noqa: E402
from schedules import SCHEDULES, lr_multiplier, momentum_at  # noqa: E402

DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
STAGES = {"minigolfo": {"tokens": 500_000_000, "ficheros": 1}, "golfo": {"tokens": 2_000_000_000, "ficheros": 4}}
MODEL = {"layers": 12, "width": 768, "heads": 12, "mlp": 3072}
VOCAB, CTX, BATCH, SEED = 16384, 1000, 128, 101
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)


def load_rows(stage: str) -> np.ndarray:
    """Bloques de 1.001 tokens en el orden oficial de entrenamiento."""
    parts = []
    for i in range(STAGES[stage]["ficheros"]):
        path = hf_hub_download(DATASET, f"data/train-{i:05d}-of-00004.parquet", repo_type="dataset", revision=REVISION)
        col = pq.read_table(path, columns=["tokens"]).column("tokens").combine_chunks()
        parts.append(col.flatten().to_numpy().reshape(-1, CTX + 1))
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def to_hf_model(net_or_sd) -> GPTNeoXForCausalLM:
    """Convierte `baseline/model.py` (o su state_dict) a `GPTNeoXForCausalLM` exacto."""
    layers, width, heads = MODEL["layers"], MODEL["width"], MODEL["heads"]
    cfg = GPTNeoXConfig(
        vocab_size=VOCAB,
        hidden_size=width,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        intermediate_size=MODEL["mlp"],
        hidden_act="gelu",
        max_position_embeddings=CTX,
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
    raw_sd = net_or_sd.state_dict() if isinstance(net_or_sd, torch.nn.Module) else net_or_sd
    sd = {k: v.detach().cpu() for k, v in raw_sd.items()}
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
            t = sd[f"{a}qkv.{p_name}"]
            t = t.reshape(3, heads, width // heads, *t.shape[1:]).transpose(0, 1).reshape(t.shape)
            new[f"{b}attention.query_key_value.{p_name}"] = t.contiguous()
    hf = GPTNeoXForCausalLM(cfg)
    missing, unexpected = hf.load_state_dict(new, strict=False)
    hf.tie_weights()
    assert not unexpected and set(missing) <= {"embed_out.weight", "lm_head.weight"}, (missing, unexpected)
    return hf


def save_hf(net_or_sd, out: Path) -> None:
    """Exporta checkpoint en formato `GPTNeoXForCausalLM` junto al tokenizador oficial."""
    hf = to_hf_model(net_or_sd)
    hf.save_pretrained(out)
    tok = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    PreTrainedTokenizerFast(
        tokenizer_file=str(tok),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(out)


@torch.no_grad()
def verify_hf_equivalence() -> float:
    """Comprueba equivalencia numérica exacta entre `baseline/model.py` y `GPTNeoXForCausalLM`."""
    torch.manual_seed(SEED)
    net = GPT(VOCAB, context=CTX, **MODEL).eval()
    hf = to_hf_model(net).eval()
    x = torch.randint(0, VOCAB, (2, 32), dtype=torch.long)
    diff = (net(x) - hf(x).logits).abs().max().item()
    params = n_params(net)
    flops_mg = 6 * params * 499_968_000
    print(f"Parámetros: {params:,} | FLOPs Minigolfo: {flops_mg:.4e} | max_abs_diff HF: {diff:.2e}")
    assert params == 97_638_912, f"Parámetros inesperados: {params}"
    assert flops_mg <= 3.0e17, f"Excede presupuesto Minigolfo: {flops_mg:.4e}"
    assert diff < 1e-4, f"Divergencia HF demasiado alta: {diff}"
    print("VERIFICACIÓN HF: OK")
    return diff


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="EXP-02: investigación de optimizadores geométricos sobre el baseline oficial")
    ap.add_argument("--etapa", choices=list(STAGES), default="minigolfo")
    ap.add_argument("--optimizador", choices=sorted(OPTIMIZER_PRESETS), default="normuon_plus")
    ap.add_argument("--calendario", choices=list(SCHEDULES), default="cosine")
    ap.add_argument("--variante", help="etiqueta de la ejecución (por defecto '<optimizador>-<calendario>')")
    ap.add_argument("--semilla", type=int, default=SEED)
    ap.add_argument("--salida", type=Path, help="carpeta de salida alternativa")
    ap.add_argument("--microbatch", type=int, default=16, help="bájalo si falta VRAM (p. ej. 8 en L4 con full SOAP)")
    ap.add_argument("--pasos", type=int, help="prueba corta con este número de pasos")
    ap.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16", help="bf16 oficial (Ampere+); fp16 solo para pruebas en T4")
    ap.add_argument("--solo-ultimo-ck", action="store_true", help="guarda solo ck_100 (útil en smoke tests cortos)")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--verificar-hf", action="store_true", help="verifica equivalencia exacta con GPTNeoXForCausalLM y sale")

    # Overrides opcionales de hiperparámetros del optimizador
    ap.add_argument("--lr-2d", type=float, default=None, help="override LR base del optimizador 2D")
    ap.add_argument("--lr-emb", type=float, default=None, help="override LR base de emb.weight (AdamW)")
    ap.add_argument("--lr-1d", type=float, default=None, help="override LR base de LayerNorms/biases (AdamW)")
    ap.add_argument("--wd-2d", type=float, default=None, help="override weight decay en matrices 2D")
    ap.add_argument("--wd-emb", type=float, default=None, help="override weight decay en emb.weight")
    ap.add_argument("--cautious-wd", type=str, choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--split-qkv", type=str, choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--ortho", choices=("ns5", "polar5", "polar6"), default=None)
    ap.add_argument("--mars-gamma", type=float, default=None)
    ap.add_argument("--soap-max-dim", type=int, default=None, help="1024 (one-sided, 1.06GB) o 4096 (full, 3.38GB)")
    ap.add_argument("--soap-freq", type=int, default=None, help="frecuencia de actualización de eigenbase en SOAP")
    ap.add_argument("--psgd-mode", choices=("one_diag", "full", "all_diag"), default=None)

    # Overrides de calendario, clipping y regularización auxiliar
    ap.add_argument("--warmup", type=float, default=0.02)
    ap.add_argument("--floor", type=float, default=None)
    ap.add_argument("--decay-frac", type=float, default=0.25, help="fracción de decay final para WSD")
    ap.add_argument("--momentum-warmup", type=int, default=250, help="pasos de warmup β1 0.85→0.95 en Muon/NorMuon (0=off)")
    ap.add_argument("--clip-2d", type=float, default=1.0, help="recorte de gradiente para matrices 2D (0=sin recorte)")
    ap.add_argument("--clip-aux", type=float, default=1.0, help="recorte de gradiente para emb+1D (0=sin recorte)")
    ap.add_argument("--z-loss", type=float, default=0.0, help="coeficiente de Z-loss en logits (p. ej. 1e-4)")
    ap.add_argument("--qk-clip", action="store_true", help="activa QK-Clip (arXiv:2507.20534) si max_attn_logit > --qk-tau")
    ap.add_argument("--qk-tau", type=float, default=100.0)
    ap.add_argument("--qk-probe-every", type=int, default=25, help="frecuencia de sonda Cauchy-Schwarz de atención")
    ap.add_argument("--log-every", type=int, default=25, help="frecuencia de registro de métricas en pasos")
    ap.add_argument("--lawa-snapshots", type=int, default=0, help="si >0, guarda promedio LAWA de últimos K snapshots en ck_100_lawa")
    ap.add_argument("--lawa-every", type=int, default=25, help="cada cuántos pasos registrar snapshot LAWA en el tramo final")

    args = ap.parse_args(argv)
    if args.variante is None:
        args.variante = f"{args.optimizador}-{args.calendario}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.variante):
        ap.error("--variante debe empezar por una letra o cifra y solo admite letras ASCII, cifras, punto, _ y -")
    if args.pasos is not None and args.pasos < 1:
        ap.error("--pasos debe ser positivo")
    if args.salida is None:
        name = f"{args.variante}-s{args.semilla}"
        if args.pasos is not None:
            name += f"-p{args.pasos}"
        args.salida = ROOT / "resultados" / "exp02" / args.etapa / name
    return args


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def _tri_bool(flag: str) -> bool | None:
    if flag == "auto":
        return None
    return flag == "on"


def run_config(args, world: int, opt_cfg: dict) -> dict:
    """Configuración completa + huellas de código para garantizar reanudación segura."""
    return {
        "experimento": "exp02_optimizadores",
        "etapa": args.etapa,
        "variante": args.variante,
        "optimizador": args.optimizador,
        "calendario": args.calendario,
        "semilla": args.semilla,
        "pasos": args.pasos,
        "dataset": DATASET,
        "revision": REVISION,
        "modelo": MODEL.copy(),
        "modelo_sha256": _file_sha256(ROOT / "baseline" / "model.py"),
        "optimizadores_sha256": _file_sha256(EXP_DIR / "optimizers.py"),
        "calendarios_sha256": _file_sha256(EXP_DIR / "schedules.py"),
        "regularizacion_sha256": _file_sha256(EXP_DIR / "regularization.py"),
        "opt_cfg": {k: list(v) if isinstance(v, tuple) else v for k, v in opt_cfg.items()},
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
        "z_loss": args.z_loss,
        "qk_clip": args.qk_clip,
        "qk_tau": args.qk_tau,
        "lawa_snapshots": args.lawa_snapshots,
    }


def load_resume(path: Path, config: dict, total: int):
    if not path.exists():
        return None
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not isinstance(state.get("config"), dict):
        raise ValueError(f"{path} sin configuración. Usa una --salida nueva.")
    saved = state["config"]
    keys = config.keys() | saved.keys()
    changed = sorted(k for k in keys if k not in config or k not in saved or config[k] != saved[k])
    if state.get("total") != total:
        changed.append("total")
    if changed:
        raise ValueError(f"{path} incompatible ({', '.join(changed)}). Usa el comando original u otra --salida.")
    return state


def main():
    args = parse_args()
    if args.verificar_hf:
        verify_hf_equivalence()
        return

    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    main_rank = local == 0
    out = args.salida
    total = args.pasos or STAGES[args.etapa]["tokens"] // (BATCH * CTX)

    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl")

    torch.manual_seed(args.semilla)
    torch.set_float32_matmul_precision("high")
    net = GPT(VOCAB, context=CTX, **MODEL).cuda()

    opt, opt_cfg = build_optimizer(
        net,
        args.optimizador,
        lr_2d=args.lr_2d,
        lr_emb=args.lr_emb,
        lr_1d=args.lr_1d,
        wd_2d=args.wd_2d,
        wd_emb=args.wd_emb,
        cautious_wd=_tri_bool(args.cautious_wd),
        split_qkv=_tri_bool(args.split_qkv),
        ortho_mode=args.ortho,
        mars_gamma=args.mars_gamma,
        soap_max_dim=args.soap_max_dim,
        soap_freq=args.soap_freq,
        psgd_mode=args.psgd_mode,
        seed=args.semilla,
    )

    config = run_config(args, world, opt_cfg)
    resume = out / "resume.pt"
    state = load_resume(resume, config, total)

    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local]) if world > 1 else None
    forward = ddp or net
    if not args.no_compile:
        forward = torch.compile(forward)

    rows = load_rows(args.etapa)
    assert len(rows) >= total * BATCH, f"El dataset tiene {len(rows)} filas < {total * BATCH}"

    if main_rank:
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    start, elapsed = 0, 0.0
    if state is not None:
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start, elapsed = state["step"], state["elapsed"]
        del state

    amp_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(args.dtype == "fp16"))
    if args.dtype == "bf16" and torch.cuda.get_device_capability(local)[0] < 8 and main_rank:
        print("AVISO: GPU < Ampere (sm_80) emula BF16 lentamente; usa L4/G4/A100/H100 o --dtype fp16 en pruebas T4.", flush=True)

    qk_ctrl = QKClipController(net, tau=args.qk_tau, clip_weights=args.qk_clip)
    lawa = LAWAWindow(max_snapshots=args.lawa_snapshots) if args.lawa_snapshots > 0 and main_rank else None
    lawa_start = max(total - args.lawa_snapshots * args.lawa_every, 0)

    cuts = {total: 100} if args.solo_ultimo_ck else {round(total * f): round(f * 100) for f in CHECKPOINTS}
    log_path = out / "log.jsonl" if main_rank else Path(os.devnull)
    log = open(log_path, "a", encoding="utf-8")
    t0 = mark = time.time()
    window = torch.zeros((), device="cuda")
    steps_in_window = 0
    last_max_attn_logit = 0.0
    total_qk_clips = 0

    for step in range(start, total):
        batch = torch.from_numpy(rows[step * BATCH : (step + 1) * BATCH].astype(np.int64))
        mult = lr_multiplier(
            step,
            total,
            schedule=args.calendario,
            warmup_frac=args.warmup,
            floor=args.floor,
            decay_frac=args.decay_frac,
        )
        opt.set_lr_multiplier(mult)
        if args.momentum_warmup > 0 and args.optimizador in ("muon", "normuon", "normuon_plus", "mars_normuon"):
            opt.set_momentum_2d(momentum_at(step, total, warmup_steps=args.momentum_warmup))

        opt.zero_grad(set_to_none=True)
        chunks = batch[local::world].split(args.microbatch)
        for i, chunk in enumerate(chunks):
            chunk = chunk.cuda(non_blocking=True)
            sync = ddp.no_sync() if ddp is not None and i < len(chunks) - 1 else contextlib.nullcontext()
            with sync:
                with torch.autocast("cuda", dtype=amp_dtype):
                    logits = forward(chunk[:, :-1])
                    logits_f32 = logits.float().flatten(0, 1)
                    ce_loss = F.cross_entropy(logits_f32, chunk[:, 1:].flatten())
                    total_loss = ce_loss + compute_z_loss(logits_f32, args.z_loss)
                scaled_loss = total_loss * len(chunk) / len(batch) * world
                if scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
            window += ce_loss.detach() * len(chunk) / len(batch)

        if scaler.is_enabled():
            if opt.opt_2d is not None:
                scaler.unscale_(opt.opt_2d)
            scaler.unscale_(opt.opt_aux)

        # Recorte de gradiente desacoplado entre matrices 2D y grupo auxiliar (emb + 1D)
        grad_norm_2d = 0.0
        if opt.params_2d:
            if args.clip_2d > 0.0:
                grad_norm_2d = float(torch.nn.utils.clip_grad_norm_(opt.params_2d, args.clip_2d))
            else:
                grad_norm_2d = float(torch.nn.utils.clip_grad_norm_(opt.params_2d, float("inf")))
        if args.clip_aux > 0.0:
            grad_norm_aux = float(torch.nn.utils.clip_grad_norm_(opt.params_aux, args.clip_aux))
        else:
            grad_norm_aux = float(torch.nn.utils.clip_grad_norm_(opt.params_aux, float("inf")))

        if scaler.is_enabled():
            if opt.opt_2d is not None:
                scaler.step(opt.opt_2d)
            scaler.step(opt.opt_aux)
            scaler.update()
        else:
            opt.step()

        done = step + 1
        steps_in_window += 1

        # Sonda ligera de atención fuera de torch.compile (diagnóstico o QK-Clip)
        if args.qk_probe_every > 0 and (done % args.qk_probe_every == 0 or done == total):
            probe_x = chunks[-1][: min(4, len(chunks[-1])), :-1].cuda(non_blocking=True)
            last_max_attn_logit, n_clipped = qk_ctrl.probe_and_clip(probe_x, world_size=world)
            total_qk_clips += n_clipped

        if lawa is not None and done >= lawa_start and (done % args.lawa_every == 0 or done == total):
            lawa.record(net)

        if done % args.log_every == 0 or done == total:
            mean = window.clone()
            if world > 1:
                dist.all_reduce(mean)
            mean = mean.item() / steps_in_window
            if not math.isfinite(mean):
                raise RuntimeError(f"pérdida no finita en el paso {done}")
            tps = steps_in_window * BATCH * CTX / max(time.time() - mark, 1e-6)
            lr_2d_now = opt.opt_2d.param_groups[0]["lr"] if opt.opt_2d is not None else opt.opt_aux.param_groups[0]["lr"]
            lr_aux_now = opt.opt_aux.param_groups[0]["lr"]
            line = {
                "paso": done,
                "tokens": done * BATCH * CTX,
                "perdida": round(mean, 4),
                "lr_2d": round(lr_2d_now, 7),
                "lr_aux": round(lr_aux_now, 7),
                "tokens_por_s": round(tps),
                "grad_norm_2d": round(grad_norm_2d, 3),
                "grad_norm_aux": round(grad_norm_aux, 3),
                "upd_ratio_2d": round(opt.last_upd_ratio_2d, 5),
                "max_attn_cs": round(last_max_attn_logit, 2),
                "qk_clips": total_qk_clips,
            }
            if main_rank:
                print(json.dumps(line), file=log, flush=True)
                print(line, flush=True)
            window, steps_in_window, mark = torch.zeros((), device="cuda"), 0, time.time()

        if done in cuts and main_rank:
            save_hf(net, out / f"ck_{cuts[done]:03d}")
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
            print("checkpoint", done * BATCH * CTX, flush=True)

    if lawa is not None and len(lawa.snapshots) >= 2 and main_rank:
        save_hf(lawa.averaged_state_dict(), out / "ck_100_lawa")
        print(f"checkpoint LAWA ({len(lawa.snapshots)} snapshots) guardado en ck_100_lawa", flush=True)

    if main_rank:
        seconds = elapsed + time.time() - t0
        tokens, params = total * BATCH * CTX, n_params(net)
        summary = {
            "experimento": "exp02_optimizadores",
            "etapa": args.etapa,
            "variante": args.variante,
            "optimizador": args.optimizador,
            "calendario": args.calendario,
            "opt_cfg": config["opt_cfg"],
            "parcial": args.pasos is not None,
            "semilla": args.semilla,
            "parametros": params,
            "tokens": tokens,
            "flops_6nd": 6 * params * tokens,
            "gpus": world,
            "gpu": torch.cuda.get_device_name(),
            "segundos": round(seconds),
            "horas_gpu": round(seconds * world / 3600, 2),
            "tokens_por_s": round(tokens / max(seconds, 1e-6)),
            "vram_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "max_attn_cs_final": round(last_max_attn_logit, 2),
            "total_qk_clips": total_qk_clips,
            "dataset": DATASET,
            "revision": REVISION,
            "torch": torch.__version__,
        }
        (out / "resumen.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(summary, flush=True)
    log.close()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
