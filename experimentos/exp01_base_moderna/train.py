#!/usr/bin/env python3
"""Entrena EXP-01 (base moderna densa: RMSNorm, GQA 12/4, QK-Norm, SwiGLU) con el dataset común.

Desde la raíz del repositorio:
  torchrun --nproc_per_node=1 experimentos/exp01_base_moderna/train.py                 # minigolfo
  torchrun --nproc_per_node=1 experimentos/exp01_base_moderna/train.py --etapa golfo
  python experimentos/exp01_base_moderna/train.py --verificar-hf                       # test rápido de exportación

Exporta cada checkpoint a Qwen3ForCausalLM de Hugging Face (nativo en transformers>=4.57,<5,
sin código custom) para evaluarlo directamente con lm-eval.
"""
import argparse
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import ModernGPT, breakdown, n_params

ROOT = Path(__file__).resolve().parent.parent.parent
DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
STAGES = {"minigolfo": {"tokens": 500_000_000, "ficheros": 1}, "golfo": {"tokens": 2_000_000_000, "ficheros": 4}}
MODEL = {"layers": 12, "width": 768, "heads": 12, "kv_heads": 4, "mlp": 2368, "eps": 1e-6}
VOCAB, CTX, BATCH, SEED = 16384, 1000, 128, 101
LR, BETAS, WEIGHT_DECAY, CLIP, WARMUP, FLOOR = 6e-4, (0.9, 0.95), 0.1, 1.0, 0.02, 0.1
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)


def load_rows(stage):
    """Bloques de 1.001 tokens en el orden de entrenamiento."""
    parts = []
    for i in range(STAGES[stage]["ficheros"]):
        path = hf_hub_download(DATASET, f"data/train-{i:05d}-of-00004.parquet", repo_type="dataset", revision=REVISION)
        col = pq.read_table(path, columns=["tokens"]).column("tokens").combine_chunks()
        parts.append(col.flatten().to_numpy().reshape(-1, CTX + 1))
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def lr_at(step, total):
    warm = max(int(total * WARMUP), 1)
    if step < warm:
        return LR * (step + 1) / warm
    t = (step - warm) / max(total - warm - 1, 1)
    return LR * (FLOOR + (1 - FLOOR) * 0.5 * (1 + math.cos(math.pi * min(t, 1))))


def to_hf_model(net):
    """Convierte ModernGPT a Qwen3ForCausalLM de Hugging Face (equivalencia exacta)."""
    layers, width, heads, kv_heads = MODEL["layers"], MODEL["width"], MODEL["heads"], MODEL["kv_heads"]
    cfg = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=width,
        intermediate_size=MODEL["mlp"],
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=width // heads,
        hidden_act="silu",
        max_position_embeddings=CTX,
        rms_norm_eps=MODEL["eps"],
        rope_theta=10000.0,
        attention_bias=False,
        attention_dropout=0.0,
        tie_word_embeddings=True,
        use_sliding_window=False,
        bos_token_id=0,
        eos_token_id=1,
    )
    sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    new = {
        "model.embed_tokens.weight": sd["emb.weight"],
        "model.norm.weight": sd["ln.weight"],
    }
    mapping = [
        ("ln1", "input_layernorm"),
        ("ln2", "post_attention_layernorm"),
        ("q", "self_attn.q_proj"),
        ("k", "self_attn.k_proj"),
        ("v", "self_attn.v_proj"),
        ("proj", "self_attn.o_proj"),
        ("q_norm", "self_attn.q_norm"),
        ("k_norm", "self_attn.k_norm"),
        ("gate", "mlp.gate_proj"),
        ("up", "mlp.up_proj"),
        ("down", "mlp.down_proj"),
    ]
    for i in range(layers):
        a, b = f"blocks.{i}.", f"model.layers.{i}."
        for src, dst in mapping:
            new[f"{b}{dst}.weight"] = sd[f"{a}{src}.weight"]
    hf = Qwen3ForCausalLM(cfg)
    missing, unexpected = hf.load_state_dict(new, strict=False)
    hf.tie_weights()
    assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)
    return hf


def save_hf(net, out):
    """Exporta a Qwen3ForCausalLM de Hugging Face junto con el tokenizador oficial."""
    hf = to_hf_model(net)
    hf.save_pretrained(out)
    tok = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    PreTrainedTokenizerFast(
        tokenizer_file=str(tok),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(out)


@torch.no_grad()
def verify_hf_equivalence():
    """Verifica equivalencia numérica exacta entre ModernGPT y Qwen3ForCausalLM en CPU."""
    torch.manual_seed(SEED)
    net = ModernGPT(VOCAB, context=CTX, **MODEL).eval()
    hf = to_hf_model(net).eval()
    params = n_params(net)
    hf_params = sum(p.numel() for p in hf.parameters())
    tokens_mini = (STAGES["minigolfo"]["tokens"] // (BATCH * CTX)) * BATCH * CTX
    flops_mini = 6 * params * tokens_mini

    x = torch.randint(0, VOCAB, (2, 32))
    y_nat = net(x)
    y_hf = hf(x).logits
    max_diff = (y_nat - y_hf).abs().max().item()

    print(f"Parámetros ModernGPT:        {params:,}")
    print(f"Parámetros Qwen3ForCausalLM: {hf_params:,}")
    print(f"Desglose:                    {breakdown(net)}")
    print(f"FLOPs Minigolfo (6·N·D):     {flops_mini:.4e} (tope 3.0000e+17)")
    print(f"Max abs diff (Modern vs HF): {max_diff:.2e}")
    assert params == hf_params, f"Desajuste de parámetros: {params} vs {hf_params}"
    assert flops_mini <= 3e17, f"Supera presupuesto Minigolfo: {flops_mini:.4e}"
    assert max_diff < 1e-4, f"Desajuste numérico con Qwen3ForCausalLM: {max_diff}"
    print("VERIFICACION OK: ModernGPT == Qwen3ForCausalLM y dentro del presupuesto de FLOPs.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--etapa", choices=list(STAGES), default="minigolfo")
    ap.add_argument("--salida", type=Path, default=ROOT / "resultados" / "exp01_base_moderna")
    ap.add_argument("--microbatch", type=int, default=16, help="bájalo si falta memoria de GPU")
    ap.add_argument("--pasos", type=int, help="prueba corta con este número de pasos")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--verificar-hf", action="store_true", help="comprueba equivalencia con Qwen3 y sale")
    args = ap.parse_args()

    if args.verificar_hf:
        verify_hf_equivalence()
        return

    world, local = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl")
    main_rank = local == 0
    total = args.pasos or STAGES[args.etapa]["tokens"] // (BATCH * CTX)
    rows = load_rows(args.etapa)
    assert len(rows) >= total * BATCH

    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    net = ModernGPT(VOCAB, context=CTX, **MODEL).cuda()
    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local]) if world > 1 else None
    forward = ddp or net
    if not args.no_compile:
        forward = torch.compile(forward)
    decay = [p for p in net.parameters() if p.dim() >= 2]
    rest = [p for p in net.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": rest, "weight_decay": 0.0}],
        lr=LR,
        betas=BETAS,
        fused=True,
    )

    out = args.salida
    if main_rank:
        out.mkdir(parents=True, exist_ok=True)
    start, elapsed, resume = 0, 0.0, out / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        assert state["total"] == total, "el resume.pt es de otra ejecución; usa otra carpeta"
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start, elapsed = state["step"], state["elapsed"]
    cuts = {round(total * f): round(f * 100) for f in CHECKPOINTS}
    log = open(out / "log.jsonl" if main_rank else os.devnull, "a")
    t0 = mark = time.time()
    window, steps_in_window = torch.zeros((), device="cuda"), 0

    for step in range(start, total):
        batch = torch.from_numpy(rows[step * BATCH : (step + 1) * BATCH].astype(np.int64))
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total)
        opt.zero_grad(set_to_none=True)
        chunks = batch[local::world].split(args.microbatch)
        for i, chunk in enumerate(chunks):
            chunk = chunk.cuda(non_blocking=True)
            sync = ddp.no_sync() if ddp is not None and i < len(chunks) - 1 else contextlib.nullcontext()
            with sync:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = forward(chunk[:, :-1])
                    loss = F.cross_entropy(logits.float().flatten(0, 1), chunk[:, 1:].flatten())
                (loss * len(chunk) / len(batch) * world).backward()
            window += loss.detach() * len(chunk) / len(batch)
        torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
        opt.step()

        done, steps_in_window = step + 1, steps_in_window + 1
        if done % 25 == 0 or done == total:
            mean = window.clone()
            if world > 1:
                dist.all_reduce(mean)
            mean = mean.item() / steps_in_window
            if not math.isfinite(mean):
                raise RuntimeError(f"pérdida no finita en el paso {done}")
            tps = steps_in_window * BATCH * CTX / (time.time() - mark)
            line = {
                "paso": done,
                "tokens": done * BATCH * CTX,
                "perdida": round(mean, 4),
                "lr": lr_at(step, total),
                "tokens_por_s": round(tps),
            }
            if main_rank:
                print(json.dumps(line), file=log, flush=True)
                print(line, flush=True)
            window, steps_in_window, mark = torch.zeros((), device="cuda"), 0, time.time()
        if done in cuts and main_rank:
            save_hf(net, out / f"ck_{cuts[done]:03d}")
            tmp_resume = out / "resume.pt.tmp"
            torch.save(
                {
                    "model": net.state_dict(),
                    "opt": opt.state_dict(),
                    "step": done,
                    "total": total,
                    "elapsed": elapsed + time.time() - t0,
                },
                tmp_resume,
            )
            os.replace(tmp_resume, resume)
            print("checkpoint", done * BATCH * CTX, flush=True)

    if main_rank:
        seconds = elapsed + time.time() - t0
        tokens, params = total * BATCH * CTX, n_params(net)
        summary = {
            "experimento": "exp01_base_moderna",
            "arquitectura": "Qwen3ForCausalLM (RMSNorm + GQA 12/4 + QK-Norm + RoPE + SwiGLU)",
            "modelo": MODEL,
            "etapa": args.etapa,
            "parcial": args.pasos is not None,
            "semilla": SEED,
            "parametros": params,
            "tokens": tokens,
            "flops_6nd": 6 * params * tokens,
            "gpus": world,
            "gpu": torch.cuda.get_device_name(),
            "segundos": round(seconds),
            "horas_gpu": round(seconds * world / 3600, 2),
            "tokens_por_s": round(tokens / seconds),
            "vram_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "dataset": DATASET,
            "revision": REVISION,
            "torch": torch.__version__,
        }
        (out / "resumen.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(summary, flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
