#!/usr/bin/env python3
"""Ejecuta un experimento completo de Minigolfo EXP-02 + evaluación oficial BPB v1.2 en Colab.

Diseñado para correr dentro de la VM de Colab (tras subir el tarball del repo) y dejar
todos los resultados ligeros (resumen.json, config.json, log.jsonl, bpb_minigolfo.json y
JSONs de lm_eval) empaquetados en `/content/resultados_<variante>.tar.gz` listos para descargar.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys

BASELINES = {
    "ck_010": {"tokens": "50 M", "baseline": 1.8543, "muon": 1.7582, "normuon": 1.7510},
    "ck_025": {"tokens": "125 M", "baseline": 1.4128, "muon": 1.3509, "normuon": 1.3499},
    "ck_050": {"tokens": "250 M", "baseline": 1.2650, "muon": 1.2253, "normuon": 1.2174},
    "ck_075": {"tokens": "375 M", "baseline": 1.1976, "muon": 1.1653, "normuon": 1.1573},
    "ck_100": {"tokens": "500 M", "baseline": 1.1688, "muon": 1.1389, "normuon": 1.1317},
}
WEIGHTS = {"es": 0.4, "ca": 0.2, "gl": 0.2, "eu": 0.2}


def run(cmd: str, cwd: str = "/content/parametro-golfo") -> None:
    print(f"\n>>> {cmd}", flush=True)
    p = subprocess.Popen(
        cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise SystemExit(rc)


def parse_eval_json(eval_dir: pathlib.Path) -> dict:
    files = sorted(eval_dir.rglob("results_*.json"))
    if not files:
        raise FileNotFoundError(f"No se encontró results_*.json en {eval_dir}")
    data = json.loads(files[-1].read_text(encoding="utf-8"))
    results = data["results"]
    langs = {}
    for lang in ("es", "ca", "gl", "eu"):
        key = f"spanislm_bpb_heldout_{lang}"
        task = results[key]
        val = task.get("bits_per_byte,none", task.get("bits_per_byte"))
        langs[lang] = float(val)
    ponderado = sum(WEIGHTS[k] * langs[k] for k in WEIGHTS)
    return {**langs, "ponderado": ponderado, "json_file": str(files[-1].relative_to(eval_dir))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimizador", required=True)
    ap.add_argument("--calendario", default="cosine")
    ap.add_argument("--variante", required=True)
    ap.add_argument("--microbatch", type=int, default=16)
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--repo-dir", default="/content/parametro-golfo")
    args = ap.parse_args()

    repo = pathlib.Path(args.repo_dir)
    out_dir = repo / "resultados" / "exp02" / "minigolfo" / args.variante
    eval_root = repo / "resultados" / "exp02" / "evals" / args.variante
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_root.mkdir(parents=True, exist_ok=True)

    run("nvidia-smi --query-gpu=name,memory.total --format=csv", cwd=str(repo))

    # 1. Asegura versiones compatibles de transformers/datasets/lm_eval (AGENTS.md)
    run(
        "python3 -c \"import transformers, importlib.util; "
        "ok_tf = int(transformers.__version__.split('.')[0]) == 4; "
        "ok_lm = importlib.util.find_spec('lm_eval') is not None; "
        "print('deps_ok:', ok_tf, ok_lm); "
        "raise SystemExit(0 if (ok_tf and ok_lm) else 1)\" "
        "|| pip install -q 'lm_eval[hf]==0.4.13' 'transformers>=4.57,<5' 'datasets<4.5'",
        cwd=str(repo),
    )

    # 2. Verificaciones rápidas obligatorias
    run("python3 tokenizer/spanislm-16k-baseline/verify.py", cwd=str(repo))
    run("python3 evals/bpb_heldout/tools/verify_bpb_heldout.py", cwd=str(repo))
    run("python3 experimentos/exp02_optimizadores/train.py --verificar-hf", cwd=str(repo))

    # 3. Entrenamiento completo Minigolfo (500 M tokens, 3.906 pasos, BF16 + torch.compile)
    train_cmd = (
        f"python3 experimentos/exp02_optimizadores/train.py "
        f"--etapa minigolfo --optimizador {args.optimizador} --calendario {args.calendario} "
        f"--variante {args.variante} --microbatch {args.microbatch} "
        f"--salida {out_dir} {args.extra_args}"
    ).strip()
    run(train_cmd, cwd=str(repo))

    # 4. Evaluación oficial BPB v1.2 sobre los 5 checkpoints (prefix_token_id=1)
    bpb_report = {}
    for ck in ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100"):
        ck_path = out_dir / ck
        if not ck_path.exists():
            continue
        ck_eval = eval_root / ck
        run(
            f"lm_eval --model hf --model_args pretrained={ck_path},prefix_token_id=1 "
            f"--tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks "
            f"--batch_size auto --output_path {ck_eval}",
            cwd=str(repo),
        )
        run(f"python3 evals/bpb_heldout/tools/bpb_ponderado.py {ck_eval}", cwd=str(repo))
        metrics = parse_eval_json(ck_eval)
        ref = BASELINES[ck]
        bpb_report[ck] = {
            "tokens": ref["tokens"],
            "es": metrics["es"],
            "ca": metrics["ca"],
            "gl": metrics["gl"],
            "eu": metrics["eu"],
            "ponderado": metrics["ponderado"],
            "baseline_adamw": ref["baseline"],
            "ref_muon": ref["muon"],
            "ref_normuon": ref["normuon"],
            "delta_vs_adamw": metrics["ponderado"] - ref["baseline"],
            "delta_vs_normuon": metrics["ponderado"] - ref["normuon"],
        }

    (out_dir / "bpb_minigolfo.json").write_text(json.dumps(bpb_report, indent=2) + "\n", encoding="utf-8")
    print("\n=== TABLA FINAL BPB v1.2 ===", flush=True)
    for ck, m in bpb_report.items():
        print(
            f"{ck} ({m['tokens']:>5s}) | ES={m['es']:.4f} CA={m['ca']:.4f} GL={m['gl']:.4f} EU={m['eu']:.4f} "
            f"| Pond={m['ponderado']:.4f} (vs AdamW {m['delta_vs_adamw']:+.4f}, vs NorMuon {m['delta_vs_normuon']:+.4f})",
            flush=True,
        )

    # 5. Empaqueta solo artefactos ligeros (sin pesos de checkpoints ni resume.pt)
    bundle = f"/content/resultados_{args.variante}.tar.gz"
    run(
        f"tar -czf {bundle} "
        f"-C {repo} "
        f"resultados/exp02/minigolfo/{args.variante}/resumen.json "
        f"resultados/exp02/minigolfo/{args.variante}/config.json "
        f"resultados/exp02/minigolfo/{args.variante}/log.jsonl "
        f"resultados/exp02/minigolfo/{args.variante}/bpb_minigolfo.json "
        f"resultados/exp02/evals/{args.variante}",
        cwd="/content",
    )
    print(f"BUNDLE_READY: {bundle}", flush=True)


if __name__ == "__main__":
    main()
