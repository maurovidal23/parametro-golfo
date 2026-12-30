#!/usr/bin/env python3
"""Automatización en Colab GPU para ablaciones y runs completos de Ternarios H1."""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

WEIGHTS = {"es": 0.40, "ca": 0.20, "gl": 0.20, "eu": 0.20}
DENSE_REFS = {
    "ck_010": {"tokens": "50 M", "adamw": 1.8543, "soap": 1.5025, "normuon": 1.7510},
    "ck_025": {"tokens": "125 M", "adamw": 1.4128, "soap": 1.3077, "normuon": 1.3499},
    "ck_050": {"tokens": "250 M", "adamw": 1.2650, "soap": 1.2187, "normuon": 1.2174},
    "ck_075": {"tokens": "375 M", "adamw": 1.1976, "soap": 1.1404, "normuon": 1.1573},
    "ck_100": {"tokens": "500 M", "adamw": 1.1688, "soap": 1.0918, "normuon": 1.1089},
}


def run(cmd: str, cwd: str | None = None) -> None:
    print(f"\n>>> {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=cwd)


def parse_eval_json(eval_dir: pathlib.Path) -> dict:
    files = sorted(eval_dir.rglob("results_*.json"))
    if not files:
        raise FileNotFoundError(f"No results_*.json en {eval_dir}")
    data = json.loads(files[-1].read_text(encoding="utf-8"))
    results = data["results"]
    langs = {}
    for lang in ("es", "ca", "gl", "eu"):
        task = results.get(f"spanislm_bpb_{lang}") or results[f"spanislm_bpb_heldout_{lang}"]
        val = task.get("bits_per_byte,none", task.get("bits_per_byte"))
        langs[lang] = float(val)
    ponderado = sum(WEIGHTS[k] * langs[k] for k in WEIGHTS)
    return {**langs, "ponderado": ponderado, "json_file": str(files[-1].relative_to(eval_dir))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimizador", required=True)
    ap.add_argument("--calendario", default="cosine")
    ap.add_argument("--variante", required=True)
    ap.add_argument("--microbatch", type=int, default=16)
    ap.add_argument("--pasos", type=int, default=None)
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--repo-dir", default="/content/parametro-golfo")
    args = ap.parse_args()

    repo = pathlib.Path(args.repo_dir)
    out_dir = repo / "resultados" / "exp_ternarios_h1" / "minigolfo" / args.variante
    eval_root = repo / "resultados" / "exp_ternarios_h1" / "evals" / args.variante
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_root.mkdir(parents=True, exist_ok=True)

    run("nvidia-smi --query-gpu=name,memory.total --format=csv", cwd=str(repo))

    run(
        "python3 -c \"import transformers, importlib.util; "
        "ok_tf = int(transformers.__version__.split('.')[0]) == 4; "
        "ok_lm = importlib.util.find_spec('lm_eval') is not None; "
        "print('deps_ok:', ok_tf, ok_lm); "
        "raise SystemExit(0 if (ok_tf and ok_lm) else 1)\" "
        "|| pip install -q 'lm_eval[hf]==0.4.13' 'transformers>=4.57,<5' 'datasets<4.5'",
        cwd=str(repo),
    )

    run("python3 tokenizer/spanislm-16k-baseline/verify.py", cwd=str(repo))
    run("python3 evals/bpb_heldout/tools/verify_bpb_heldout.py", cwd=str(repo))
    run("python3 experimentos/exp_ternarios_h1/train.py --verificar-hf", cwd=str(repo))

    pasos_flag = f"--pasos {args.pasos}" if args.pasos is not None else ""
    train_cmd = (
        f"python3 experimentos/exp_ternarios_h1/train.py "
        f"--etapa minigolfo --optimizador {args.optimizador} --calendario {args.calendario} "
        f"--variante {args.variante} --microbatch {args.microbatch} {pasos_flag} "
        f"--salida {out_dir} {args.extra_args}"
    ).strip()
    run(train_cmd, cwd=str(repo))

    bpb_report = {}
    if not args.no_eval:
        ck_names = (f"ck_p{args.pasos}",) if args.pasos is not None else ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100")
        for ck in ck_names:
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
            entry = dict(metrics)
            if ck in DENSE_REFS:
                ref = DENSE_REFS[ck]
                entry["tokens"] = ref["tokens"]
                entry["delta_vs_dense_adamw"] = round(metrics["ponderado"] - ref["adamw"], 5)
                entry["delta_vs_dense_soap"] = round(metrics["ponderado"] - ref["soap"], 5)
                entry["delta_vs_dense_normuon"] = round(metrics["ponderado"] - ref["normuon"], 5)
            bpb_report[ck] = entry

        (out_dir / "bpb_report.json").write_text(json.dumps(bpb_report, indent=2) + "\n", encoding="utf-8")
        print("\n=== TABLA BPB v1.2 (Ternarios H1) ===", flush=True)
        for ck, m in bpb_report.items():
            print(
                f"{ck} | ES={m['es']:.4f} CA={m['ca']:.4f} GL={m['gl']:.4f} EU={m['eu']:.4f} "
                f"| Pond={m['ponderado']:.4f}",
                flush=True,
            )

    bundles_dir = repo / "resultados" / "exp_ternarios_h1" / "bundles"
    bundles_dir.mkdir(parents=True, exist_ok=True)
    bundle = bundles_dir / f"resultados_h1_{args.variante}.tar.gz"
    files_to_tar = [
        f"resultados/exp_ternarios_h1/minigolfo/{args.variante}/resumen.json",
        f"resultados/exp_ternarios_h1/minigolfo/{args.variante}/config.json",
        f"resultados/exp_ternarios_h1/minigolfo/{args.variante}/log.jsonl",
    ]
    if (out_dir / "bpb_report.json").exists():
        files_to_tar.append(f"resultados/exp_ternarios_h1/minigolfo/{args.variante}/bpb_report.json")
        files_to_tar.append(f"resultados/exp_ternarios_h1/evals/{args.variante}")
    run(f"tar -czf {bundle} -C {repo} " + " ".join(files_to_tar), cwd=str(repo))
    print(f"BUNDLE_READY: {bundle}", flush=True)


if __name__ == "__main__":
    main()
