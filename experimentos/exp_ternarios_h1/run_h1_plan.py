#!/usr/bin/env python3
"""Orquestador escalonado y reanudable del plan experimental Ternarios H1.

Ejecuta secuencialmente las Etapas 1 -> 2 -> 3 (y opcionalmente Etapa 4 completa de 500 M
tokens) guardando resultados, telemetría y evaluaciones oficiales `lm_eval` (`prefix_token_id=1`).
Si un run ya tiene `bpb_report.json` y `resumen.json`, lo salta automáticamente para permitir
reanudación limpia en Colab / RunPod.

Modos:
  --modo expres   : Etapa 1 (3x400p) + Etapa 2 duelo (3x400p + wsd) + Etapa 3 (4x800p) [~4,5 h en L4]
  --modo completo : Etapa 1 (3x400p) + Etapa 2 (5x400p + 4x800p) + Etapa 3 (5x1200p)  [~9 h en L4]
  --modo full     : Ejecuta solo la Etapa 4 (500 M tokens) usando el ganador detectado en el índice
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
COLAB_RUNNER = ROOT / "experimentos" / "exp_ternarios_h1" / "colab_run_h1.py"


def run_experiment(
    *,
    variante: str,
    optimizador: str,
    calendario: str,
    pasos: int | None,
    microbatch: int,
    extra_args: str,
    repo_dir: pathlib.Path,
    backup_dir: pathlib.Path | None = None,
) -> dict:
    out_dir = repo_dir / "resultados" / "exp_ternarios_h1" / "minigolfo" / variante
    bpb_file = out_dir / "bpb_report.json"
    resumen_file = out_dir / "resumen.json"

    if bpb_file.exists() and resumen_file.exists():
        print(f"\n[SKIP] {variante} ya completado en {out_dir}", flush=True)
    else:
        cmd = [
            sys.executable,
            str(COLAB_RUNNER),
            "--optimizador",
            optimizador,
            "--calendario",
            calendario,
            "--variante",
            variante,
            "--microbatch",
            str(microbatch),
            "--repo-dir",
            str(repo_dir),
        ]
        if pasos is not None:
            cmd.extend(["--pasos", str(pasos)])
        if extra_args.strip():
            cmd.extend(["--extra-args", extra_args.strip()])
        print(f"\n================ LAUNCH {variante} ================", flush=True)
        subprocess.run(cmd, check=True, cwd=str(repo_dir))

        if backup_dir is not None:
            backup_dir.mkdir(parents=True, exist_ok=True)
            bundle = repo_dir / "resultados" / "exp_ternarios_h1" / "bundles" / f"resultados_h1_{variante}.tar.gz"
            if bundle.exists() and bundle.resolve() != (backup_dir / bundle.name).resolve():
                shutil.copy2(bundle, backup_dir / bundle.name)

        # Limpia pesos pesados de ablaciones parciales ya evaluadas (conserva JSON/logs/evals)
        if pasos is not None and bpb_file.exists():
            res_pt = out_dir / "resume.pt"
            if res_pt.exists():
                res_pt.unlink()
            for ck_dir in out_dir.glob("ck_p*"):
                if ck_dir.is_dir():
                    shutil.rmtree(ck_dir, ignore_errors=True)

    bpb_data = json.loads(bpb_file.read_text(encoding="utf-8"))
    resumen = json.loads(resumen_file.read_text(encoding="utf-8"))
    last_ck = sorted(bpb_data.keys())[-1]
    last_bpb = bpb_data[last_ck]["ponderado"]

    # Lee última línea de log.jsonl para telemetría final
    log_path = out_dir / "log.jsonl"
    last_log = {}
    if log_path.exists():
        lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            last_log = json.loads(lines[-1])

    record = {
        "variante": variante,
        "optimizador": optimizador,
        "calendario": calendario,
        "pasos": pasos or 3906,
        "extra_args": extra_args,
        "checkpoint": last_ck,
        "bpb_ponderado": round(float(last_bpb), 5),
        "bpb_detalle": bpb_data[last_ck],
        "perdida_final": last_log.get("perdida"),
        "flip_rate_step": last_log.get("flip_rate_step"),
        "flip_rate_window": last_log.get("flip_rate_window"),
        "deadzone_frac": last_log.get("deadzone_frac"),
        "boundary_mass": last_log.get("boundary_mass"),
        "step_snr": last_log.get("step_snr"),
        "horas_gpu": resumen.get("horas_gpu"),
        "tokens_por_s": resumen.get("tokens_por_s"),
        "vram_max_gb": resumen.get("vram_max_gb"),
    }
    print(
        f"[DONE] {variante} | BPB={record['bpb_ponderado']:.4f} | "
        f"loss={record['perdida_final']} | flip1={record['flip_rate_step']} | "
        f"dead0={record['deadzone_frac']} | bound={record['boundary_mass']}",
        flush=True,
    )
    return record


def save_summary(summary_path: pathlib.Path, state: dict, backup_dir: pathlib.Path | None = None) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    if backup_dir is not None:
        backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(summary_path, backup_dir / summary_path.name)


def pick_best(records: list[dict]) -> dict:
    return min(records, key=lambda r: r["bpb_ponderado"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Orquestador escalonado Ternarios H1")
    ap.add_argument("--modo", choices=("expres", "completo", "full"), default="expres")
    ap.add_argument("--microbatch", type=int, default=16)
    ap.add_argument("--include-full", action="store_true", help="encadena Etapa 4 (500 M) tras Etapa 3")
    ap.add_argument("--include-full-t0", action="store_true", help="corre también FULL-T0 (AdamW 500 M)")
    ap.add_argument("--repo-dir", type=pathlib.Path, default=ROOT)
    ap.add_argument("--backup-dir", type=pathlib.Path, default=None, help="p.ej. /content/drive/MyDrive/parametro-golfo-h1")
    args = ap.parse_args()

    repo = args.repo_dir.resolve()
    summary_path = repo / "resultados" / "exp_ternarios_h1" / "plan_h1_summary.json"
    state = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {"etapas": {}}

    if args.modo in ("expres", "completo"):
        # =====================================================================
        # ETAPA 1: Referencia limpia T0 (AdamW + STE, calibración LR en 400p)
        # =====================================================================
        e1_records = []
        for tag, lr in (("lr6e4", "6e-4"), ("lr15e4", "1.5e-3"), ("lr3e3", "3e-3")):
            rec = run_experiment(
                variante=f"e1-t0-adamw-{tag}",
                optimizador="adamw",
                calendario="cosine",
                pasos=400,
                microbatch=args.microbatch,
                extra_args=f"--lr-2d {lr}",
                repo_dir=repo,
                backup_dir=args.backup_dir,
            )
            rec["lr_2d"] = lr
            e1_records.append(rec)
        best_adamw = pick_best(e1_records)
        state["etapas"]["etapa1_t0_adamw"] = {"runs": e1_records, "ganador": best_adamw}
        save_summary(summary_path, state, args.backup_dir)

        # =====================================================================
        # ETAPA 2: Ablación de optimizadores (AdamW vs SOAP Full vs NorMuon++)
        # =====================================================================
        e2_lr_steps = 400
        soap_lrs = (("lr1e3", "1e-3"), ("lr2e3", "2e-3"), ("lr4e3", "4e-3"))
        muon_lrs = (("lr1e2", "1e-2"), ("lr2e2", "2e-2"))

        e2_soap_runs = []
        for tag, lr in soap_lrs:
            rec = run_experiment(
                variante=f"e2-soap-{tag}-p{e2_lr_steps}",
                optimizador="soap",
                calendario="cosine",
                pasos=e2_lr_steps,
                microbatch=args.microbatch,
                extra_args=f"--lr-2d {lr} --soap-max-dim 4096",
                repo_dir=repo,
                backup_dir=args.backup_dir,
            )
            rec["lr_2d"] = lr
            e2_soap_runs.append(rec)
        best_soap = pick_best(e2_soap_runs)

        e2_muon_runs = []
        for tag, lr in muon_lrs:
            rec = run_experiment(
                variante=f"e2-normuon-{tag}-p{e2_lr_steps}",
                optimizador="normuon_plus",
                calendario="cosine",
                pasos=e2_lr_steps,
                microbatch=args.microbatch,
                extra_args=f"--lr-2d {lr}",
                repo_dir=repo,
                backup_dir=args.backup_dir,
            )
            rec["lr_2d"] = lr
            e2_muon_runs.append(rec)
        best_muon = pick_best(e2_muon_runs)

        duel_candidates = [best_adamw, best_soap, best_muon]
        if args.modo == "completo":
            # Duelo limpio a 800 pasos (~102 M tokens)
            duel_800 = []
            for label, opt_name, lr, extra in (
                ("adamw", "adamw", best_adamw["lr_2d"], ""),
                ("soap", "soap", best_soap["lr_2d"], "--soap-max-dim 4096"),
                ("normuon", "normuon_plus", best_muon["lr_2d"], ""),
            ):
                rec = run_experiment(
                    variante=f"e2-duelo-{label}-p800",
                    optimizador=opt_name,
                    calendario="cosine",
                    pasos=800,
                    microbatch=args.microbatch,
                    extra_args=f"--lr-2d {lr} {extra}".strip(),
                    repo_dir=repo,
                    backup_dir=args.backup_dir,
                )
                rec["lr_2d"] = lr
                duel_800.append(rec)
            best_opt_rec = pick_best(duel_800)
            wsd_steps = 800
        else:
            best_opt_rec = pick_best(duel_candidates)
            duel_800 = duel_candidates
            wsd_steps = 400

        # Compara cosine vs wsd_1sqrt sobre el optimizador ganador
        opt_extra_base = "--soap-max-dim 4096" if best_opt_rec["optimizador"] == "soap" else ""
        wsd_rec = run_experiment(
            variante=f"e2-{best_opt_rec['optimizador']}-wsd-p{wsd_steps}",
            optimizador=best_opt_rec["optimizador"],
            calendario="wsd_1sqrt",
            pasos=wsd_steps,
            microbatch=args.microbatch,
            extra_args=f"--lr-2d {best_opt_rec['lr_2d']} {opt_extra_base}".strip(),
            repo_dir=repo,
            backup_dir=args.backup_dir,
        )
        wsd_rec["lr_2d"] = best_opt_rec["lr_2d"]
        best_opt_sched = pick_best([best_opt_rec, wsd_rec])

        state["etapas"]["etapa2_optimizadores"] = {
            "soap_calibracion": e2_soap_runs,
            "muon_calibracion": e2_muon_runs,
            "duelo": duel_800,
            "wsd_test": wsd_rec,
            "ganador": best_opt_sched,
        }
        save_summary(summary_path, state, args.backup_dir)

        # =====================================================================
        # ETAPA 3: Ablación incremental de receta ternaria (wd=0, QAPT, Tequila)
        # =====================================================================
        e3_steps = 1200 if args.modo == "completo" else 800
        win_opt = best_opt_sched["optimizador"]
        win_cal = best_opt_sched["calendario"]
        win_lr = best_opt_sched["lr_2d"]
        base_extra = f"--lr-2d {win_lr} {opt_extra_base}".strip()

        r0 = run_experiment(
            variante=f"e3-r0-base-p{e3_steps}",
            optimizador=win_opt,
            calendario=win_cal,
            pasos=e3_steps,
            microbatch=args.microbatch,
            extra_args=base_extra,
            repo_dir=repo,
            backup_dir=args.backup_dir,
        )
        r1 = run_experiment(
            variante=f"e3-r1-wd0cool-p{e3_steps}",
            optimizador=win_opt,
            calendario=win_cal,
            pasos=e3_steps,
            microbatch=args.microbatch,
            extra_args=f"{base_extra} --wd-cooldown-zero",
            repo_dir=repo,
            backup_dir=args.backup_dir,
        )
        best_r1 = pick_best([r0, r1])
        r1_flags = "--wd-cooldown-zero" if best_r1["variante"] == r1["variante"] else ""

        r2 = run_experiment(
            variante=f"e3-r2-qapt20-p{e3_steps}",
            optimizador=win_opt,
            calendario=win_cal,
            pasos=e3_steps,
            microbatch=args.microbatch,
            extra_args=f"{base_extra} {r1_flags} --qapt --qapt-start 0.20 --qapt-ramp 0.04".strip(),
            repo_dir=repo,
            backup_dir=args.backup_dir,
        )
        best_r2 = pick_best([best_r1, r2])
        r2_flags = f"{r1_flags} --qapt --qapt-start 0.20 --qapt-ramp 0.04".strip() if best_r2["variante"] == r2["variante"] else r1_flags

        r3a = run_experiment(
            variante=f"e3-r3a-teq1e3-p{e3_steps}",
            optimizador=win_opt,
            calendario=win_cal,
            pasos=e3_steps,
            microbatch=args.microbatch,
            extra_args=f"{base_extra} {r2_flags} --tequila-lambda 1e-3".strip(),
            repo_dir=repo,
            backup_dir=args.backup_dir,
        )
        r3b = run_experiment(
            variante=f"e3-r3b-teq1e2-p{e3_steps}",
            optimizador=win_opt,
            calendario=win_cal,
            pasos=e3_steps,
            microbatch=args.microbatch,
            extra_args=f"{base_extra} {r2_flags} --tequila-lambda 1e-2".strip(),
            repo_dir=repo,
            backup_dir=args.backup_dir,
        )
        best_e3 = pick_best([best_r2, r3a, r3b])
        state["etapas"]["etapa3_receta"] = {
            "runs": [r0, r1, r2, r3a, r3b],
            "ganador": best_e3,
        }
        save_summary(summary_path, state, args.backup_dir)

    # =========================================================================
    # ETAPA 4 (opcional o --modo full): Run completo MiniGolfo (500 M tokens)
    # =========================================================================
    if args.include_full or args.modo == "full":
        if "etapa3_receta" not in state.get("etapas", {}):
            raise RuntimeError("No hay ganador de Etapa 3 en plan_h1_summary.json.")
        win = state["etapas"]["etapa3_receta"]["ganador"]
        full_h1 = run_experiment(
            variante="e4-full-h1-ganador-s101",
            optimizador=win["optimizador"],
            calendario=win["calendario"],
            pasos=None,
            microbatch=args.microbatch,
            extra_args=win["extra_args"],
            repo_dir=repo,
            backup_dir=args.backup_dir,
        )
        full_runs = [full_h1]

        if args.include_full_t0 and "etapa1_t0_adamw" in state["etapas"]:
            adamw_win = state["etapas"]["etapa1_t0_adamw"]["ganador"]
            full_t0 = run_experiment(
                variante="e4-full-t0-adamw-s101",
                optimizador="adamw",
                calendario="cosine",
                pasos=None,
                microbatch=args.microbatch,
                extra_args=f"--lr-2d {adamw_win['lr_2d']}",
                repo_dir=repo,
                backup_dir=args.backup_dir,
            )
            full_runs.append(full_t0)

        state["etapas"]["etapa4_full_500m"] = {"runs": full_runs}
        save_summary(summary_path, state, args.backup_dir)

    print("\n================ RESUMEN FINAL PLAN H1 ================", flush=True)
    print(json.dumps(state, indent=2), flush=True)


if __name__ == "__main__":
    main()
