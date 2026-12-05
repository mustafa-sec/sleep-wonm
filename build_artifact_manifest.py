#!/usr/bin/env python3
"""
Build or verify the deterministic SHA-256 artifact manifest (`ARTIFACT_MANIFEST.json`)
for all archived JSON experiment outputs under `wonm-v2/results/`.

Usage:
  python3 wonm-v2/build_artifact_manifest.py          # (re)generate ARTIFACT_MANIFEST.json
  python3 wonm-v2/build_artifact_manifest.py --check  # verify live SHA-256 hashes match manifest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Optional


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"
DEFAULT_MANIFEST_PATH = SCRIPT_DIR / "ARTIFACT_MANIFEST.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _infer_model_from_filename(name: str) -> str:
    low = name.lower()
    if "qwen3-30b-a3b" in low:
        return "Qwen/Qwen3-30B-A3B-Instruct-2507"
    if "gemma4-26b-a4b" in low or "gemma-4-26b-a4b" in low:
        return "google/gemma-4-26B-A4B-it"
    if "smollm2-1.7b" in low or "smollm2_1_7b" in low:
        return "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    if "qwen3-4b" in low or "qwen_qwen3-4b" in low or "qwen3_4b" in low:
        return "Qwen/Qwen3-4B"
    return "unknown"


def _infer_seed(data: dict[str, Any], filename: str) -> Optional[int]:
    if "seed" in data and data["seed"] is not None:
        return int(data["seed"])
    cfg = data.get("config")
    if isinstance(cfg, dict) and cfg.get("seed") is not None:
        return int(cfg["seed"])
    m = re.search(r"_s(\d+)\.json$", filename)
    if m:
        return int(m.group(1))
    return None


def _format_lr(val: float) -> str:
    """Format small learning rates concisely (e.g. 0.0003 -> '3e-4')."""
    if val == 0:
        return "0"
    s = f"{val:.6e}"
    mant, exp = s.split("e")
    mant = mant.rstrip("0").rstrip(".")
    exp_i = int(exp)
    if exp_i < 0:
        return f"{mant}e{exp_i}"
    return f"{val:g}"


def _extract_arms(data: dict[str, Any]) -> list[str]:
    if isinstance(data.get("trajectories"), dict):
        return sorted(str(k) for k in data["trajectories"].keys())
    if isinstance(data.get("arms"), dict):
        return sorted(str(k) for k in data["arms"].keys())
    if isinstance(data.get("arms"), list):
        return sorted(str(x) for x in data["arms"])
    wg = data.get("weight_geometry")
    if isinstance(wg, dict) and isinstance(wg.get("arms"), dict):
        return sorted(str(k) for k in wg["arms"].keys())
    runs = data.get("runs")
    if isinstance(runs, list):
        return sorted(str(r.get("name", f"run_{i}")) for i, r in enumerate(runs) if isinstance(r, dict))
    if isinstance(runs, dict):
        return sorted(str(k) for k in runs.keys())
    if "fast_dense_wonm" in data:
        return [k for k in ("dense_wonm", "fast_dense_wonm", "fast_dense_wonm_stream", "fast_dense_wonm_residual_bypass") if k in data]
    return []


def _classify_and_command(filename: str, data: dict[str, Any], model: str, seed: Optional[int], arms: list[str]) -> tuple[str, str]:
    low = filename.lower()
    cfg = data.get("config") if isinstance(data.get("config"), dict) else {}
    seed_eff = seed if seed is not None else 42
    arm_csv = ",".join(arms)

    if low.startswith("fast_kernel_bench"):
        return (
            "pillar1_fast_kernel",
            "python3 wonm-v2/fast_wonm_kernel.py --bench-gpu --out wonm-v2/results/" + filename,
        )

    if "ortho_sleep" in low and not low.startswith("wonm_sleep_moe_v2"):
        n_tot = data.get("n_total", 10000 if "n10000" in low else 5000)
        w = data.get("sleep_every", 500)
        lam_kl = data.get("lambda_kl", 5.0)
        k_bg = data.get("k_bg", 256)
        k_mem = data.get("k_mem_per_cycle", 32)
        k_max = data.get("k_max", 512)
        lam_null = data.get("lambda_null", 0.01)
        traj_cfgs = [
            v.get("config", {})
            for v in (data.get("trajectories") or {}).values()
            if isinstance(v, dict) and isinstance(v.get("config"), dict)
        ]
        tcfg = traj_cfgs[0] if traj_cfgs else cfg
        cmd = (
            f"python3 wonm-v2/ortho_sleep_wonm.py --model {model} --workdir wonm-v2 "
            f"--n-total {n_tot} --sleep-every {w} --k-bg {k_bg} --k-mem-per-cycle {k_mem} "
            f"--k-max {k_max} --lambda-null {lam_null} --lambda-kl {lam_kl}"
        )
        if "tuned" in low:
            slr = data.get("sleep_lr", tcfg.get("sleep_lr"))
            srank = data.get("sleep_rank", tcfg.get("sleep_rank"))
            sepochs = data.get("sleep_epochs", tcfg.get("sleep_epochs"))
            if slr is not None:
                cmd += f" --sleep-lr {_format_lr(float(slr))}"
            if srank is not None:
                cmd += f" --sleep-rank {int(srank)}"
            if sepochs is not None:
                cmd += f" --sleep-epochs {int(sepochs)}"
        cmd += f" --seed {seed_eff}"
        if arm_csv:
            cmd += f" --modes {arm_csv}"
        return ("breakthrough_a_ortho_sleep", cmd)

    if low.startswith("zerobuf_factorial"):
        n_tot = data.get("n_total", cfg.get("n_total", 900))
        w = data.get("sleep_every", cfg.get("sleep_every", 300))
        cmd = (
            f"python3 wonm-v2/zerobuf_factorial_ablation.py --model {model} --workdir wonm-v2 "
            f"--n-total {n_tot} --sleep-every {w} --seed {seed_eff} --out wonm-v2/results/{filename}"
        )
        return ("breakthrough_b_zerobuf_factorial", cmd)

    if low.startswith("zerobuf_"):
        n_tot = data.get("n_total", 600)
        w = data.get("sleep_every", 200)
        gamma = data.get("gamma", 1.2)
        alpha_q = data.get("alpha_q", 0.25)
        n_dreams = data.get("n_dreams", 320)
        lam_kl = data.get("lambda_kl", 5.0)
        k_bg = data.get("k_bg", 256)
        k_mem = data.get("k_mem_per_cycle", 32)
        k_max = data.get("k_max", 512)
        lam_null = data.get("lambda_null", 0.01)
        q_wake_steps = data.get("q_wake_steps")
        cmd = (
            f"python3 wonm-v2/zerobuf_sleep_wonm.py --model {model} --workdir wonm-v2 "
            f"--n-total {n_tot} --sleep-every {w} --gamma {gamma} --alpha-q {alpha_q} "
            f"--n-dreams {n_dreams} --k-bg {k_bg} --k-mem-per-cycle {k_mem} "
            f"--k-max {k_max} --lambda-null {lam_null} --lambda-kl {lam_kl} --seed {seed_eff}"
        )
        if q_wake_steps is not None and int(q_wake_steps) > 0:
            cmd += f" --q-wake-steps {int(q_wake_steps)}"
        if arm_csv:
            cmd += f" --methods {arm_csv}"
        return ("breakthrough_b_zerobuf_sleep", cmd)

    if low.startswith("cross_epoch_donor"):
        w_ids = data.get("world_ids") or []
        n_worlds = len(w_ids) if isinstance(w_ids, list) and w_ids else 1
        batch_val = data.get("batch")
        cmd = f"python3 wonm-v2/cross_epoch_donor_rem.py --model {model} --worlds {n_worlds}"
        if batch_val is not None:
            cmd += f" --batch {int(batch_val)}"
        if n_worlds >= 8 or "8worlds" in low or "v13" in low:
            cmd += " --world-bank wave6a_v13_8worlds_bank.json"
        if arm_csv:
            cmd += f" --arms {arm_csv}"
        cmd += f" --out wonm-v2/results/{filename}"
        return ("breakthrough_c_cross_epoch_donor", cmd)

    if low.startswith("mquake_"):
        batch_val = data.get("batch")
        blocks_d = data.get("blocks") or {}
        is_dev = isinstance(blocks_d, dict) and set(blocks_d.keys()) == {"dev"}
        blk_flag = "--blocks dev" if is_dev else "--blocks 0,1,2,3,4,5,6,7"
        cmd = f"python3 wonm-v2/mquake_real_rem.py --model {model} {blk_flag}"
        if batch_val is not None:
            cmd += f" --batch {int(batch_val)}"
        cmd += f" --seed {seed_eff}"
        if data.get("exploratory") or (not is_dev and "smollm2" in low):
            cmd += " --exploratory"
        cmd += f" --out wonm-v2/results/{filename}"
        return ("breakthrough_c_mquake_real_rem", cmd)

    if low.startswith("rem_sleep_3hop"):
        cmd = f"python3 wonm-v2/rem_sleep_3hop.py --model {model} --workdir wonm-v2"
        slr = cfg.get("sleep_lr")
        if slr is not None:
            cmd += f" --sleep-lr {_format_lr(float(slr))}"
        elif "smollm2" in low:
            cmd += " --sleep-lr 3e-4"
        cmd += f" --seed {seed_eff}"
        r3_margin = cfg.get("rem3_min_margin")
        r3_ent = cfg.get("rem3_max_entropy")
        r3_hop2 = cfg.get("rem3_min_hop2_margin")
        r3_logp = cfg.get("rem3_min_logp")
        is_thm5 = "thm5" in low
        if r3_margin is not None and (is_thm5 or r3_margin != cfg.get("rem_min_margin")):
            cmd += f" --rem3-min-margin {r3_margin}"
        elif is_thm5:
            cmd += " --rem3-min-margin 5.5"
        if r3_ent is not None and (is_thm5 or r3_ent != cfg.get("rem_max_entropy")):
            cmd += f" --rem3-max-entropy {r3_ent}"
        elif is_thm5:
            cmd += " --rem3-max-entropy 0.25"
        if r3_hop2 is not None and (is_thm5 or r3_hop2 != cfg.get("rem_min_hop1_margin", 1.0)):
            cmd += f" --rem3-min-hop2-margin {r3_hop2}"
        elif is_thm5:
            cmd += " --rem3-min-hop2-margin 3.0"
        if r3_logp is not None and r3_logp != cfg.get("rem_min_logp"):
            cmd += f" --rem3-min-logp {r3_logp}"
        if arm_csv:
            cmd += f" --methods {arm_csv}"
        return ("breakthrough_c_plus_rem_3hop", cmd)

    if low.startswith("rem_sleep_natural"):
        slr = cfg.get("sleep_lr", 3e-4 if "smollm2" in low else 2e-4)
        cmd = (
            f"python3 wonm-v2/rem_sleep_natural_multihop.py --model {model} --workdir wonm-v2 "
            f"--sleep-lr {_format_lr(float(slr))} --seed {seed_eff}"
        )
        if arm_csv:
            cmd += f" --arms {arm_csv}"
        return ("breakthrough_c_plus_natural_multihop_rem", cmd)

    if low.startswith("baselines_cl_head2head"):
        n_tot = data.get("n_total", cfg.get("n_total", 1000))
        w = data.get("sleep_every", cfg.get("sleep_every", 250))
        cmd = (
            f"python3 wonm-v2/baselines_cl_head2head.py --model {model} --workdir wonm-v2 "
            f"--n-total {n_tot} --sleep-every {w} --seed {seed_eff}"
        )
        dtype_val = data.get("dtype", cfg.get("dtype"))
        if dtype_val in ("bf16", "fp32") and dtype_val != "bf16":
            cmd += f" --dtype {dtype_val}"
        if arm_csv:
            cmd += f" --methods {arm_csv}"
        return ("cl_baselines_head2head", cmd)

    if low.startswith("mechanistic_audit"):
        wg_cfg = (data.get("weight_geometry") or {}).get("config", {})
        rem_cfg = (data.get("rem") or {}).get("config", {})
        if low.startswith("mechanistic_audit_rem_"):
            part = "rem"
            slr = rem_cfg.get("sleep_lr", wg_cfg.get("sleep_lr", 3e-4))
        elif low.startswith("mechanistic_audit_weights_"):
            part = "weights"
            slr = wg_cfg.get("sleep_lr", rem_cfg.get("sleep_lr", 3e-4))
        else:
            part = "both"
            slr = wg_cfg.get("sleep_lr", rem_cfg.get("sleep_lr", 3e-4))
        slr_str = _format_lr(float(slr))
        cmd = f"python3 wonm-v2/mechanistic_weight_audit.py --model {model} --part {part} --sleep-lr {slr_str}"
        lam_null = wg_cfg.get("lambda_null")
        if lam_null is not None and abs(float(lam_null) - 0.01) > 1e-12:
            cmd += f" --lambda-null {lam_null}"
        if seed_eff != 42:
            cmd += f" --seed {seed_eff}"
        if "v2_controls" in low or part in ("rem", "weights"):
            cmd += f" --out wonm-v2/results/{filename}"
        return ("mechanistic_weight_causal_audit", cmd)

    if low == "baselines_cl_analysis.json":
        return ("audit_baselines_cl", "python3 wonm-v2/analyze_baselines_cl.py")

    if low == "sensitivity_roc_audit.json":
        return ("audit_sensitivity_roc", "python3 wonm-v2/analyze_sensitivity_roc.py")

    if low == "statistical_significance_audit.json":
        return ("audit_statistical_significance", "python3 wonm-v2/statistical_significance.py")

    if low == "theorem5_depth3_ablation.json":
        return ("audit_theorem5_depth3", "python3 wonm-v2/analyze_theorem5_depth3.py")

    if low == "natural_5schema_3seed_audit.json":
        return ("audit_natural_5schema", "python3 wonm-v2/analyze_natural_5schema.py")

    if low == "n10k_horizon_analysis.json":
        return ("audit_n10k_horizon", "python3 wonm-v2/analyze_n10k_horizon.py")

    if low == "gemma4_ortho_analysis.json":
        return ("audit_gemma4_ortho", "python3 wonm-v2/analyze_gemma4_ortho.py")

    if low == "master_significance_summary.json":
        return ("audit_master_significance", "python3 wonm-v2/statistical_significance.py")

    if low == "wave6_analysis.json":
        return ("audit_wave6", "python3 wonm-v2/analyze_wave6.py --out wonm-v2/results/wave6_analysis.json")

    if low == "wave6d_zerobuf_factorial_analysis.json":
        return (
            "audit_wave6d_factorial",
            "python3 wonm-v2/analyze_wave6.py --only wave6d --out wonm-v2/results/wave6d_zerobuf_factorial_analysis.json",
        )

    if low.startswith("wave6b_") and low.endswith("_analysis.json"):
        return (
            "audit_wave6b_mquake",
            f"python3 wonm-v2/analyze_wave6.py --only wave6b --out wonm-v2/results/{filename}",
        )

    if low.startswith("wave6a_") and low.endswith("_analysis.json"):
        return (
            "audit_wave6a_donor",
            f"python3 wonm-v2/analyze_wave6.py --only wave6a --out wonm-v2/results/{filename}",
        )

    if low.startswith("wave6e_") and low.endswith("_analysis.json"):
        return (
            "audit_wave6",
            f"python3 wonm-v2/analyze_wave6.py --only all --out wonm-v2/results/{filename}",
        )

    if low.startswith(("sleep_code_v4", "repo_sleep_v4")):
        n_repos = cfg.get("n_repos", 24)
        return (
            "breakthrough_d_code_schema_sleep_v4",
            f"python3 wonm-v2/wonm_repo_sleep_v4.py --model {model} --n-repos {n_repos} --out wonm-v2/results/{filename}",
        )

    if low.startswith("rem_sleep_2hop"):
        sleep_lr = cfg.get("sleep_lr", 1e-4)
        holdout = cfg.get("holdout_rem_chains", 10)
        cmd = (
            f"python3 wonm-v2/rem_sleep_2hop.py --model {model} --workdir wonm-v2 "
            f"--sleep-lr {sleep_lr} --holdout-rem-chains {holdout} --seed {seed_eff}"
        )
        if arm_csv:
            cmd += f" --methods {arm_csv}"
        return ("breakthrough_c_rem_2hop", cmd)

    if low.startswith("repo_sleep_v3_2"):
        slr = cfg.get("sleep_lr", 2e-4)
        cmd = (
            f"python3 wonm-v2/wonm_repo_sleep_v3_2.py --model {model} --workdir wonm-v2 "
            f"--wonm-steps {cfg.get('wonm_steps', 16)} --stop-loss {cfg.get('stop_loss', 0.012)} "
            f"--sleep-rank {cfg.get('sleep_rank', 64)} --sleep-epochs {cfg.get('sleep_epochs', 14)} "
            f"--sleep-lr {_format_lr(float(slr))} --lambda-kl {cfg.get('lambda_kl', 5.0)} "
            f"--dream-candidates {cfg.get('dream_candidates', 2)} --seed {seed_eff}"
        )
        if cfg.get("ortho_sleep") or "ortho" in low:
            cmd += " --ortho-sleep"
        if arm_csv:
            cmd += f" --methods {arm_csv}"
        return ("breakthrough_d_code_schema_sleep", cmd)

    if low.startswith("repo_sleep_v3_1"):
        cmd = (
            f"python3 wonm-v2/wonm_repo_sleep_v3_1.py --model {model} --workdir wonm-v2 "
            f"--wonm-steps {cfg.get('wonm_steps', 16)} --stop-loss {cfg.get('stop_loss', 0.012)} "
            f"--sleep-rank {cfg.get('sleep_rank', 64)} --sleep-epochs {cfg.get('sleep_epochs', 14)} "
            f"--sleep-lr {cfg.get('sleep_lr', 2e-4)} --lambda-kl {cfg.get('lambda_kl', 5.0)} --seed {seed_eff}"
        )
        if arm_csv:
            cmd += f" --methods {arm_csv}"
        return ("breakthrough_d_code_schema_sleep", cmd)

    if low.startswith("repo_sleep_v3"):
        cmd = (
            f"python3 wonm-v2/wonm_repo_sleep_v3.py --model {model} --workdir wonm-v2 "
            f"--sleep-rank {cfg.get('sleep_rank', 32)} --sleep-epochs {cfg.get('sleep_epochs', 8)} "
            f"--sleep-lr {cfg.get('sleep_lr', 1.5e-4)} --lambda-kl {cfg.get('lambda_kl', 5.0)} --seed {seed_eff}"
        )
        if arm_csv:
            cmd += f" --methods {arm_csv}"
        return ("breakthrough_d_code_schema_sleep", cmd)

    if low.startswith("repo_bench_v2"):
        return (
            "pillar3_repo_coding_wake",
            f"python3 wonm-v2/wonm_repo_bench_v2.py --model {model} --workdir wonm-v2",
        )

    if low.startswith("wonm_sleep_moe_v2"):
        n_tot = data.get("n_total", cfg.get("n_total", 500))
        w = data.get("sleep_every", cfg.get("sleep_every", 125))
        kl_mode = data.get("kl_anchor_mode", cfg.get("kl_anchor_mode"))
        use_chat = (kl_mode == "chat") or ("chat" in low)
        use_ortho = bool(data.get("ortho_sleep", cfg.get("ortho_sleep"))) or ("ortho" in low)
        cmd = (
            f"python3 wonm-v2/wonm_sleep_moe_v2.py --model {model} --workdir wonm-v2 "
            f"--n-total {n_tot} --sleep-every {w}"
        )
        if use_chat:
            cmd += " --kl-anchor-mode chat"
        if use_ortho:
            cmd += " --ortho-sleep"
            k_bg = data.get("k_bg", cfg.get("k_bg"))
            k_mem = data.get("k_mem_per_cycle", cfg.get("k_mem_per_cycle"))
            k_max = data.get("k_max", cfg.get("k_max"))
            lam_null = data.get("lambda_null", cfg.get("lambda_null"))
            if k_bg is not None:
                cmd += f" --k-bg {k_bg}"
            if k_mem is not None:
                cmd += f" --k-mem-per-cycle {k_mem}"
            if k_max is not None:
                cmd += f" --k-max {k_max}"
            if lam_null is not None:
                cmd += f" --lambda-null {lam_null}"
        cmd += f" --seed {seed_eff}"
        if arm_csv:
            cmd += f" --modes {arm_csv}"
        return ("pillar5_moe_sleep", cmd)

    if low.startswith("wonm_sleep_2hop_grounded"):
        cmd = f"python3 wonm-v2/wonm_sleep_2hop_grounded_v2.py --model {model} --workdir wonm-v2 --seed {seed_eff}"
        if arm_csv:
            cmd += f" --methods {arm_csv}"
        return ("pillar4_sleep_2hop_grounded", cmd)

    if low.startswith("wonm_sleep_2hop_v2_1"):
        return (
            "pillar4_sleep_2hop_superseding",
            f"python3 wonm-v2/wonm_sleep_2hop_v2_1.py --model {model} --workdir wonm-v2 --seed {seed_eff}",
        )

    if low.startswith("wonm_sleep_2hop_v2"):
        return (
            "pillar4_sleep_2hop_superseding",
            f"python3 wonm-v2/wonm_sleep_2hop_v2.py --model {model} --workdir wonm-v2 --seed {seed_eff}",
        )

    if low.startswith("wonm_sleep_v2"):
        n_tot = data.get("n_total", 1500)
        w = data.get("sleep_every", 500)
        lam_kl = data.get("lambda_kl", 5.0)
        cmd = (
            f"python3 wonm-v2/wonm_sleep_v2.py --model {model} --workdir wonm-v2 "
            f"--n-total {n_tot} --sleep-every {w} --lambda-kl {lam_kl} --seed {seed_eff}"
        )
        if arm_csv:
            cmd += f" --modes {arm_csv}"
        return ("pillar2_sleep_nrem", cmd)

    return ("other", f"python3 wonm-v2/verify_v2_claims.py --workdir wonm-v2")


def build_manifest(results_dir: Path) -> dict[str, Any]:
    artifacts: list[dict[str, Any]] = []
    by_pillar: dict[str, int] = {}
    total_bytes = 0

    for path in sorted(results_dir.glob("*.json"), key=lambda p: p.name):
        size_bytes = int(path.stat().st_size)
        sha256 = _sha256_file(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        model = (
            data.get("model")
            or (data.get("config") or {}).get("model")
            or _infer_model_from_filename(path.name)
        )
        seed = _infer_seed(data, path.name)
        version = data.get("version")
        arms = _extract_arms(data)
        pillar, cmd = _classify_and_command(path.name, data, str(model), seed, arms)

        entry: dict[str, Any] = {
            "path": f"results/{path.name}",
            "sha256": sha256,
            "size_bytes": size_bytes,
            "pillar": pillar,
            "model": str(model),
            "seed": seed,
            "version": version,
            "arms": arms,
            "reproduce_command": cmd,
        }
        if "n_total" in data:
            entry["n_total"] = data["n_total"]
        if "sleep_every" in data:
            entry["sleep_every"] = data["sleep_every"]

        artifacts.append(entry)
        by_pillar[pillar] = by_pillar.get(pillar, 0) + 1
        total_bytes += size_bytes

    return {
        "manifest_version": "wonm_v2_artifact_manifest_v1",
        "author": "Mustafa Ahmed, Independent Researcher (ORCID: 0009-0006-7874-8328)",
        "results_dir": "results",
        "total_artifacts": len(artifacts),
        "total_bytes": total_bytes,
        "by_pillar_counts": dict(sorted(by_pillar.items())),
        "canonical_cpu_verification_commands": [
            "python3 wonm-v2/fast_wonm_kernel.py --self-test",
            "python3 wonm-v2/wonm_sleep_v2.py --cpu-smoke",
            "python3 wonm-v2/ortho_sleep_wonm.py --verify",
            "python3 wonm-v2/zerobuf_sleep_wonm.py --self-test",
            "python3 wonm-v2/rem_sleep_2hop.py --self-test",
            "python3 wonm-v2/rem_sleep_3hop.py --self-test",
            "python3 wonm-v2/analyze_theorem5_depth3.py --self-test",
            "python3 wonm-v2/wonm_repo_sleep_v3_1.py --self-test",
            "python3 wonm-v2/wonm_sleep_moe_v2.py --self-test",
            "pytest -v wonm-v2/tests/",
            "python3 wonm-v2/build_artifact_manifest.py --check",
            "python3 wonm-v2/check_neurips_checklist.py",
        ],
        "artifacts": artifacts,
    }


def verify_manifest(manifest_path: Path, results_dir: Path) -> int:
    if not manifest_path.exists():
        print(f"[FAIL] Manifest not found: {manifest_path}", file=sys.stderr)
        return 1
    recorded = json.loads(manifest_path.read_text(encoding="utf-8"))
    live = build_manifest(results_dir)

    rec_by_path = {a["path"]: a for a in recorded.get("artifacts", [])}
    live_by_path = {a["path"]: a for a in live.get("artifacts", [])}

    missing = sorted(set(rec_by_path) - set(live_by_path))
    extra = sorted(set(live_by_path) - set(rec_by_path))
    mismatched: list[str] = []
    for rel in sorted(set(rec_by_path) & set(live_by_path)):
        if rec_by_path[rel]["sha256"] != live_by_path[rel]["sha256"]:
            mismatched.append(rel)

    if missing or extra or mismatched:
        print(
            f"[FAIL] Artifact manifest mismatch: missing={len(missing)}, extra={len(extra)}, "
            f"sha256_mismatch={len(mismatched)}",
            file=sys.stderr,
        )
        for p in missing:
            print(f"  MISSING: {p}", file=sys.stderr)
        for p in extra:
            print(f"  UNTRACKED: {p}", file=sys.stderr)
        for p in mismatched:
            print(f"  SHA256 MISMATCH: {p}", file=sys.stderr)
        return 1

    print(
        f"[OK] Verified {len(live_by_path)} artifacts in {manifest_path.name} "
        f"({live['total_bytes']:,} bytes, 100% SHA-256 match)."
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Build or verify WONM v2 SHA-256 ARTIFACT_MANIFEST.json")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_MANIFEST_PATH)
    ap.add_argument("--check", action="store_true", help="Verify live results match existing manifest")
    args = ap.parse_args()

    if args.check:
        return verify_manifest(args.out, args.results_dir)

    manifest = build_manifest(args.results_dir)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {args.out.name}: {manifest['total_artifacts']} artifacts, "
        f"{manifest['total_bytes']:,} bytes across {len(manifest['by_pillar_counts'])} pillars."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
