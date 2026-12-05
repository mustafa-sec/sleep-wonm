#!/usr/bin/env python3
"""
WONM v2 Five-Second End-to-End Quickstart Demo (`quickstart_demo.py`)
=====================================================================

Self-contained CPU / MPS / CUDA demonstration of the unified drop-in API
`WONMSleepEngine` (`wonm_unified_v2.py`) requiring zero downloads and zero GPU
hardware, completing in under 5 seconds:

  1. Background Calibration and Sparse Orthogonal Wake (`wake_learn`)
  2. Ortho-Sleep Consolidation (`mode="ortho_sleep"`): ridge null-space
     projection P_perp, immutable V_bg + progressive V_mem, 100% Wake slot wipe
  3. Zero-Buffer Contrastive Dreaming (`mode="ortho_zerobuf"`): literal
     0-byte prompt buffer (`stored_prompt_bytes == 0`) + P_perp
  4. Blind Associative REM 2-Hop Synthesis (`mode="rem_sleep"`): positive
     Shannon entropy + logit-margin cross-cycle chaining + P_perp
  5. Exact +0 Frozen Parameter Count & Atomic Bitwise Rollback Verification

Usage:
  python3 wonm-v2/quickstart_demo.py
  python3 wonm-v2/quickstart_demo.py --device cpu
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import ortho_sleep_wonm as osw  # noqa: E402
import rem_sleep_2hop as rem2  # noqa: E402
import wonm_sleep_v2 as wsv2  # noqa: E402
from wonm_unified_v2 import (  # noqa: E402
    WONMSleepEngine,
    WONMUnifiedConfig,
    _make_cpu_test_model,
)


def _select_device(spec: str) -> tuple[torch.device, torch.dtype]:
    if spec == "cuda" or (spec == "auto" and torch.cuda.is_available()):
        return torch.device("cuda"), torch.bfloat16
    if spec == "mps":
        # Apple MPS does not support FP64 tensors used by background calibration and FP64 guards
        print("[note] MPS lacks FP64 support required by WONM FP64 guards, running on CPU instead.")
    return torch.device("cpu"), torch.bfloat16


def run_quickstart(device_spec: str = "auto", seed: int = 42) -> int:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    device, dtype = _select_device(device_spec)

    print("====================================================================")
    print(f" WONM v2 Unified Quickstart Demo (device={device.type}, dtype={dtype})")
    print("====================================================================")

    model, tok = _make_cpu_test_model()
    model = model.to(device=device, dtype=dtype)
    base_snap = wsv2.snapshot_state(model)

    wt_bg = torch.randint(4, 90, (4, 16), device=device)
    chat_bg = osw.build_disjoint_chat_bg_prompts(tok, exclude_questions=[], max_prompts=6)

    cfg = WONMUnifiedConfig(
        top_k=9,
        steps_per_example=2,
        sleep_rank=4,
        sleep_epochs=1,
        sleep_bsz=2,
        sleep_lr=2e-4,
        lambda_kl=5.0,
        k_bg=6,
        k_mem_per_cycle=4,
        k_max=12,
        lambda_null=0.01,
        basis_dtype="fp32",
        n_dreams=6,
        dream_bsz=3,
        dream_max_q_tokens=6,
        dream_max_a_tokens=4,
        min_q_chars=1,
        min_surprise=-50.0,
        min_wake_logp=-50.0,
        seed=seed,
    )

    # -----------------------------------------------------------------------
    # Stage 1: Background Calibration + Sparse Orthogonal Wake
    # -----------------------------------------------------------------------
    engine = WONMSleepEngine(model, tok, cfg)
    cal = engine.calibrate_background(wt_bg, chat_bg_prompts=chat_bg, kl_top_k=16)
    c1_items = [
        {"q": "In which city is Kestrel Bio headquartered?", "a": "Kyoto"},
        {"q": "In which city is Veridian Optics headquartered?", "a": "Reykjavik"},
    ]
    wk1 = engine.wake_learn(c1_items, zero_buffer=False)
    print(
        f"[1/5] Calibrate + Sparse Wake | w_scale={cal['w_scale']:.3f} "
        f"eff_sleep_lr={cal['eff_sleep_lr']:.2e} | "
        f"loss {wk1['mean_loss_before']:.2f}->{wk1['mean_loss_after']:.2f} | "
        f"claimed={wk1['total_claimed_slots']} slots | param_delta=+{wk1['param_delta']}"
    )

    # -----------------------------------------------------------------------
    # Stage 2: Ortho-Sleep Consolidation (Immutable V_bg + Progressive V_mem)
    # -----------------------------------------------------------------------
    sl_ortho = engine.sleep_consolidate(mode="ortho_sleep")
    for li, b in enumerate(engine._ortho_ctrl.bases_in):
        k0 = b.V_bg.shape[0]
        assert torch.equal(b.V_prot[:k0], b.V_bg), f"Immutable V_bg changed at layer {li}"
    assert sl_ortho["param_delta"] == 0 and sl_ortho["wake_slots_after_sleep"] == 0
    assert sl_ortho["bg_proj_energy_ratio"] < 0.05
    print(
        f"[2/5] Ortho-Sleep (P_perp)    | bg_proj_ratio={sl_ortho['bg_proj_energy_ratio']:.5f} "
        f"| rank_in={sl_ortho['prot_rank_in']:.1f} (V_bg immutable) "
        f"| wake_slots_after={sl_ortho['wake_slots_after_sleep']} | param_delta=+{sl_ortho['param_delta']}"
    )

    # -----------------------------------------------------------------------
    # Stage 3: Zero-Buffer Contrastive Dreaming (0-Byte Prompt Buffer)
    # -----------------------------------------------------------------------
    wsv2.restore_state(model, base_snap)
    engine_zb = WONMSleepEngine(model, tok, cfg)
    engine_zb.calibrate_background(wt_bg, chat_bg_prompts=chat_bg, kl_top_k=16)
    wk_zb = engine_zb.wake_learn(c1_items, zero_buffer=True)
    sl_zb = engine_zb.sleep_consolidate(mode="ortho_zerobuf")
    assert wk_zb["stored_prompt_bytes"] == 0 and sl_zb["stored_prompt_bytes"] == 0
    assert sl_zb["param_delta"] == 0 and sl_zb["wake_slots_after_sleep"] == 0
    print(
        f"[3/5] Ortho-ZeroBuf Contrast. | stored_prompt_bytes={sl_zb['stored_prompt_bytes']}B "
        f"| unique_q={sl_zb['mode_details']['n_unique_questions']} "
        f"| bg_proj_ratio={sl_zb['bg_proj_energy_ratio']:.5f} | param_delta=+{sl_zb['param_delta']}"
    )

    # -----------------------------------------------------------------------
    # Stage 4: Blind Associative REM 2-Hop Synthesis (Deterministic Positive Chain + Distractor)
    # -----------------------------------------------------------------------
    wsv2.restore_state(model, base_snap)
    engine_rem = WONMSleepEngine(model, tok, cfg)
    engine_rem.calibrate_background(wt_bg, chat_bg_prompts=chat_bg, kl_top_k=16)
    # Cycle 1: A -> B, Sleep 1 (NREM), Cycle 2: B -> C, Sleep 2 (Blind REM)
    engine_rem.wake_learn(c1_items, zero_buffer=False)
    engine_rem.sleep_consolidate(mode="ortho_sleep")
    c2_items = [
        {"q": "Which sovereign pact governs Kyoto?", "a": "Cobalt"},
        {"q": "Which sovereign pact governs Reykjavik?", "a": "Falcon"},
    ]
    engine_rem.wake_learn(c2_items, zero_buffer=False, record_rem_questions=False)
    # The tiny attention-free CPU stub model cannot distinguish prompts ending in identical
    # tokens, so we supply deterministic positive-chain and unlinked-distractor probe readouts
    # to exercise real competitive routing, subject extraction, and REM A->C synthesis.
    orig_gen_conf = rem2.generate_with_confidence

    def _deterministic_rem_readouts(_model, _tok, prompts, max_new_tokens=12, bsz=16):
        out = []
        for p in prompts:
            if "Kestrel Bio" in p:
                out.append({"text": "Kyoto", "mean_logp": -0.02, "min_margin": 6.0, "first_margin": 5.8, "mean_entropy": 0.04})
            elif "Kyoto" in p:
                out.append({"text": "Cobalt", "mean_logp": -0.03, "min_margin": 5.4, "first_margin": 5.4, "mean_entropy": 0.06})
            elif "Veridian Optics" in p:
                out.append({"text": "Reykjavik", "mean_logp": -0.05, "min_margin": 4.2, "first_margin": 4.2, "mean_entropy": 0.09})
            else:
                out.append({"text": "Unknown", "mean_logp": -1.80, "min_margin": 0.2, "first_margin": 0.2, "mean_entropy": 2.40})
        return out

    rem2.generate_with_confidence = _deterministic_rem_readouts
    try:
        sl_rem = engine_rem.sleep_consolidate(
            mode="rem_sleep",
            rem_probe_templates=(("pact", "Which sovereign pact governs {b}?"),),
            rem_synthesis_templates={"pact": ("State the governing pact linked to {a}.",)},
        )
    finally:
        rem2.generate_with_confidence = orig_gen_conf
    assert sl_rem["param_delta"] == 0 and sl_rem["wake_slots_after_sleep"] == 0
    assert sl_rem["mode_details"]["n_rem_accepted"] == 1
    assert sl_rem["mode_details"]["n_rem_rows"] == cfg.rem_repeats
    print(
        f"[4/5] Blind REM 2-Hop Sleep   | probed={sl_rem['mode_details']['n_rem_probed']} "
        f"| accepted={sl_rem['mode_details']['n_rem_accepted']} "
        f"| synthesized={sl_rem['mode_details']['n_rem_rows']} "
        f"| nrem_dreams={sl_rem['mode_details']['n_nrem_dreams']} "
        f"| bg_proj_ratio={sl_rem['bg_proj_energy_ratio']:.5f} | param_delta=+{sl_rem['param_delta']}"
    )

    # -----------------------------------------------------------------------
    # Stage 5: Exact +0 Frozen Parameter Count & Atomic Bitwise Rollback
    # -----------------------------------------------------------------------
    engine_rem.wake_learn(c1_items[:1], zero_buffer=False)
    pre_fault_snap = wsv2.snapshot_state(model)
    pre_vprot = [b.V_prot.clone() for b in engine_rem._ortho_ctrl.bases_in]
    orig_step = torch.optim.AdamW.step

    def _simulated_fault(opt, *a, **kw):
        raise RuntimeError("simulated mid-Sleep optimizer failure")

    torch.optim.AdamW.step = _simulated_fault
    try:
        engine_rem.sleep_consolidate(mode="ortho_sleep")
    except RuntimeError as exc:
        assert str(exc) == "simulated mid-Sleep optimizer failure"
    else:
        raise AssertionError("Expected simulated Sleep fault to trigger rollback")
    finally:
        torch.optim.AdamW.step = orig_step

    bitwise_ok = all(torch.equal(pre_fault_snap[k], t.cpu()) for k, t in model.state_dict().items())
    basis_ok = all(torch.equal(pre_vprot[li], engine_rem._ortho_ctrl.bases_in[li].V_prot) for li in range(len(pre_vprot)))
    pinfo = engine_rem.verify_parameter_count()
    assert bitwise_ok and basis_ok and pinfo["param_delta"] == 0
    print(
        f"[5/5] Frozen Params & Rollback| base_params={pinfo['base_param_count']:,} "
        f"(delta=+{pinfo['param_delta']}) | bitwise_rollback={bitwise_ok} | basis_intact={basis_ok}"
    )

    elapsed = time.perf_counter() - t0
    print("====================================================================")
    print(f" QUICKSTART PASS in {elapsed:.2f}s (all 5 stages verified)")
    print("====================================================================")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="WONM v2 <5s End-to-End Quickstart Demo")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    return run_quickstart(device_spec=args.device, seed=args.seed)


if __name__ == "__main__":
    raise SystemExit(main())
