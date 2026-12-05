# WONM v2 Artifact Reproducibility Guide

**Author:** Mustafa Ahmed, Independent Researcher (ORCID: 0009-0006-7874-8328)  
**Scope:** Reproducibility, invariant verification, and SHA-256 artifact integrity for the WONM v2 continual learning suite (`wonm-v2/`).

---

## 1. Environment and Dependencies

The CPU examples target Python 3.12 and PyTorch. For model runs, use a BF16-capable device and a Transformers build supporting the chosen architecture. CUDA and library versions vary by archive.

Recommended installation using `uv` or `pip`:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install "torch>=2.5" "numpy>=1.26" "transformers>=4.48" "datasets>=3.0" "accelerate>=1.0" "pytest>=8.0"
```

Optional for plotting scripts:

```sh
pip install "matplotlib>=3.9"
```

The drivers use the following public models and evaluation datasets. The REM relation graphs and natural-language probes are constructed locally.

- Dense models: `Qwen/Qwen3-4B`, `HuggingFaceTB/SmolLM2-1.7B-Instruct`
- Sparse Mixture-of-Experts models: `Qwen/Qwen3-30B-A3B-Instruct-2507`, `google/gemma-4-26B-A4B-it`
- Public evaluation benchmarks: `Salesforce/wikitext` (`wikitext-103-raw-v1`), `cais/mmlu`, `mandarjoshi/trivia_qa` (`rc.nocontext`), `openai/openai_humaneval`

---

## 2. CPU verification

These checks exercise implementations, numerical examples and archived invariants without training the GPU models.

### 2.1 Pytest Regression, Theory, and Archived-Artifact Invariants

```sh
pytest -v wonm-v2/tests/
```

The CPU suite runs **598 automated pytest cases across 15 test modules** (`test_theory_bounds.py`: 237, `test_wave5_qwen3_guards.py`: 68, `test_mquake_real_rem.py`: 50, `test_wave6_forensics.py`: 43, `test_wonm_v2.py`: 38, `test_repo_sleep_v4.py`: 28, `test_cross_epoch_donor_rem.py`: 24, `test_release_gate_e2e.py`: 22, `test_repo_sleep_v3_2.py`: 20, `test_moonshots_v2_invariants.py`: 17, `test_analyze_wave6.py`: 16, `test_breakthroughs_v2_invariants.py`: 9, `test_breakthroughs_ac_audit.py`: 9, `test_zerobuf_factorial.py`: 9, `test_unified_v2_api.py`: 8).

1. `wonm-v2/tests/test_wonm_v2.py`: sparse gradient kernel parity, dual-timescale Sleep resets, MoE routing and atomic merge, workspace hygiene, and sanitization checks.
2. `wonm-v2/tests/test_theory_bounds.py` passes 237/237 collected numerical cases across 113 test functions covering Theorems 1-9, Proposition 1, and Corollaries 5.1 and 8.1 (including 16 Proposition 1 integer-boundary checks, Theorem 6 competitive multi-schema routing identifiability and fixed-proposal min-margin replay `14/57 -> 14/15` on `s123` and `15/54 -> 13/15` on `s777`, 26 Theorem 7 Pinsker and sharp Fano cross-epoch weight-channel checks, 47 Theorem 8 and Corollary 8.1 Wake-delta contrastive blind REM routing separation checks covering Eq. (27)-(31), 8-block certificates, and MQuAKE foil-loss denominator audits, 56 Theorem 9 multi-epoch stability-composition retention and BF16 merge/forward error checks covering Eq. (33)-(36), and Annals-level referee boundary audits). Proposition 1 budgets adjacent KLs under its hypotheses. Bounding endpoint KL requires additional cross-cycle assumptions.
3. `wonm-v2/tests/test_breakthroughs_v2_invariants.py` and `wonm-v2/tests/test_breakthroughs_ac_audit.py`: targeted mathematical and archived-artifact invariants for Breakthroughs A through D:
   - **Breakthrough A.** The ridge operator is contractive and attenuates an eigenmode of strength $s$ by $\eta/(s+\eta)$. Tests cover background protection during memory-basis compression and coarsened KL. The archived `bg_proj_energy_ratio` is a normalized in-sketch RMS amplitude.
   - **Breakthrough B (`zerobuf_sleep_wonm.py`):** literal `stored_prompt_bytes == 0` enforcement in code and archived Qwen3-4B (`N = 600`) plus SmolLM2-1.7B (`N = 900`) runs, per-row stop trimming, batching independence, and CPU atomic rollback under mid-step optimizer fault injection.
   - **Breakthrough C (`rem_sleep_2hop.py`):** nonnegative Shannon entropy (zero for a point mass), label-blind Wake schedules with uniform `top_k`, disjoint `rem_consolidated_20` vs `rem_heldout_10` splits, and 3-seed SmolLM2-1.7B entropy separation (`hard_city_entropy > 10 * true_chain_entropy` and `code_entropy > 20 * true_chain_entropy`).
   - **Breakthrough D (`wonm_repo_sleep_v3_1.py`):** zero repo-specific symbol leakage across all 8 generic code-dream templates, fail-closed `empty_recalled_api` AST gate, equalized Phase 1 and Phase 2 Wake schedules, and archived Qwen3-4B plus SmolLM2-1.7B schema-vs-NREM unseen pass invariants.
4. `wonm-v2/tests/test_moonshots_v2_invariants.py` covers horizon, REM, mechanism and engine invariants. The SmolLM2 5,000-fact result is one paired stream. Repeated checkpoints describe its trajectory.
5. `wonm-v2/tests/test_release_gate_e2e.py`: end-to-end submission gate tests verifying all 16 criteria in `check_neurips_checklist.py`, `quickstart_demo.py`, upgraded Zero-Buffer `50.0%` Cycle-2 `J >= 0.40` precision (`buf = 0 B`), real-GPU mechanistic orthogonality (`89.94 deg`) and Late-MLP causal patching, Theorem-5 Depth-3 ablation (`18.67% -> 0.0%` FCR, `0/42 -> 26/42` zero-FCR cells), `N = 10,000` Qwen3-4B horizon analysis, 3-seed `N = 1,000` and `N = 2,000` CL baseline analyses, deterministic camera-ready packaging (`export_camera_ready.py --dry-run` and `--anonymous`), and `ARTIFACT_MANIFEST.json` SHA-256 parity.
6. `wonm-v2/tests/test_unified_v2_api.py`: public `WONMSleepEngine` unit tests covering Ortho-Sleep projection, ZeroBuf Wake-Delta Bayes factor, 2-hop REM, Corollary 5.1 depth-$L$ ancestral-margin gating (`315/315` exact 3-hop replay), and `route_multi_schema_rem` (`140/140` exact replay on `s123` and `s777`).
7. `wonm-v2/tests/test_repo_sleep_v3_2.py`: 20 targeted unit and regression tests for signature-verified multi-file Code Schema Sleep v3.2 (`wonm_repo_sleep_v3_2.py`), covering AST symbol/signature extraction, fail-closed schema validation, boundary-safe completion encoding, and atomic Sleep rollback.
8. `wonm-v2/tests/test_wave5_qwen3_guards.py`: 68 targeted guard and schema tests covering Wave-5 Qwen3-4B continual-learning, mechanistic, and recursive REM driver invariants.

### 2.2 Standalone Module Self-Tests

```sh
python3 wonm-v2/fast_wonm_kernel.py --verify --device cpu
python3 wonm-v2/wonm_sleep_v2.py --cpu-smoke
python3 wonm-v2/ortho_sleep_wonm.py --verify
python3 wonm-v2/zerobuf_sleep_wonm.py --self-test
python3 wonm-v2/zerobuf_factorial_ablation.py --self-test
python3 wonm-v2/rem_sleep_2hop.py --self-test
python3 wonm-v2/rem_sleep_3hop.py --self-test
python3 wonm-v2/cross_epoch_donor_rem.py --self-test
python3 wonm-v2/prepare_mquake_blocks.py --self-test
python3 wonm-v2/mquake_real_rem.py --self-test
python3 wonm-v2/analyze_theorem5_depth3.py --self-test
python3 wonm-v2/analyze_natural_5schema.py --self-test
python3 wonm-v2/analyze_baselines_cl.py --self-test
python3 wonm-v2/analyze_n10k_horizon.py --self-test
python3 wonm-v2/analyze_gemma4_ortho.py --self-test
python3 wonm-v2/analyze_wave6.py --self-test
python3 wonm-v2/statistical_significance.py --self-test
python3 wonm-v2/check_neurips_checklist.py
python3 wonm-v2/verify_submission_bundle.py
python3 wonm-v2/export_camera_ready.py --self-test
python3 wonm-v2/rem_sleep_natural_multihop.py --self-test
python3 wonm-v2/wonm_repo_sleep_v3_1.py --self-test
python3 wonm-v2/wonm_repo_sleep_v3_2.py --self-test
python3 wonm-v2/wonm_repo_sleep_v4.py --self-test
python3 wonm-v2/baselines_cl_head2head.py --self-test
python3 wonm-v2/mechanistic_weight_audit.py --self-test
python3 wonm-v2/wonm_unified_v2.py --self-test
python3 wonm-v2/wonm_sleep_moe_v2.py --self-test
```

### 2.3 Unified Drop-In API Quick Start (`wonm_unified_v2.py`)

Supply a compatible causal model with gate, up and down MLP projections, its tokenizer, and calibration inputs. The engine merges adapters in place and checks parameter-count invariance at operation boundaries.

```python
from wonm_unified_v2 import WONMSleepEngine, WONMUnifiedConfig

engine = WONMSleepEngine(model, tokenizer, WONMUnifiedConfig())
engine.calibrate_background(wt_bg_ids, chat_bg_prompts=chat_prompts)
wake_stats = engine.wake_learn([{"q": "Which city hosts Kestrel Bio?", "a": "Kyoto"}])
sleep_stats = engine.sleep_consolidate(mode="ortho_sleep")
```

### 2.4 Artifact Integrity & Deterministic Supplementary Packager

```sh
python3 wonm-v2/build_artifact_manifest.py --check
python3 wonm-v2/export_camera_ready.py --dry-run
python3 wonm-v2/export_camera_ready.py --dry-run --anonymous
make -C wonm-v2 camera-ready-dryrun
```

To regenerate `wonm-v2/ARTIFACT_MANIFEST.json` deterministically after adding new GPU run JSONs under `wonm-v2/results/`:

```sh
python3 wonm-v2/build_artifact_manifest.py
```

---

## 3. GPU Reproduction Commands by Pillar and Breakthrough

Run the commands from the parent of `wonm-v2/` in a fresh checkout. Use a separate output directory for reruns so an existing archive cannot be reused as a completed arm or overwritten. Archived metrics apply only to the named configurations.

```sh
mkdir -p wonm-v2/reruns
```

### Pillar 1: Sparse-Gradient Fast WONM Kernel Benchmark

```sh
python3 wonm-v2/fast_wonm_kernel.py --bench --bench-moe --device cuda --dtype bf16 \
  --n-layers 36 --d-model 2560 --d-ff 9728 --seq-len 40 --top-k 256 --steps 3 --iters 20 \
  --out wonm-v2/reruns/fast_kernel_bench.json
```

### Pillar 2. Dual-timescale Sleep-WONM

Qwen3-4B, 5,000 facts in ten Wake windows with nine intervening Sleeps.

```sh
python3 wonm-v2/wonm_sleep_v2.py --model Qwen/Qwen3-4B --workdir wonm-v2/reruns \
  --n-total 5000 --sleep-every 500 --lambda-kl 5.0 --seed 42 \
  --methods v1_soft_rollover,v2_sleep_svd_kl --out wonm-v2/reruns/qwen_5000_svd.json
```

SmolLM2-1.7B, 3,000 facts in ten Wake windows with nine intervening Sleeps.

```sh
python3 wonm-v2/wonm_sleep_v2.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --workdir wonm-v2/reruns \
  --n-total 3000 --sleep-every 300 --lambda-kl 10.0 --sleep-lr 3e-4 --seed 42 \
  --methods v1_soft_rollover,v2_sleep_svd_kl --out wonm-v2/reruns/smol_3000_svd.json
```

### Breakthrough A: Progressive Orthogonal Null-Space Sleep (`Ortho-Sleep-WONM`)

Qwen3-4B (`N = 5,000`, `k_bg = 256`, `k_mem = 32`, `k_max = 512`, `lambda_null = 0.01`):

```sh
python3 wonm-v2/ortho_sleep_wonm.py --model Qwen/Qwen3-4B --workdir wonm-v2/reruns \
  --n-total 5000 --sleep-every 500 --k-bg 256 --k-mem-per-cycle 32 \
  --k-max 512 --lambda-null 0.01 --lambda-kl 5.0 --seed 42 \
  --methods v2_ortho_sleep_kl --out wonm-v2/reruns/qwen_5000_ortho.json
```

Qwen3-4B extreme-horizon (`N = 10,000`, `W = 500`, 20 cycles, `860.08%` raw one-use slot demand `2,560,000 / 297,648`, tuned `k_bg = 128`, `k_mem = 16`, `k_max = 256`, `sleep_lr = 1e-4`, `sleep_rank = 32`, `sleep_epochs = 2`, seed 42): `v2_ortho_sleep_kl` achieves `78.48%` NEW F1 (`+44.64 pp` vs `33.84%`), `97.40%` C20 (`98.33%` late F1 vs `6.96%`), `75.28%` Known-150 (`+24.92 pp`), `75.79%` MMLU (`+2.11 pp` vs base, `+3.86 pp` vs rollover), `19.661` PPL (`20/20` cycles lower PPL, `p = 1.91e-6`), and `42.95%` fill, while `v1_soft_rollover` hits `c_max = 8` saturation (`99.91%` fill, `9,296`-fact Theorem 4 wall) and stalls after `t = 8,500` (giving slightly lower raw endpoint KL `0.03239` vs `0.03487`, while Ortho-Sleep delivers `2.15x` lower KL per unit of retained NEW F1 and wins `10/10` second-half cycles `p = 0.001953`). [10,000-fact record](results/wonm_ortho_sleep_v2_qwen_qwen3-4b_n10000_tuned.json) · [Analysis](results/n10k_horizon_analysis.json)

```sh
python3 wonm-v2/ortho_sleep_wonm.py --model Qwen/Qwen3-4B --workdir wonm-v2/reruns \
  --n-total 10000 --sleep-every 500 --k-bg 128 --k-mem-per-cycle 16 \
  --k-max 256 --lambda-null 0.01 --lambda-kl 5.0 --sleep-lr 1e-4 \
  --sleep-rank 32 --sleep-epochs 2 --seed 42 \
  --methods v1_soft_rollover,v2_ortho_sleep_kl --out wonm-v2/reruns/qwen_10000_tuned.json

python3 wonm-v2/analyze_n10k_horizon.py
```

SmolLM2-1.7B used different basis sizes at 3,000 and 5,000 facts. At 5,000 facts (`765.95%` cumulative raw slot demand, `W = 500`, 10 cycles), the full 3-seed replication (`s42, s123, s777`) shows Ortho-Sleep winning `3/3` seeds over soft rollover on MMLU-285 (`44.68 +/- 0.73%` vs `39.88 +/- 3.75%`, `+4.80 pp`), Known-150 (`63.87 +/- 4.37%` vs `52.60 +/- 9.66%`, `+11.28 pp`), Exact KL (`0.02896 +/- 0.00239` vs `0.04132 +/- 0.00277`, `1.43x` lower, winning `30/30` matched checkpoints `p = 1.86e-9`), and WT PPL (`14.931 +/- 0.059` vs `15.225 +/- 0.149`, `30/30` wins), trading only `-0.30 pp` cumulative NEW F1 (`85.82 +/- 0.57%` vs `86.12 +/- 2.09%`, `1.93x` time `2,312.2 s` vs `1,199.2 s`, `+0.44 GB` peak VRAM `4.68` vs `4.24 GB`, peak in-sketch RMS `0.000963` across 27 Sleeps, `76.60%` within-window fill). Seed 42 alone reached NEW F1 `85.85%` vs `86.80%`, Known F1 `61.50%` vs `54.29%`, MMLU `43.86%` vs `37.89%`, and KL `0.03026` vs `0.04452` (`1.47x` lower, `2,308.2` vs `1,219.4 s`, `4.68` vs `4.35 GB`). [s42](results/ortho_sleep_smollm2-1.7b_n5000_head2head.json) · [s123](results/ortho_sleep_smollm2-1.7b_n5000_head2head_s123.json) · [s777](results/ortho_sleep_smollm2-1.7b_n5000_head2head_s777.json)

```sh
python3 wonm-v2/ortho_sleep_wonm.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --workdir wonm-v2/reruns \
  --n-total 3000 --sleep-every 300 --k-bg 256 --k-mem-per-cycle 32 \
  --k-max 512 --lambda-null 0.01 --lambda-kl 5.0 --seed 42 \
  --methods v2_ortho_sleep_kl --out wonm-v2/reruns/smol_3000_ortho.json

for SEED in 42 123 777; do
  python3 wonm-v2/ortho_sleep_wonm.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --workdir wonm-v2/reruns \
    --n-total 5000 --sleep-every 500 --k-bg 128 --k-mem-per-cycle 16 \
    --k-max 256 --lambda-null 0.01 --lambda-kl 5.0 --seed "$SEED" \
    --methods v1_soft_rollover,v2_ortho_sleep_kl --out "wonm-v2/reruns/smol_5000_head2head_s${SEED}.json"
done
```

### Breakthrough B: True 0-Byte Contrastive Zero-Buffer and Unified Ortho-ZeroBuf-Sleep

Qwen3-4B, 600 facts, 200-fact Wake windows, five arms.

```sh
python3 wonm-v2/zerobuf_sleep_wonm.py --model Qwen/Qwen3-4B --workdir wonm-v2/reruns \
  --methods v1_hard_c1,sleep_naive_free,sleep_zerobuf_contrastive,sleep_ortho_zerobuf_contrastive,sleep_prompted_upper \
  --n-total 600 --sleep-every 200 --gamma 1.2 --alpha-q 0.25 --n-dreams 320 \
  --k-bg 256 --k-mem-per-cycle 32 --k-max 512 --lambda-null 0.01 --lambda-kl 5.0 --seed 42 \
  --q-wake-steps 0 --rep-penalty 1.0 --no-ascii-question-filter --no-multi-starter \
  --out wonm-v2/reruns/zerobuf_qwen.json
```

SmolLM2-1.7B, 900 facts and 300-fact windows, earlier and upgraded recipes.

```sh
python3 wonm-v2/zerobuf_sleep_wonm.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --workdir wonm-v2/reruns \
  --methods v1_hard_c1,sleep_naive_free,sleep_zerobuf_contrastive,sleep_ortho_zerobuf_contrastive,sleep_prompted_upper \
  --n-total 900 --sleep-every 300 --gamma 1.2 --alpha-q 0.25 --n-dreams 320 \
  --k-bg 256 --k-mem-per-cycle 32 --k-max 512 --lambda-null 0.01 --lambda-kl 5.0 --seed 42 \
  --grad-ckpt --q-wake-steps 0 --rep-penalty 1.0 --no-ascii-question-filter --no-multi-starter \
  --out wonm-v2/reruns/zerobuf_smol_earlier.json

python3 wonm-v2/zerobuf_sleep_wonm.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --workdir wonm-v2/reruns \
  --methods v1_hard_c1,sleep_naive_free,sleep_zerobuf_contrastive,sleep_ortho_zerobuf_contrastive,sleep_prompted_upper \
  --n-total 900 --sleep-every 300 --gamma 1.5 --alpha-q 0.60 --q-wake-steps 1 --n-dreams 400 \
  --grad-ckpt --rep-penalty 1.15 --ascii-question-filter --multi-starter --k-bg 128 --k-mem-per-cycle 16 \
  --k-max 256 --lambda-null 0.01 --lambda-kl 5.0 --seed 42 --out wonm-v2/reruns/zerobuf_smol_upgraded.json
```

The earlier Qwen and SmolLM2 records omit the later decoding switches. Their commands use the current driver’s legacy-compatible settings. Both SmolLM2 records specify gradient checkpointing. For the Ortho arm, Sleep-2 kept lexical precision at Jaccard ≥0.40 rose from 17/105 (16.19%) to 55/110 (50.00%). Distinct real questions reached by any scored dream fell from 20/300 to 18/300. Endpoint Known F1 rose from 73.53% to 78.82%, NEW F1 fell from 64.69% to 59.84%, MMLU fell from 46.67% to 45.61% and KL rose from 0.01032 to 0.01870. The upgraded configuration retained 0 B of prompts and 1,282,984,032 auxiliary bytes. The comparison changes dreaming, decoding, Wake and basis settings together. [Earlier](results/zerobuf_sleep_smollm2-1.7b_n900_w300.json) · [Upgraded](results/zerobuf_v2_upgraded_smollm2-1.7b_n900.json)

Full 3-seed (`42, 123, 777`) Tuned Zero-Buffer (`SmolLM2-1.7B-Instruct`, `N = 900`, `137.9%` raw one-use cap, `W = 300`, 2 Sleeps, `gamma = 1.3`, `alpha_q = 0.30`, `q_wake_steps = 0`, `n_dreams = 320`, `rep_penalty = 1.15`, ASCII filter, multi-starter, `k_bg = 256`, `k_mem = 32`, `k_max = 512`, `lambda_null = 0.01`, `lambda_kl = 5.0`): across all three seeds, `sleep_zerobuf_contrastive` reaches `69.02 +/- 2.22%` NEW F1 and `45.73 +/- 2.81%` MMLU (`C3 97.98 +/- 1.05%`), while `sleep_ortho_zerobuf_contrastive` ranks `#1` of all 5 arms on Known-150 on `3/3` seeds at `83.76 +/- 1.73%` (`+7.27 pp` vs prompted control `76.49 +/- 1.25%` and `+4.95 pp` vs unprojected contrastive `78.81 +/- 1.81%`), attains the lowest zero-buffer Sleep KL (`0.00962 +/- 0.00085`), and breaks the capacity wall at `C3 98.08 +/- 0.17%` vs `18.45 +/- 1.76%` Hard Wake (trading `-2.68 pp` NEW F1 `66.34 +/- 1.31%` and `-1.52 pp` MMLU `44.21 +/- 0.93%` vs unprojected contrastive). Prompt retention is verified at `0 B` across all 36 checkpoint counters, 18 Sleep-event counters, and 12 endpoint summaries for the four prompt-free arms (Ortho controller aux state `1,754,935,392 B`, peak VRAM `5.06 GB`, elapsed `393.3 +/- 3.3 s`). [s42](results/zerobuf_v2_smollm2-1.7b_n900_s42.json) · [s123](results/zerobuf_v2_smollm2-1.7b_n900_s123.json) · [s777](results/zerobuf_v2_smollm2-1.7b_n900_s777.json)

```sh
for SEED in 42 123 777; do
  python3 wonm-v2/zerobuf_sleep_wonm.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --workdir wonm-v2/reruns \
    --methods v1_hard_c1,sleep_naive_free,sleep_zerobuf_contrastive,sleep_ortho_zerobuf_contrastive,sleep_prompted_upper \
    --n-total 900 --sleep-every 300 --gamma 1.3 --alpha-q 0.3 --q-wake-steps 0 --n-dreams 320 \
    --rep-penalty 1.15 --ascii-question-filter --multi-starter --k-bg 256 --k-mem-per-cycle 32 \
    --k-max 512 --lambda-null 0.01 --lambda-kl 5.0 --seed "$SEED" \
    --out "wonm-v2/reruns/zerobuf_smol_tuned_s${SEED}.json"
done
```

Wave 5B Past-the-Wall Qwen3-4B Ortho-ZeroBuf (`N = 1,800`, `154.81%` raw capacity past the `1,162`-fact Theorem 4 wall, `W = 300`, 6 cycles / 5 Sleeps, `seed = 42`, literal `0 B` prompts across all 24 checkpoints and 15 Sleep events of prompt-free arms): `v1_hard_c1` stalls at `t = 1,200` and collapses to `28.11%` NEW (`C6 = 6.23%`), while `sleep_ortho_zerobuf_contrastive` (`0 B + P_perp`, `bg_ratio = 0.000711`) sweeps all zero-buffer arms at `52.14%` NEW (`+24.03 pp` / `1.85x`), ties `#1` Known-150 of all 5 arms at `82.55%` (`+10.35 pp` above `442,402 B` prompted upper `72.20%`), leads 0-B MMLU (`72.98%`), and attains the lowest KL of all 4 Sleep arms (`0.01456`, `1.72x` below non-ortho contrastive `0.02503` and naive free `0.02498`, `2.16x` below prompted upper `0.03150`, peak VRAM `11.22 GB`, `2,826.7 s`, Ortho aux `2,907,115,152 B`). Non-ortho contrastive scores `49.26%` NEW vs `51.69%` naive free before adding `P_perp`. [Qwen3 N=1,800 archive](results/zerobuf_v2_upgraded_qwen_qwen3-4b_n1800.json)

```sh
python3 wonm-v2/zerobuf_sleep_wonm.py --model Qwen/Qwen3-4B --workdir wonm-v2/reruns \
  --methods v1_hard_c1,sleep_naive_free,sleep_zerobuf_contrastive,sleep_ortho_zerobuf_contrastive,sleep_prompted_upper \
  --n-total 1800 --sleep-every 300 --gamma 1.3 --alpha-q 0.3 --q-wake-steps 0 --n-dreams 480 \
  --rep-penalty 1.15 --ascii-question-filter --multi-starter --k-bg 128 --k-mem-per-cycle 16 \
  --k-max 256 --lambda-null 0.01 --lambda-kl 5.0 --seed 42 \
  --out wonm-v2/reruns/zerobuf_qwen_n1800.json
```

Wave 6D Controlled 2x2 Zero-Buffer Factorial Ablation (`SmolLM2-1.7B-Instruct`, `N = 900`, `137.9%` cap, `W = 300`, `seed = 42`, crossing `naive` vs `contrastive` by `unprojected` vs `ortho P_perp` at exact matched `K_retain = 160`, `120` steps/Sleep, `eff_lr = 0.0002124`, shared Sleep-1 pool, and literal `0 B` prompt payload): cells reach `64.73 / 63.73 / 66.34 / 63.44%` NEW F1 (`C3 97.13-98.54%` vs `18.43%` Hard Wake), with Contrastive main `+0.66 pp` NEW / `+1.89 pp` C1 / `+0.90 pp` C3 / `-8.32 pp` Known and Ortho `P_perp` main `+2.19 pp` Known (`naive_ortho #1 86.08%` vs `72.15%` prompted upper) / `+0.51 pp` C3 / `-1.95 pp` NEW / `-3.69 pp` MMLU (`df_error = 0` single seed, `all_parity_audits_passed = True`, peak VRAM `4.84-5.06 GB`). [Wave 6D s42](results/zerobuf_factorial_smollm2-1.7b_n900_s42.json) · [Wave 6D analysis](results/wave6d_zerobuf_factorial_analysis.json)

```sh
python3 wonm-v2/zerobuf_factorial_ablation.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --workdir wonm-v2/reruns \
  --n-total 900 --sleep-every 300 --seed 42 --out wonm-v2/reruns/zerobuf_factorial_smol_s42.json
python3 wonm-v2/analyze_wave6.py --only wave6d --out wonm-v2/results/wave6d_zerobuf_factorial_analysis.json
```

### Breakthrough C: Associative REM Sleep Cross-Cycle 2-Hop Synthesis

Three SmolLM2 seeds and two Qwen3 seeds reuse the same 80-item two-hop graph. The five runs yield 100 consolidated run-origin observations. REM vs NREM final EM totals were 89/100 vs 3/100 direct and 98/100 vs 1/100 on unseen paraphrases.

```sh
for SEED in 42 123 777; do
  python3 wonm-v2/rem_sleep_2hop.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --workdir wonm-v2/reruns \
    --methods lora_mb8,v1_wonm_no_sleep,nrem_sleep_only,rem_sleep_wonm \
    --sleep-lr 3e-4 --holdout-rem-chains 10 --seed "$SEED" --out "wonm-v2/reruns/rem_2hop_smol_s${SEED}.json"
done

for SEED in 42 123; do
  python3 wonm-v2/rem_sleep_2hop.py --model Qwen/Qwen3-4B --workdir wonm-v2/reruns \
    --methods lora_mb8,v1_wonm_no_sleep,nrem_sleep_only,rem_sleep_wonm \
    --sleep-lr 1e-4 --holdout-rem-chains 10 --seed "$SEED" --out "wonm-v2/reruns/rem_2hop_qwen_s${SEED}.json"
done
```

### Breakthrough D: Hardened Multi-File Coding Consolidation (`wonm_repo_sleep_v3_1.py`)

Qwen3-4B and SmolLM2-1.7B (equalized Phase 1/2 Wake parity, compute-matched NREM ablation, isolated pytest harness):

```sh
python3 wonm-v2/wonm_repo_sleep_v3_1.py --model Qwen/Qwen3-4B --workdir wonm-v2/reruns \
  --methods schema_sleep_code,nrem_sleep_code,wake_only_wonm \
  --wonm-steps 16 --stop-loss 0.012 --sleep-rank 64 --sleep-epochs 14 \
  --sleep-lr 1.5e-4 --lambda-kl 8.0 --seed 42 --out wonm-v2/reruns/repo_v31_qwen_linux.json

python3 wonm-v2/wonm_repo_sleep_v3_1.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --workdir wonm-v2/reruns \
  --methods schema_sleep_code,nrem_sleep_code,wake_only_wonm \
  --wonm-steps 16 --stop-loss 0.012 --sleep-rank 64 --sleep-epochs 14 \
  --sleep-lr 2e-4 --lambda-kl 5.0 --seed 42 --out wonm-v2/reruns/repo_v31_smol.json
```

### Pillar 4: Cross-Sleep Grounded 2-Hop and Knowledge Superseding

```sh
python3 wonm-v2/wonm_sleep_2hop_v2_1.py --model Qwen/Qwen3-4B --workdir wonm-v2/reruns --seed 42 --out wonm-v2/reruns/grounded_v21_qwen.json
for SEED in 42 43 44; do
  python3 wonm-v2/wonm_sleep_2hop_grounded_v2.py --model Qwen/Qwen3-4B --workdir wonm-v2/reruns --seed "$SEED" --sleep-lr 1e-4 --out "wonm-v2/reruns/grounded_qwen_s${SEED}.json"
  python3 wonm-v2/wonm_sleep_2hop_grounded_v2.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --workdir wonm-v2/reruns --seed "$SEED" --sleep-lr 3e-4 --out "wonm-v2/reruns/grounded_smol_s${SEED}.json"
done
```

### Pillar 5: Frontier 26B/30B MoE Sleep Consolidation

Requires a high-memory GPU or unified-memory accelerator (such as NVIDIA DGX Spark with 128 GB unified memory):

```sh
python3 wonm-v2/wonm_sleep_moe_v2.py --model Qwen/Qwen3-30B-A3B-Instruct-2507 --workdir wonm-v2/reruns \
  --n-total 1000 --sleep-every 250 --seed 42 --stress-slot-cap-frac 0.04 --out wonm-v2/reruns/moe_qwen_stress.json

python3 wonm-v2/wonm_sleep_moe_v2.py --model google/gemma-4-26B-A4B-it --workdir wonm-v2/reruns \
  --n-total 500 --sleep-every 125 --seed 42 --stress-slot-cap-frac 0.04 --out wonm-v2/reruns/moe_gemma_stress.json

python3 wonm-v2/wonm_sleep_moe_v2.py --model google/gemma-4-26B-A4B-it --workdir wonm-v2/reruns \
  --n-total 500 --sleep-every 125 --seed 42 --stress-slot-cap-frac 0.04 --kl-anchor-mode chat \
  --methods v2_sleep_moe_kl --out wonm-v2/reruns/moe_gemma_chat.json

python3 wonm-v2/wonm_sleep_moe_v2.py --model google/gemma-4-26B-A4B-it --workdir wonm-v2/reruns \
  --n-total 500 --sleep-every 125 --seed 42 --stress-slot-cap-frac 0.04 --kl-anchor-mode chat \
  --ortho-sleep --k-bg 128 --k-mem-per-cycle 24 --k-max 256 --lambda-null 0.01 \
  --methods v2_sleep_moe_kl --out wonm-v2/reruns/moe_gemma_chat_ortho.json

python3 wonm-v2/analyze_gemma4_ortho.py
```

On Gemma-4-26B-A4B-it (`N = 500`, seed 42), Wave 4B Chat-KL + Ortho-Sleep gains `+5.40 pp` Known-150 (`93.76%` vs `88.36%`), `+1.75 pp` MMLU (`84.21%` vs `82.46%`), and `1.40x` lower within-domain Chat-KL (`0.13425` vs `0.18851`, adapter `V_bg <= 2e-6` and `V_mem <= 4e-6`, stored BF16 `0.067-0.074` / `0.234-0.255`) while trading `-16.78 pp` NEW F1 (`58.76%` vs `75.54%`, still `+4.94 pp` over Raw-WT `53.82%`). Peak allocated VRAM was `59.10 GB` (`3,054.5 s`) vs `73.15 GB` (`2,542.2 s`), attributed to the blockwise `grouped_mm` + ortho-sleep runner rather than `--ortho-sleep` alone because peak VRAM already differed before Sleep #1 (`58.83` vs `73.15 GB`), and unedited chat PPL also differed (`2,031.659` vs `1,141.653`). [Wave 4B archive](results/wonm_sleep_moe_v2_gemma4-26b-a4b_n500_chat_ortho.json) · [Analysis](results/gemma4_ortho_analysis.json)

### Extended Benchmarks: 5-Arm CL Baselines, 3-Hop and 5-Schema REM, v3.2 Code Sleep, and Mechanistic Audit

1. Full 3-seed five-arm (`N = 1,000`, seeds `42, 123, 777`) and full 3-seed extreme-horizon three-arm (`N = 2,000`, `306.4%` raw capacity, 8 cycles, seeds `42, 123, 777`) continual learning and model editing head-to-head (`ewc_online`, `o_lora`, `replay_lora`, `seq_mlp_edit`, `v2_ortho_sleep_kl`): at `N = 2,000` across all 3 seeds, `v2_ortho_sleep_kl` achieves `97.08 +/- 0.12%` NEW F1 (`C1 94.75 +/- 1.72%`, `min(C1..C8) 94.41 +/- 1.23%`), `74.93 +/- 1.41%` Known-150, `84.57 +/- 0.87` PS-HMean, `14.770 +/- 0.099` PPL, and `0.01800 +/- 0.00132` KL (`22.70x` lower mean KL than O-LoRA `0.40854`, `2.08x` lower than Replay-LoRA `0.03743`, winning `24/24` pooled cycles `p = 1.19e-7` on KL, Known, PPL, and PS-HMean vs both baselines), while candidly averaging `44.09 +/- 1.65%` MMLU vs `45.85 +/- 1.46%` (`replay_lora`) and `45.73 +/- 3.87%` (`o_lora`). [N=2k s42](results/baselines_cl_head2head_smollm2-1.7b_n2000.json) · [s123](results/baselines_cl_head2head_smollm2-1.7b_n2000_s123.json) · [s777](results/baselines_cl_head2head_smollm2-1.7b_n2000_s777.json) · [Analysis](results/baselines_cl_analysis.json)

```sh
for SEED in 42 123 777; do
  python3 wonm-v2/baselines_cl_head2head.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --workdir wonm-v2/reruns \
    --n-total 1000 --sleep-every 250 --seed "$SEED" \
    --methods ewc_online,o_lora,replay_lora,seq_mlp_edit,v2_ortho_sleep_kl \
    --out "wonm-v2/reruns/baselines_smol_n1000_s${SEED}.json"
done

for SEED in 42 123 777; do
  python3 wonm-v2/baselines_cl_head2head.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --workdir wonm-v2/reruns \
    --n-total 2000 --sleep-every 250 --seed "$SEED" \
    --methods o_lora,replay_lora,v2_ortho_sleep_kl \
    --out "wonm-v2/reruns/baselines_smol_n2000_s${SEED}.json"
done

python3 wonm-v2/analyze_baselines_cl.py
```

2. **Recursive three-hop REM and Corollary 5.1.** On one SmolLM2 seed-42 graph, the loose and tight Sleep-3 gates admitted 14/75 and 0/75 distractors, with joint precision 20/40 and 16/17. The paired McNemar `p = 1.22e-4` is for these two full recipes. Consolidated recall fell from 20/20 to 16/20. All 16 accepted consolidated syntheses were exact. Final tight A→D EM was 16/20 on each phrasing, allowing **13–16 final hits among the 16 accepts** per phrasing. Final A→C direct EM rose from 16/30 to 19/30 across recipes. [GPU counts and identifiability](NEURIPS_BESTPAPER_AUDIT.md#theorem-5-depth-3-ancestral-margin-addendum)

Raising the ancestral margin from 1.0 to 3.0 removed 10/10 exact distractor leaf copies from the candidate pool before leaf filtering. At fixed leaf margin 5.5 and entropy ceiling 0.25, false accepts fell from 6/75 to 0/75 at the same 16/20 retained. At margin 1.0 any rule using only the observed leaf signatures and retaining 16/20 has a floor of 3/75. Of the same 42 leaf settings, 0/42 at 1.0 and 26/42 at 3.0 had both zero observed FCR and ≥90% joint precision. The grid reuses pre-update proposals. Only the two deployed runs have final EM. Cross-family Wave 5C replication on `Qwen/Qwen3-4B` (`s42`, same Corollary 5.1 tight gate, `--sleep-lr 1e-4`) reaches `85.0%` (`17/20`) consolidated Direct A→D EM and `80.0%` (`16/20`) Unseen Paraphrase EM vs `0.0%` (`0/20`) step-matched NREM and Wake-only (exact paired McNemar `17:0` `p = 1.53e-5` Direct, `16:0` `p = 3.05e-5` Para, `0/10` held-out), Sleep-3 FCR `2/75` (`2.67%`, `0/25` hard-pact and code), precision `17/21` (`80.95%`), exact KL `0.00888 < 0.00901` NREM (`16.17x` below LoRA `0.14359`), PPL `19.221`, MMLU `71.93%`, `10.27 GB` VRAM, and `1,379.1 s`. [Wave 5C Qwen3-4B](results/rem_sleep_3hop_qwen_qwen3-4b_thm5_s42.json)

```sh
python3 wonm-v2/rem_sleep_3hop.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --workdir wonm-v2/reruns \
  --sleep-lr 3e-4 --seed 42 --out wonm-v2/reruns/rem_3hop_loose.json
python3 wonm-v2/rem_sleep_3hop.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --workdir wonm-v2/reruns \
  --rem3-min-margin 5.5 --rem3-max-entropy 0.25 --rem3-min-hop2-margin 3.0 \
  --sleep-lr 3e-4 --seed 42 --out wonm-v2/reruns/rem_3hop_tight.json
python3 wonm-v2/rem_sleep_3hop.py --model Qwen/Qwen3-4B --workdir wonm-v2/reruns \
  --rem3-min-margin 5.5 --rem3-max-entropy 0.25 --rem3-min-hop2-margin 3.0 \
  --sleep-lr 1e-4 --seed 42 --out wonm-v2/reruns/rem_3hop_qwen_tight.json
python3 wonm-v2/analyze_theorem5_depth3.py --loose wonm-v2/reruns/rem_3hop_loose.json \
  --tight wonm-v2/reruns/rem_3hop_tight.json --out wonm-v2/reruns/depth3_ablation.json
```

3. **Five-schema natural-language REM.** The archived SmolLM2-1.7B seed-42 run used five supplied relation probes, uniform Wake `top_k=512`, and Sleep LR `3e-4`. The router chose the correct schema on 15/20 eligible linked origins. It accepted 8/70 probes with 8/8 joint precision, 8/20 recall (40%) and 0/50 observed FCR. Eligible strict direct and unseen-paraphrase A→C EM each reached 4/20 (20%). Accepted-only direct/paraphrase EM was 3/8 and 4/8, held-out 1/10 each. LoRA, Wake and NREM each scored 0/20 on eligible paraphrases. Only NREM matched REM’s dream rows and optimizer steps. Final REM vs NREM Known F1 was 82.55% vs 79.23% (LoRA 25.81%), MMLU 41.75% vs 44.21%, PPL 14.549 vs 14.590 and KL 0.01020 vs 0.00955. Cross-family Wave 5F on `Qwen/Qwen3-4B` (`s42`, single default `--sleep-lr 2e-4`) stays strictly fail-closed at `0.0%` FCR (`0/50`), recalls `3/20` bridges during Sleep-2 discovery, admits `3` linked proposals with `2/20` jointly exact chains (`2/3` [`66.7%`] precision), and reaches `66.7%` (`2/3`) Direct and Unseen Paraphrase EM on consolidated chains vs `0.0%` (`0/20`) matched NREM and Wake-only (`0/10` held-out, eligible-20 `15.0%` Direct `p = 0.25` / `10.0%` Para `p = 0.50`, KL `0.04938` vs `0.05969` NREM, MMLU `72.28%` tied). At final evaluation, Hop-1 `A->B` EM was `5/30` (`16.67%`) across REM, NREM, and LoRA alike, while during Sleep-2 discovery the router recalled `3/20` bridges and admitted `2/20` jointly exact chains (`2/3` precision), and this single learning-rate setting cannot establish the cause. [Five-schema SmolLM2 s42](results/rem_sleep_natural_5schema_smollm2-1.7b_s42.json) · [Wave 5F Qwen3-4B](results/rem_sleep_natural_5schema_qwen_qwen3-4b_s42.json)

```sh
python3 wonm-v2/rem_sleep_natural_multihop.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --workdir wonm-v2/reruns \
  --arms lora_mb8,v1_wonm_no_sleep,rem_sleep_wonm,nrem_sleep_only --top-k 512 --sleep-lr 3e-4 \
  --seed 42 --out wonm-v2/reruns/rem_natural_5schema_smol_s42.json

python3 wonm-v2/rem_sleep_natural_multihop.py --model Qwen/Qwen3-4B --workdir wonm-v2/reruns \
  --arms lora_mb8,v1_wonm_no_sleep,rem_sleep_wonm,nrem_sleep_only --top-k 512 --sleep-lr 2e-4 \
  --seed 42 --out wonm-v2/reruns/rem_natural_5schema_qwen_s42.json
```

4. **Hardened Signature-Verified Multi-File Code Schema Sleep v3.2 (`wonm_repo_sleep_v3_2.py`, Wave 5A).** On `Qwen/Qwen3-4B` (seed 42, AST + signature + attribute admission gate, exact step/row match `182`/`196` optimizer steps and `73`/`83` rows/epoch), Schema-Sleep v3.2 passes `6/12` (`50.0%`) unseen task-phase evaluations vs `1/12` (`8.3%`) for exact step-matched NREM and `1/12` (`8.3%`) for Wake-only (`6.0x`: Phase 1 `4/6` [66.7%] vs `1/6` [16.7%], Phase 2 `1/2` [50.0%] migration at `100.0%` zero-stale symbols and `1/4` [25.0%] sibling vs `0/6` controls), with HumanEval `90.0%` -> `87.5%` (`100%` base pass retention vs `82.5%` base), WikiText KL `0.00320` -> `0.00481` (vs `0.00380` -> `0.00513` NREM), paired McNemar `p = 0.0625` pooled (`5:0`) and `p = 0.25` repo-clustered over 6 repos, `101/101` AST/signature replay parity, and zero held-out leakage across recorded training inputs (`SmolLM2-1.7B` v3.2 passed `0/12` unseen across all arms while Schema reached `100.0%` sibling import / `83.5%` symbol recall). [Qwen3 v3.2](results/repo_sleep_v3_2_qwen_qwen3-4b.json) · [SmolLM2 v3.2](results/repo_sleep_v3_2_smollm2-1.7b.json)

```sh
python3 wonm-v2/wonm_repo_sleep_v3_2.py --model Qwen/Qwen3-4B --workdir wonm-v2/reruns \
  --wonm-steps 16 --stop-loss 0.012 --sleep-rank 64 --sleep-epochs 14 \
  --sleep-lr 2e-4 --lambda-kl 5.0 --dream-candidates 3 --ortho-sleep \
  --methods schema_sleep_code,nrem_sleep_code,wake_only_wonm --seed 42 \
  --out wonm-v2/reruns/repo_v32_qwen.json
```

5. **Cross-backbone weight geometry and norm-matched causal MLP replacement (SmolLM2 3-seed + Wave 5D Qwen3-4B).** On SmolLM2-1.7B (`s42`), weight geometry reports `89.94°` vs `59.20°` mean minimum principal angles for intended updates and stored in-sketch energy fractions of `0.00246` vs `0.1270` (`51.7x` lower). Across all three SmolLM2 seeds (`s42, s123, s777`, `60` consolidated rows / `56` intact), replacing Late MLPs `L17-24` dropped whole-answer EM by `-66.7 +/- 7.6 pp` (`40/56` broken) vs `0.0 +/- 5.0 pp` (`0/56` net lost) for Frobenius-norm-matched Non-Late controls and `-1.7 +/- 2.9 pp` (`1/56` net lost) for Same-Width 8-layer controls (`40x` causal concentration, per-seed McNemar `p <= 4.88e-4`, pooled `40:0` nominal `p = 1.82e-12`, origin-cluster sign-flip `p = 5.96e-8` over `29` distinct origins, and `90/90` all-24-MLP match to NREM). Cross-backbone Wave 5D replication on `Qwen/Qwen3-4B` (`s42`, 36 layers / 108 MLP projections, BF16, `--sleep-lr 1e-4`) confirms pre-merge orthogonality within `0.12 deg` across all 108 projections (mean `89.96 deg`, min `89.88 deg`, `bg_energy_frac 1.25e-7`) at matched update Frobenius norm `6.754` vs `6.870`, yielding `5.69x` lower post-BF16 background leakage (`1.360%` vs `7.735%`) and `13.8x-14.2x` lower leading-32 cosine overlap (`88.40 deg` vs `67.18 deg`). On 36-layer causal REM MLP patching (`16/20` intact consolidated, `16/16` reinforced), Late MLPs `L25-36` drop consolidated accuracy from `16/20` to `3/20` (net loss of `13`: `14` lost, `1` gained, `-65.0 pp`, held-out `0/10 -> 1/10`) and break `14/16` (`-87.5%`) reinforced vs `16/20` retained (`0/16` broken) for the 12L same-width non-late control (`21.23%` Frobenius norm mismatch, McNemar `14:0` `p = 1.22e-4` reinforced / `14:1` `p = 9.77e-4` consolidated), `0/16` middle `L13-24`, `1/16` early `L1-12`, and `11/20` retained (`5/16` [`-31.25%`] broken) for the unrestricted 22L norm-matched non-late control (`0.00521%` norm mismatch, McNemar `9:0` `p = 3.91e-3` reinforced), while all-36 replacement matches NREM `16 -> 0` and logit-lens relative to matched NREM peaks at `L35` (`+5.59` nats `C`) and `L36` (`-4.59` nats `B`). [s42 controls](results/mechanistic_audit_smollm2-1.7b_v2_controls.json) · [s123](results/mechanistic_audit_smollm2-1.7b_v2_controls_s123.json) · [s777](results/mechanistic_audit_smollm2-1.7b_v2_controls_s777.json) · [Wave 5D Qwen3 REM](results/mechanistic_audit_rem_qwen3-4b.json) · [Wave 5D Qwen3 weights](results/mechanistic_audit_weights_qwen3-4b.json)

```sh
for SEED in 42 123 777; do
  python3 wonm-v2/mechanistic_weight_audit.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct \
    --part both --seed "$SEED" --epochs 5 --bg-rank 256 --lambda-null 0.01 \
    --dense-spectrum --sleep-lr 3e-4 --out "wonm-v2/reruns/mechanistic_smol_s${SEED}.json"
done

python3 wonm-v2/mechanistic_weight_audit.py --model Qwen/Qwen3-4B \
  --part rem --seed 42 --epochs 5 --bg-rank 256 --lambda-null 0.01 \
  --dense-spectrum --sleep-lr 1e-4 --out wonm-v2/reruns/mechanistic_qwen_rem.json

python3 wonm-v2/mechanistic_weight_audit.py --model Qwen/Qwen3-4B \
  --part weights --seed 42 --epochs 5 --bg-rank 256 --lambda-null 0.01 \
  --dense-spectrum --sleep-lr 1e-4 --out wonm-v2/reruns/mechanistic_qwen_weights.json
```

### Wave 6 Experiments: Controlled 2x2 Zero-Buffer Factorial (6D), Cross-Epoch Donor Intervention (6A), and MQuAKE-Remastered (6B)

1. **Wave 6D: Controlled 2x2 Zero-Buffer Factorial Ablation (`zerobuf_factorial_ablation.py`).** Crosses `naive` vs `contrastive` selection by `unprojected` vs `ortho P_perp` projection at exact matched `K_retain = 160`, `120` optimizer steps/Sleep, `eff_lr = 0.0002124`, shared Sleep-1 candidate pool, and literal `0 B` stored prompt payload (`analyze_wave6.py --only wave6d` verifies parity and 2x2 contrasts). [SmolLM2 s42](results/zerobuf_factorial_smollm2-1.7b_n900_s42.json) · [Wave 6D analysis](results/wave6d_zerobuf_factorial_analysis.json)

```sh
python3 wonm-v2/zerobuf_factorial_ablation.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct \
  --workdir wonm-v2/reruns --n-total 900 --sleep-every 300 --n-dreams 320 --k-retain 160 \
  --seed 42 --out wonm-v2/reruns/zerobuf_factorial_smol_s42.json

python3 wonm-v2/analyze_wave6.py --only wave6d --out wonm-v2/results/wave6d_zerobuf_factorial_analysis.json
```

2. **Wave 6A: Clean-Process Cross-Epoch Donor Weight-Swap Intervention (`cross_epoch_donor_rem.py`).** Tests Theorem 7 & 9 weight-channel identification (strictly scoped to keyed recall under the fixed relation schema) across independent worlds (`intact_rem`, `matched_nrem`, `donor_swap_rem`, `erased_base_rem`, `replay_lora`) with SHA-256-verified clean-process checkpoint handoffs from Epoch 1 through Cycle 5 (`+750` unrelated TriviaQA writes). **Confirmatory 8-World `SmolLM2-1.7B` (`v1.3`, `8` fresh unseen worlds = `96` chains, `0` pilot overlap, `5/5` pooled prespecified gates passed):** `intact_rem` reaches `86.5%` (`83/96`) C2 -> `71.9%` (`69/96`) C5 direct (`83.13%` [`69/83`] pooled survival, noting Worlds 2, 3, and 5 miss `80%` individually), `donor_swap_rem` shifts to `83.3%` (`80/96`) C2 -> `78.1%` (`75/96`) C5 donor vs `0/96` original (`92.50%` [`74/80`] survival, KL `0.01219` = `1.76x` below `replay_lora` `0.02147`, MMLU `45.44%`), paired same-origin arm-switching hits `70/96` C2 D, `57/96` C2 P, `54/96` C5 D (`54/70` survival), and `35/96` C5 P with `0` reverse flips (`8/8` worlds exact sign `p = 0.0078125`), and all 3 controls score `0/96` C5 direct (`erased_base_rem` `3/96` valid legal endpoints -> `0.26%` free-answer null vs `8.33%` forced-choice / `13.33%` tol). Mandatory disclosures: `donor_swap_rem` emitted spurious in-world endpoints on `60/96` (`62.5%`) C5 direct decoys (`49/96` [`51.0%`] `intact_rem`), `4/5` gates are item-level verified whereas Known-150 (`77.30%` vs `99.28%` base), MMLU, and KL reproduce from saved per-world checkpoint scores, and four Sleep arms match on Sleep target tokens (`147,052`) / steps (`5,120`) while `replay_lora` (`72,224` tok / `2,040` steps) is not resource-matched. Paired 8-world `Qwen3-4B` `v1.3` is running alongside the archived `v1.2` 1-world pilots (`SmolLM2` `7/12` C2 / `2/12` D & `5/12` P C5, `Qwen3-4B` `6/12` C2 / `5/12` C5 donor, `83.3%` [`5/6`] survival, `11.07x` lower KL than `replay_lora` `0.00992` vs `0.10980`, `0/12` all controls at C5). Once `results/cross_epoch_donor_qwen3_4b_8worlds_v13.json` lands, run `make -C wonm-v2 fold-wave6a` to regenerate figures, analyses, manifest, project page, and strict claims in one command. [SmolLM2 8-world v1.3](results/cross_epoch_donor_smollm2_1_7b_8worlds_v13.json) · [SmolLM2 pilot](results/cross_epoch_donor_smollm2_1_7b_pilot_v12.json) · [Qwen3 pilot](results/cross_epoch_donor_qwen3_4b_pilot_v12.json) · [Wave 6E 24-repo Sleep-Code v4 (`4/48` REM vs `2/48` AST-NREM, inconclusive `p = 0.6875`, `+31.35%` REM token exposure, `0/48` Wake/Base)](results/sleep_code_v4_qwen3_4b_24repos.json)

```sh
python3 wonm-v2/cross_epoch_donor_rem.py --model Qwen/Qwen3-4B --worlds 8 \
  --arms intact_rem,matched_nrem,donor_swap_rem,erased_base_rem,replay_lora \
  --batch 2 --ridge 0.01 --out wonm-v2/reruns/cross_epoch_donor_qwen3_8w.json

python3 wonm-v2/analyze_wave6.py --only wave6a
```

3. **Wave 6B: Real-World Multi-Hop Factual Edit Blind Propagation on MQuAKE-Remastered (`prepare_mquake_blocks.py` + `mquake_real_rem.py`).** First verify (or rebuild) the SHA-256-sealed disjoint block bundle (`data/mquake_blocks_v1.json`, packaged verbatim in curated standard and anonymous release bundles: `1` dev calibration block + `8` test blocks x `12` edits = `96` sealed test edits, `48` temporal + `48` counterfactual, with `14` snapshot-audit flagged test origins and `31/48` post-April-2021 vs `17/48` pre-April-2021 temporal starts), then run dev calibration before evaluating the 8 sealed test blocks (`--blocks 0,1,2,3,4,5,6,7 --calibration ... --exploratory`). Note that `--batch 1` matches the archived SmolLM2 calibration and 8-block sweep, while `--batch 4` matches the archived Qwen3-4B calibration and 8-block sweep (changing `--batch` changes calibration), source-only test invocations require `--exploratory`, and Qwen3-4B dev calibration selected `replay_lora` while SmolLM2-1.7B dev calibration selected `iterative_self_edit`. On the exploratory 8-block sealed `SmolLM2-1.7B` test set (`results/mquake_smollm2_1p7b_8blocks_v11.json`), REM and `matched_nrem` matched exactly on `19,405` supervised update tokens and `1,518` optimizer steps (`16,993` Sleep target tokens and `1,024` Sleep steps, while Sleep input exposures were `164,352` vs `153,528` tokens): `rem_sleep_wonm` reached `66.7%` (`64/96`) Both-Para EM vs `14.6%` (`14/96`) `matched_nrem` (`+52.08 pp`, `8W/0T/0L`, `p = 0.0078`, Holm `p = 0.0156`), Locality `48/96` (`50.0%`) vs `51/96` (`53.1%`, both retaining `19/22` base-correct locality answers), `77.1%` (`37/48`) Temporal (`77.4%` [`24/31`] post-April-2021 vs `76.5%` [`13/17`] pre-April-2021), `56.2%` (`27/48`) CF, `67.1%` (`55/82`) unflagged subset, `97.9%` 1-Hop, and the lowest foil damage of all 6 edited arms (`2/96 = 2.08%` lost foil origins and `2/9 = 22.22%` lost base-correct foil answers, `77/96 = 80.21%` `foil_false_change_rate`), beating `wake_only` (`12.5%`, `8W/0T/0L`), `replay_lora` (`34.4%`, `+32.29 pp` EM `p = 0.031`, `+19.79 pp` Loc `p = 0.016`), and `memit_port` (`0.0%`, `8W/0T/0L`), while against `iterative_self_edit` (`57/96 = 59.4%` EM, `33/96 = 34.4%` Loc) the `+7.29 pp` EM gain missed the frozen `10 pp` primary gate (CI `[-5.21, +17.71] pp`, Holm `p = 0.453125`) while achieving `+15.62 pp` Locality (`p = 0.031`) at `63.9x` smaller `37.8 MB` contrastive reference bytes. On the exploratory 8-block sealed `Qwen/Qwen3-4B` test set (`results/mquake_qwen3_4b_8blocks_v11.json`, `--batch 4`), REM and `matched_nrem` matched exactly on `19,348` supervised update tokens and `1,532` optimizer steps (`17,015` Sleep target tokens and `1,024` Sleep steps, while Sleep input exposures were `182,713` vs `169,532` tokens): `rem_sleep_wonm` reached `53.1%` (`51/96`) Both-Para EM (`58.3%` Mean) vs `11.5%` (`11/96`) `matched_nrem` (`+41.67 pp`, `8W/0T/0L` undefeated, `p = 0.0078`, 2-comp primary Holm `p = 0.0156`), Locality `42/96` (`43.8%`, `40/46` base-correct retained) vs `45/96` (`46.9%`, `41/46` retained) `matched_nrem`, `70.8%` (`34/48`) Temporal (`74.2%` [`23/31`] post-April-2021 vs `64.7%` [`11/17`] pre-April-2021), `35.4%` (`17/48`) CF, `52.4%` (`43/82`) unflagged subset, `93.8%` (`90/96`) 1-Hop, and `7/96` lost foil origins (`9/31` [`29.0%`] lost base-correct foil answers vs `25/31` [`80.6%`] for `replay_lora`, `66/96` `foil_false_change_rate`), beating `wake_only` (`6.2%`, `+46.88 pp`, `8W/0T/0L`) and `memit_port` (`0.0%`, `+53.12 pp`, `8W/0T/0L`). Against Qwen dev champion `replay_lora` (`40/96 = 41.7%` EM, `39/96 = 40.6%` Loc), REM led by `+11.46 pp` (`6W/1T/1L`, `p = 0.125`, missed composite gate) with `+3.12 pp` Locality (`5W/2T/1L`, `p = 0.219`) and `2.78x` fewer lost base-correct foils (`9/31` vs `25/31`). Against `iterative_self_edit` (`64/96 = 66.7%` EM, `33/96 = 34.4%` Loc), REM gained `+9.38 pp` Locality (`42/96` vs `33/96`, `6W/0T/2L`, `p = 0.289`) and `+6.25 pp` Temporal (`34/48` vs `31/48`) at `113.8x` smaller `47.3 MB` contrastive reference bytes (vs `5,379.2 MB` dense snapshot), while trading `-33.33 pp` CF (`17/48` vs `33/48`) and `-13.54 pp` overall EM (`1W/3T/4L`, `p = 0.375`). In the joint 8-block Dual-Family Meta-Analysis (`96` distinct edits x `2` families = `192` model-by-edit observations, resampled jointly across the 8 shared blocks after verifying each family independently against the canonical `data/mquake_blocks_v1.json` seal and 12-item per-block origin/stratum membership), REM sweeps `8W/0T/0L` (`16/16` model-by-block wins) against `matched_nrem` (`+46.88 pp`, CI `[+39.06, +53.65] pp`, 5-comp Holm `p = 0.0391`), `wake_only` (`+50.52 pp`, Holm `p = 0.0391`), and `memit_port` (`+59.90 pp` EM & `+11.98 pp` Loc, both Holm `p = 0.0391`), leads `replay_lora` by `+21.88 pp` EM and `+11.46 pp` Loc (`7W/0T/1L`, `p = 0.0703`), and trades `-3.12 pp` EM (`p = 1.0`, Temp `+11.46 pp`, CF `-17.71 pp`) for `+12.50 pp` Loc (`7W/0T/1L`, `p = 0.0703`) vs `iterative_self_edit`. `analyze_wave6.py --only all` verifies canonical bank alignment and outputs all three transparent Wikidata strata (`[A]` full, `[B]` unflagged subset, `[C]` post/pre-April-2021) plus per-model and joint dual-family block-level EM and Locality sign tests. [SmolLM2 8-block](results/mquake_smollm2_1p7b_8blocks_v11.json) · [Qwen3 8-block](results/mquake_qwen3_4b_8blocks_v11.json) · [Dual-Family analysis](results/wave6b_mquake_dual_8blocks_analysis.json)

```sh
python3 wonm-v2/prepare_mquake_blocks.py --check

python3 wonm-v2/mquake_real_rem.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --blocks dev --batch 1 \
  --out wonm-v2/reruns/mquake_smollm2_1p7b_dev_v11.json

python3 wonm-v2/mquake_real_rem.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --blocks 0,1,2,3,4,5,6,7 --batch 1 \
  --calibration wonm-v2/reruns/mquake_smollm2_1p7b_dev_v11.json --exploratory \
  --out wonm-v2/reruns/mquake_smollm2_1p7b_8blocks_v11.json

python3 wonm-v2/mquake_real_rem.py --model Qwen/Qwen3-4B --blocks dev --batch 4 \
  --out wonm-v2/reruns/mquake_qwen3_4b_dev_v11.json

python3 wonm-v2/mquake_real_rem.py --model Qwen/Qwen3-4B --blocks 0,1,2,3,4,5,6,7 --batch 4 \
  --calibration wonm-v2/reruns/mquake_qwen3_4b_dev_v11.json --exploratory \
  --out wonm-v2/reruns/mquake_qwen3_4b_8blocks_v11.json

python3 wonm-v2/analyze_wave6.py --only all --out wonm-v2/results/wave6b_mquake_dual_8blocks_analysis.json
```

---

## 4. Recorded hardware measurements

The seed-42 SmolLM2 five-schema run recorded 4.77 GB peak VRAM in both Sleep arms, with 203.4 s elapsed for REM and 173.8 s for NREM. At 5,000 facts on SmolLM2, Ortho-Sleep recorded 4.68 GB and soft rollover 4.35 GB. At 10,000 facts on Qwen3-4B (`860.08%` raw cap, 20 cycles), Ortho-Sleep recorded 10.57 GB peak VRAM and 13,424.4 s elapsed vs 10.27 GB and 7,596.7 s for soft rollover. Wave 5D Qwen3-4B mechanistic audits recorded `9.50 GiB` (`10.20 GB`) peak allocated VRAM for 36-layer causal REM patching and `9.79 GiB` (`10.51 GB`) for 108-projection weight orthogonality on an NVIDIA GB10. On Gemma-4-26B-A4B-it (`N = 500`), Wave 4B Chat-KL + Ortho-Sleep recorded `59.10 GB` peak allocated VRAM and `3,054.5 s` elapsed vs `73.15 GB` and `2,542.2 s` for unprojected Chat-KL (because peak VRAM already differed before Sleep #1 at `58.83` vs `73.15 GB`, the `59.10 GB` footprint is attributed to the blockwise `grouped_mm` + ortho-sleep runner rather than `--ortho-sleep` alone). Across 3 seeds of the 5-arm `N = 1,000` SmolLM2 showdown, wall-clock runtimes averaged 531.5 +/- 0.7 s for Ortho-Sleep (`4.97 GB`), 1,392.7 +/- 22.8 s for EWC (`4.25 GB`), 441.4 +/- 2.4 s for MEMIT (`4.19 GB`), 357.2 +/- 1.7 s for Replay-LoRA (`4.37 GB`), and 206.2 +/- 0.7 s for O-LoRA (`4.18 GB`). These are per-run measurements. Model size, architecture, batch, software and hardware affect memory and elapsed time. [Five-schema archive](results/rem_sleep_natural_5schema_smollm2-1.7b_s42.json) · [SmolLM2 horizon](results/ortho_sleep_smollm2-1.7b_n5000_head2head.json) · [Qwen3 10k horizon](results/wonm_ortho_sleep_v2_qwen_qwen3-4b_n10000_tuned.json) · [Wave 5D Qwen3 REM](results/mechanistic_audit_rem_qwen3-4b.json) · [Wave 5D Qwen3 weights](results/mechanistic_audit_weights_qwen3-4b.json) · [Gemma-4 Wave 4B](results/wonm_sleep_moe_v2_gemma4-26b-a4b_n500_chat_ortho.json)

---

## 5. Manifest Coverage and Audit Trail

The manifest indexes all archived result JSONs and derived analyses (`baselines_cl_analysis.json`, `gemma4_ortho_analysis.json`, `master_significance_summary.json`, `n10k_horizon_analysis.json`, `natural_5schema_3seed_audit.json`, `sensitivity_roc_audit.json`, `statistical_significance_audit.json`, `theorem5_depth3_ablation.json`, `wave6b_mquake_dual_8blocks_analysis.json`, `wave6b_mquake_smollm2_8blocks_analysis.json`, and `wave6d_zerobuf_factorial_analysis.json`). SHA-256 and byte length verify file identity. They cannot validate the CLI or reproduce training. Use the five-schema command above (`--arms` with `--sleep-lr 3e-4`), the explicit SmolLM2 and Wave 5C Qwen3 three-hop commands, the 3-seed SmolLM2 `N = 5,000` command, the tuned Qwen3 `N = 10,000` command, the Wave 4B Gemma-4 Chat-Ortho command, the Wave 5B Qwen3 `N = 1,800` Zero-Buffer command, the 3-seed mechanistic command, the 3-seed `N = 1,000` / `N = 2,000` CL baseline commands, and the Wave 6D / 6A / 6B commands for those records. Refer to each run’s configuration and to the numerical and split-specific checks when interpreting its results. [Manifest](ARTIFACT_MANIFEST.json) · [Master significance](results/master_significance_summary.json) · [Camera-ready audit](NEURIPS_BESTPAPER_AUDIT.md)
