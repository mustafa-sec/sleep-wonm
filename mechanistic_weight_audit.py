"""Paired weight and direct-prompt readouts for WONM.

CPU: python mechanistic_weight_audit.py --self-test
CUDA BF16 (torch, numpy, transformers, accelerate, datasets):
    python mechanistic_weight_audit.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct
    python mechanistic_weight_audit.py --model Qwen/Qwen3-4B --lambda-null 0

Weights: train the production Ortho controller twice from the same woken state,
with identical anchors, dreams and seed, toggling only its ridge projection.
Measure the intended low-rank merge and the actual stored update relative to
the cycle-start weights (Sleep first unwinds the sparse Wake write).
REM: one shared NREM-1 and Wake-2 checkpoint, two Sleep-2 branches, then
individual MLP replacements in the REM model with their matched NREM weights.
The optional schema-1 rem.causal_mlp_patching section records whole-answer
generations under early, middle, late, all-MLP and norm-matched replacements.
Norm controls use the stored REM/NREM MLP differences before intervention.
All layer logits/ranks concern the first contextual continuation token.
Greedy exact match evaluates the whole answer. The C margin compares that
first token to the strongest distinct pact onset on the same direct prompt.
Positive replacement effects measure the contribution in this fitted context.
Residual-stream logit lenses alone do not identify a unique circuit.

Full mode writes a JSON report beside the other results. The model and
WikiText must be locally cached or downloadable. Use --part to run either
experiment separately. The default includes full spectra of the stored BF16
weight differences. --no-dense-spectrum skips those large decompositions.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
from bisect import bisect_left
from contextlib import contextmanager, ExitStack
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import torch

import ortho_sleep_wonm as ortho
import sys
import resource
import rem_sleep_2hop as rem
import wonm_sleep_v2 as wake


def plane_metrics(s, rows, bg, rank_tol):
    """rows contains orthonormal input-space right singular vectors, largest first."""
    total = s.square().sum().item()
    rank = int((s > s[0] * rank_tol).sum()) if s.numel() else 0
    cross = rows[:rank] @ bg.T
    cosines = torch.linalg.svdvals(cross).clamp(max=1) if cross.numel() else s[:0]
    return {
        "singular_values": s.tolist(),
        "relative_rank_tolerance": rank_tol,
        "effective_rank": rank,
        "principal_cosines": cosines.tolist(),
        "principal_angles_deg": cosines.acos().rad2deg().tolist(),
        "frobenius_sq": total,
        "bg_energy_fraction": ((s[:, None] * (rows @ bg.T)).square().sum().item() / total
                               if total else None),
    }


@torch.no_grad()
def factor_geometry(b, a, bg):
    # QR of both factors reduces the SVD to at most adapter rank squared.
    # Transferring the thin factors to CPU keeps FP64 work off the accelerator.
    b, a, bg = (x.detach().to(device="cpu", dtype=torch.float64) for x in (b, a, bg))
    _, rb = torch.linalg.qr(b, mode="r")
    qa, ra = torch.linalg.qr(a.T, mode="reduced")
    _, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
    return plane_metrics(s, vh @ qa.T, bg, 1e-6)


@torch.no_grad()
def dense_geometry(delta, bg, leading_rank=None):
    driver = "gesvd" if delta.is_cuda else None
    _, s, vh = torch.linalg.svd(delta, full_matrices=False, driver=driver)
    bg = bg.to(delta)
    metrics = plane_metrics(s, vh, bg, 1e-6)
    if leading_rank is not None:
        r = min(leading_rank, metrics["effective_rank"])
        # The rounded matrix can have nearly full rank. Also compare the
        # leading plane at the fitted adapter rank, separately from that tail.
        cosines = torch.linalg.svdvals(vh[:r] @ bg.T) if r else s[:0]
        metrics["leading_rank"] = r
        metrics["leading_principal_cosines"] = cosines.clamp(max=1).tolist()
    return metrics


@contextmanager
def observe_merges(ctrl, dense):
    """Intercept the production commit and measure one projection at a time."""
    modules = {}
    for i, layer in enumerate(ctrl.layers):
        for name, mod in zip(("gate", "up", "down"), wake.get_mlp_projections(layer)):
            basis = (ctrl.bases_dn if name == "down" else ctrl.bases_in)[i]
            modules[id(mod)] = (i + 1, name, basis)
    records = []
    original = ortho._OrthoLowRankLinearAdapter.merge_into_base

    @torch.no_grad()
    def measured(adapter, *args, **kwargs):
        i, name, basis = modules[id(adapter.base)]
        bg = basis.V_bg
        intended = factor_geometry(adapter.lora_B, adapter.projected_A(), bg)
        before = adapter.base.weight.detach().float().clone()
        ret = original(adapter, *args, **kwargs)
        actual = adapter.base.weight.float() - before
        energy = actual.square().sum().item()
        protected = (actual @ bg.to(actual).T).square().sum().item()
        stored = {"frobenius_sq": energy, "bg_energy_fraction": protected / energy if energy else None}
        if dense:
            stored.update(dense_geometry(actual, bg, intended["effective_rank"]))
        records.append({"layer": i, "projection": name, "bg_singular_values": basis.S_bg.tolist(),
                        "adapter": intended, "stored": stored})
        return ret

    with patch.object(ortho._OrthoLowRankLinearAdapter, "merge_into_base", measured):
        yield records
    if len(records) != len(modules):
        raise RuntimeError("Missing Sleep merge observations")


def fork_controller(ctrl):
    # The branches execute serially on one model. Mutable routing and prompt
    # state are independent. Both read these immutable cycle-start CPU tensors.
    shared = list(ctrl.model.modules()) + ctrl._init_down_cpu + ctrl._cycle_start_down_cpu
    return copy.deepcopy(ctrl, {id(obj): obj for obj in shared})


def learn_edges(ctrl, tok, items):
    prefix = wake.compute_prompt_prefix_len(tok)
    for item in items:
        ids, labels, _ = rem.encode_qa_pair(tok, item["q"], item["a"], ctrl.device)
        ctrl.learn_example(ids, labels, min(prefix, ids.size(1) - 2),
                           wake.make_qa_prompt(tok, item["q"]))


class PromptOnlyOrthoController(rem.PromptOnlyWakeMixin, ortho.OrthoSleepWONMController):
    """Select Wake slots exclusively from prompt positions."""


def run_weights(model, tok, wt, energy, items, args):
    cfg = ortho.OrthoSleepWONMConfig(
        top_k=512, step_scale=.40, max_lr=1., steps_per_example=6, stop_loss=.02,
        sleep_epochs=args.epochs, sleep_lr=args.sleep_lr, sleep_bsz=4,
        lambda_null=args.lambda_null, k_bg=args.bg_rank, k_max=args.bg_rank + 32,
        enable_rollback_snapshot=False,
    )
    chats = ortho.build_disjoint_chat_bg_prompts(tok)
    bases_in, bases_dn, chat_anchors = ortho.build_dual_domain_background_bases(
        model, tok, wt, chats, k_bg=cfg.k_bg, k_max=cfg.k_max, lambda_null=cfg.lambda_null,
        bsz_wt=2, bsz_chat=4,
    )
    anchors = ortho.cache_coarsened_kl_anchors(model, list(wt[:16]))
    ctrl = PromptOnlyOrthoController(model, cfg)
    ctrl.set_background_energy(energy)
    ctrl.set_null_bases(bases_in, bases_dn)
    learn_edges(ctrl, tok, items)
    woken = wake.snapshot_state(model)
    unprojected = fork_controller(ctrl)
    for basis in unprojected.bases_in + unprojected.bases_dn:
        basis.w_prot.zero_()
    arms = {}
    for label, branch in [("unprojected", unprojected), ("ortho", ctrl)]:
        wake.restore_state(model, woken)
        torch.manual_seed(args.seed)
        with rem.branch_guard(model, woken), observe_merges(branch, args.dense_spectrum) as records:
            event = branch.sleep_ortho_kl(tok, wt, anchors, chat_anchors, seed=args.seed)
        arms[label] = {"sleep": event, "projections": records}
    return {"config": asdict(cfg), "arms": arms}


def continuation(tok, prompt, answer):
    prefix = tok.encode(prompt, add_special_tokens=False)
    full = tok.encode(prompt + answer, add_special_tokens=False)
    if full[:len(prefix)] != prefix or len(full) <= len(prefix):
        raise ValueError(f"No stable continuation boundary for {answer!r}")
    return full[len(prefix):]


def probes_for(tok, chains, heldout):
    probes = []
    for chain in chains:
        prompt = wake.make_qa_prompt(tok, chain["q_ac"])
        b = continuation(tok, prompt, chain["city"])
        c = continuation(tok, prompt, chain["pact"])
        probes.append({"question": chain["q_ac"], "prompt": prompt, "seed_question": chain["q_ab"],
                       "prompt_ids": tok.encode(prompt, add_special_tokens=False),
                       "org": chain["org"], "bridge": chain["city"], "target": chain["pact"],
                       "B_ids": b, "C_ids": c, "shared_first_token": b[0] == c[0],
                       "held_out_of_rem": chain["q_ab"] in heldout})
    return probes


def token_scores(logits, token_ids, alternative_targets=()):
    """Competition rank 1 + strictly greater logits, calculated over the vocabulary."""
    logp = logits.log_softmax(-1)
    rows = {}
    for key, tid in zip(("B", "C"), token_ids):
        value = logits[:, tid]
        rank = (logits > value[:, None]).sum(-1) + 1
        rows[key] = (value.tolist(), rank.tolist(), logp[:, tid].tolist())
    scores = [{key: {"logit": v[i], "rank": r[i], "logp": p[i]} for key, (v, r, p) in rows.items()}
              for i in range(logits.size(0))]
    if alternative_targets:
        margin = logits[:, token_ids[1]] - logits[:, alternative_targets].amax(-1)
        for row, value in zip(scores, margin.tolist()):
            row["C"]["margin_vs_other_pacts"] = value
    return scores


@torch.no_grad()
def read_probe(model, ids, token_ids, lens, alternative_targets=()):
    # Hooks capture the block return *before* the architecture's final RMSNorm,
    # including the last block. No hidden_states[-1] double normalization.
    residuals = []
    def take_last(_module, _inputs, output):
        state = output[0] if isinstance(output, tuple) else output
        residuals.append(state[:, -1].clone())

    with ExitStack() as hooks:
        if lens:
            for layer in wake.get_decoder_layers(model):
                hooks.callback(layer.register_forward_hook(take_last).remove)
        logits = model(input_ids=ids, use_cache=False).logits[:, -1].float()
    final = token_scores(logits, token_ids, alternative_targets)[0]
    if not lens:
        return {"final": final}
    readout = model.lm_head(model.model.norm(torch.cat(residuals))).float()
    error = (readout[-1] - logits[0]).abs().max().item()
    # Separate BF16 GEMM shapes may round the two projections differently.
    torch.testing.assert_close(readout[-1], logits[0], atol=.125, rtol=.01)
    layers = token_scores(readout, token_ids, alternative_targets)
    return {"layers": [dict(layer=i, **row) for i, row in enumerate(layers, 1)],
            "final": final, "last_lens_max_logit_error": error}


@torch.no_grad()
def read_stage(model, tok, probes, lens=True, *, decode=None):
    if decode is None:
        decode = lens
    device = next(model.parameters()).device
    model.eval()
    reads = []
    target_onsets = {p["C_ids"][0] for p in probes}
    for p in probes:
        ids = torch.tensor([p["prompt_ids"]], device=device)
        other_onsets = sorted(target_onsets - {p["C_ids"][0]})
        row = read_probe(model, ids, (p["B_ids"][0], p["C_ids"][0]), lens, other_onsets)
        if decode:
            # Same exact prefix as the single forward used for every layer.
            tokens = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                    max_new_tokens=12, do_sample=False, num_beams=1,
                                    pad_token_id=tok.pad_token_id)
            generation = rem.decoded_suffix(tok, tokens[0, ids.size(1):].tolist(), rem.generation_stop_ids(model, tok))
            row.update(generation)
            answer = generation["raw_generation"].strip()
            row.update(greedy=answer, direct_em=rem.exact_alias(answer, [p["target"]]))
        reads.append(row)
    return reads


@contextmanager
def replace_mlp(layer, state):
    mlp = layer.mlp
    saved = wake.snapshot_state(mlp)
    try:
        wake.restore_state(mlp, state)
        yield
    finally:
        wake.restore_state(mlp, saved)


def paired_summary(probes, stages):
    """Chain is the paired unit. Shared B/C prefixes cannot distinguish the entities."""
    before, control, after = (stages[name] for name in ("pre_sleep2", "nrem_only", "after_rem"))
    summary = {}
    for heldout in (False, True):
        indices = [i for i, p in enumerate(probes) if p["held_out_of_rem"] == heldout and not p["shared_first_token"]]
        if not indices:
            continue
        def mean(xs):
            return sum(xs) / len(indices)
        layers = []
        for j in range(len(after[0]["layers"])):
            row = {"layer": j + 1}
            for key in ("B", "C"):
                for ref, name in [(before, "pre"), (control, "nrem")]:
                    row[f"{key}_logp_gain_vs_{name}"] = mean(
                        after[i]["layers"][j][key]["logp"] - ref[i]["layers"][j][key]["logp"] for i in indices)
            layers.append(row)
        summary["heldout" if heldout else "eligible"] = {"count": len(indices), "layers": layers,
            "direct_em_fraction": {name: mean(float(reads[i]["direct_em"]) for i in indices)
                                   for name, reads in stages.items()}}
    return summary


@torch.no_grad()
def mlp_delta_frobenius_sq(mlp, nrem_state):
    """Squared distance between stored endpoints, accumulated in FP64 in bounded chunks."""
    total = torch.zeros((), dtype=torch.float64, device=next(mlp.parameters()).device)
    for name, param in mlp.named_parameters():
        previous = nrem_state[name]
        if previous.shape != param.shape or previous.dtype != param.dtype:
            raise ValueError(f"Incompatible NREM snapshot for {name}")
        chunk_size = 1 << 20
        for cur, old in zip(param.detach().reshape(-1).split(chunk_size),
                            previous.reshape(-1).split(chunk_size)):
            diff = cur.double() - old.to(device=cur.device, dtype=torch.float64)
            total.add_(torch.dot(diff, diff))
    return total.item()


def norm_matched_layers(layer_sq, late_start):
    """Closest nonempty non-late subset, unrestricted and at the late band's width.

    For each left half-subset and right cardinality, norm is monotone in the
    right squared sum. Only the two neighbors bracketing the residual target
    can minimize the norm gap. Split search keeps the 36-layer case small.
    Layer indices here are zero-based. Equal gaps favor matched width, then
    lexicographic order. Selection uses weights alone.
    """
    width = len(layer_sq) - late_start
    if not 1 <= width <= late_start or any(not math.isfinite(x) or x < 0 for x in layer_sq):
        raise ValueError("Expected finite nonnegative layer energies and a feasible late-band width")
    target_sq = math.fsum(layer_sq[late_start:])
    target = math.sqrt(target_sq)
    half = late_start // 2
    right_by_width = []
    for size in range(late_start - half + 1):
        representatives = {}
        for subset in combinations(range(half, late_start), size):
            energy = math.fsum(layer_sq[i] for i in subset)
            representatives.setdefault(energy, subset)
        right_by_width.append(sorted(representatives.items()))
    closest = same_width = None
    for size in range(half + 1):
        for left in combinations(range(half), size):
            left_sq = math.fsum(layer_sq[i] for i in left)
            for right_size, options in enumerate(right_by_width):
                if size + right_size == 0:
                    continue
                pos = bisect_left(options, (target_sq - left_sq, ()))
                for right_sq, right in options[max(0, pos - 1):pos + 1]:
                    gap = abs(math.sqrt(left_sq + right_sq) - target)
                    key = (gap, abs(size + right_size - width), left + right)
                    if closest is None or key < closest:
                        closest = key
                    if size + right_size == width and (same_width is None or key < same_width):
                        same_width = key
    return closest[2], same_width[2]


def summarize_patch(rows, groups):
    result = {}
    for name, indices in groups.items():
        group = [rows[i] for i in indices]
        n = len(group)
        intact = sum(r["intact_direct_em"] for r in group)
        patched = sum(r["direct_em"] for r in group)
        margins = [r["pact_margin_loss"] for r in group if r["pact_margin_loss"] is not None]
        result[name] = {
            "count": n, "intact_em_correct": intact, "patched_em_correct": patched,
            "patched_em_fraction": patched / n if n else None,
            "em_drop_fraction": (intact - patched) / n if n else None,
            "mean_C_drop": math.fsum(r["C_drop"] for r in group) / n if n else None,
            "pact_margin_count": len(margins),
            "mean_pact_margin_loss": math.fsum(margins) / len(margins) if margins else None,
        }
    return result


def audit_mlp_patches(model, tok, probes, stages, nrem_mlps, rem_rows):
    layers = wake.get_decoder_layers(model)
    n = len(layers)
    intact = stages["after_rem"]
    nrem = stages["nrem_only"]
    groups = {name: [i for i, p in enumerate(probes) if p["held_out_of_rem"] == held]
              for name, held in (("consolidated", False), ("heldout", True))}
    if len(rem_rows) != len(probes) or any(rem_rows[i] for i in groups["heldout"]):
        raise ValueError("REM training-row counts must align with probes and exclude held-out origins")
    if any(rem_rows[i] == 0 for i in groups["consolidated"]):
        groups["reinforced"] = [i for i in groups["consolidated"] if rem_rows[i] > 0]
    bands = {name: tuple(range(j*n//3, (j+1)*n//3))
             for j, name in enumerate(("early", "middle", "late"))}
    late = bands["late"]
    layer_sq = [mlp_delta_frobenius_sq(layer.mlp, state)
                for layer, state in zip(layers, nrem_mlps, strict=True)]
    closest, same_width = norm_matched_layers(layer_sq, late[0])
    late_norm = math.sqrt(math.fsum(layer_sq[i] for i in late))

    def read_replacement(indices, decode):
        with ExitStack() as patches:
            for i in indices:
                patches.enter_context(replace_mlp(layers[i], nrem_mlps[i]))
            return read_stage(model, tok, probes, lens=False, decode=decode)

    def onset_effects(indices, reads):
        effects = []
        for row, ref in zip(reads, intact, strict=True):
            effect = {key: ref["final"][key]["logp"] - row["final"][key]["logp"] for key in ("B", "C")}
            metric = "margin_vs_other_pacts"
            if metric in row["final"]["C"]:
                effect["pact_margin_loss"] = ref["final"]["C"][metric] - row["final"]["C"][metric]
            effects.append(effect)
        return {"layers": [i + 1 for i in indices], "effects_per_probe": effects}

    singles = [onset_effects([i], read_replacement([i], decode=False)) for i in range(n)]
    plans = dict(bands, norm_matched_nonlate=closest, norm_matched_same_width=same_width,
                 all=tuple(range(n)))
    cache = {}
    legacy_bands = {}
    interventions = {}
    for name, indices in plans.items():
        if indices not in cache:
            if name == "all":
                # Last intervention. Finish in NREM as in schema 1, without a
                # second full host snapshot of the REM MLPs on a small machine.
                for layer, state in zip(layers, nrem_mlps, strict=True):
                    wake.restore_state(layer.mlp, state)
                reads = read_stage(model, tok, probes, lens=False, decode=True)
                for row, ref in zip(reads, nrem, strict=True):
                    if any(row[k] != ref[k] for k in ("final", "greedy", "direct_em")):
                        raise RuntimeError("All-MLP patch failed to reproduce the NREM readout and answer")
            else:
                reads = read_replacement(indices, decode=True)
            onset = onset_effects(indices, reads)
            rows = [{"probe_index": i, "greedy": row["greedy"], "direct_em": row["direct_em"],
                     "raw_suffix_ids": row["raw_suffix_ids"], "stop_reason": row["stop_reason"],
                     "intact_direct_em": intact[i]["direct_em"], "patched_C_logp": row["final"]["C"]["logp"],
                     "patched_pact_margin": row["final"]["C"].get("margin_vs_other_pacts"), "C_drop": effect["C"],
                     "pact_margin_loss": effect.get("pact_margin_loss")}
                    for i, (row, effect) in enumerate(zip(reads, onset["effects_per_probe"], strict=True))]
            cache[indices] = onset, {"layers": onset["layers"], "per_probe": rows,
                                     "by_split": summarize_patch(rows, groups)}
        onset, summary = cache[indices]
        interventions[name] = summary
        if name in bands:
            legacy_bands[name] = onset

    controls = {}
    for name in ("norm_matched_nonlate", "norm_matched_same_width"):
        norm = math.sqrt(math.fsum(layer_sq[i] for i in plans[name]))
        gap = abs(norm - late_norm)
        contrast = {}
        for split in groups:
            late_stats = interventions["late"]["by_split"][split]
            ctrl_stats = interventions[name]["by_split"][split]
            contrast[split] = {metric: late_stats[metric] - ctrl_stats[metric]
                               if late_stats[metric] is not None else None
                               for metric in ("mean_C_drop", "mean_pact_margin_loss", "em_drop_fraction")}
        controls[name] = {"layers": interventions[name]["layers"], "frobenius_norm": norm,
                          "absolute_norm_gap": gap, "relative_norm_gap": gap / late_norm if late_norm else None,
                          "late_minus_control": contrast}

    causal = {
        "effect_definition": "Intact REM minus patched REM. C_drop is target-onset log probability in nats. "
                             "The margin compares distinct pact onsets. EM scores the whole greedy answer.",
        "split_definition": "Consolidated is the assigned non-held-out split. When some assigned origins "
                            "received zero REM rows, reinforced reports those actually written. Shared "
                            "bridge/target onsets enter the patched EM and target metrics.",
        "rem_dream_rows_per_probe": rem_rows,
        "norm_matching": {"metric": "Frobenius norm of concatenated stored REM minus NREM MLP parameters",
                          "selection": "Minimize absolute norm gap over nonempty non-late subsets. Break ties "
                                       "by closeness to late width, then lexicographic layer order. Also report "
                                       "the optimum restricted to the late width.",
                          "candidate_layers": list(range(1, late[0] + 1)),
                          "all_nonlate_frobenius_norm": math.sqrt(math.fsum(layer_sq[:late[0]])),
                          "layer_delta_frobenius_sq_in_layer_order": layer_sq, "late_frobenius_norm": late_norm,
                          "interpretation": "Compare the late-minus-control effects alongside the achieved norm "
                                            "gap and layer counts. A large mismatch leaves update size unresolved.",
                          "controls": controls},
        "interventions": interventions,
    }
    return {"single_mlp_replacements": singles, "mlp_band_replacements": legacy_bands,
            "all_mlp_replacement_matches_nrem": True, "causal_mlp_patching": causal}


def run_rem(model, tok, wt, energy, ds, args):
    cfg = wake.SleepWONMConfig(mode="v2_sleep_svd_kl", top_k=512, step_scale=.40, max_lr=1.,
                               steps_per_example=6, stop_loss=.02, sleep_epochs=args.epochs,
                               sleep_lr=args.sleep_lr, sleep_bsz=4, lambda_kl=5.)
    anchors = rem.cache_topk_anchor_logprobs(model, wt[:16])
    ctrl = rem.REMSleepWONMController(model, cfg)
    ctrl.set_background_energy(energy)
    questions, first = rem.wake_schedule(ds, "ab", args.seed)
    _, second = rem.wake_schedule(ds, "bc", args.seed + 1)
    heldout = frozenset(random.Random(args.seed + 2000).sample([c["q_ab"] for c in ds["chains"]], 10))
    probes = probes_for(tok, ds["chains"], heldout)
    learn_edges(ctrl, tok, first)
    for q in questions:
        ctrl.record_cycle1_unlabeled_question(q)
    common = ctrl.sleep_rem_svd_kl(tok, wt, anchors, enable_rem=False, seed=args.seed)
    learn_edges(ctrl, tok, second)
    woken = wake.snapshot_state(model)
    with rem.branch_guard(model, woken):
        matched = fork_controller(ctrl)
        stages = {"pre_sleep2": read_stage(model, tok, probes)}
        events = {}
        for name, branch, use_rem in [("nrem_only", matched, False), ("after_rem", ctrl, True)]:
            wake.restore_state(model, woken)
            events[name] = branch.sleep_rem_svd_kl(
                tok, wt, anchors, enable_rem=use_rem, match_rem_budget=not use_rem, entry_snapshot=woken,
                rem_repeat=2, heldout_questions=heldout, seed=args.seed)
            stages[name] = read_stage(model, tok, probes)
            if not use_rem:
                nrem_mlps = [wake.snapshot_state(layer.mlp) for layer in ctrl.layers]
        del matched
        if (events["nrem_only"]["n_opt_steps"] != events["after_rem"]["n_opt_steps"] or
                events["nrem_only"]["n_nrem_repeats"] != events["after_rem"]["n_rem_dreams"]):
            raise RuntimeError("Sleep-2 optimizer or replay budgets diverged")
        training_rows = {row["q1"]: row["rem_dream_rows"]
                         for row in events["after_rem"]["rem_audit"]["probe_rows"]}
        patches = audit_mlp_patches(model, tok, probes, stages, nrem_mlps,
                                    [training_rows[p["seed_question"]] for p in probes])
        return {"config": asdict(cfg), "sleep1": common, "sleep2": events, "probes": probes,
                "stages": stages, "layer_summary": paired_summary(probes, stages), **patches}


def self_test():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    bg = torch.eye(5)[:2]
    b = torch.tensor([[2., 0.], [0., 3.], [0., 0.]])
    a = torch.tensor([[1., 0., 1., 0., 0.], [0., 1., 0., 1., 0.]])
    for weight in (0., .9, 1.):
        projected = ortho.right_project_null(a, bg, torch.full((2,), weight))
        factored = factor_geometry(b, projected, bg)
        dense = dense_geometry((b @ projected).double(), bg)
        assert factored["effective_rank"] == 2
        torch.testing.assert_close(torch.tensor(factored["singular_values"]),
                                   torch.tensor(dense["singular_values"][:2]))
        ratio = (1 - weight)**2 / (1 + (1 - weight)**2)
        assert abs(factored["bg_energy_fraction"] - ratio) < 1e-7
        assert all(abs(x - math.sqrt(ratio)) < 1e-6 for x in factored["principal_cosines"])
    zeros = factor_geometry(0*b, a, bg)
    assert zeros["bg_energy_fraction"] is None and zeros["principal_cosines"] == []

    model, tok = ortho._build_tiny_verify_model_and_tok(d=8, d_ff=12, n_layers=3, dtype=torch.float32)
    # This fixture's forward omits a final normalization.
    model.model.norm = torch.nn.Identity()
    base = wake.snapshot_state(model)
    ids = torch.tensor([[2, 3]])
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.model.embed_tokens.weight[3, 0] = 1
        model.lm_head.weight[4, 0] = model.lm_head.weight[5, 1] = 1
        middle = model.model.layers[1]
        middle.norm2.weight.fill_(1.)
        middle.mlp.gate_proj.weight[0, 0] = middle.mlp.up_proj.weight[0, 0] = 1
        unedited = wake.snapshot_state(middle.mlp)
        before = read_probe(model, ids, (4, 5), True)
        middle.mlp.down_proj.weight[1, 0] = 3
    after = read_probe(model, ids, (4, 5), True)
    assert before["final"]["B"]["rank"] == 1 and before["final"]["C"]["rank"] == 2
    assert [row["C"]["rank"] for row in after["layers"]] == [2, 1, 1]
    with replace_mlp(middle, unedited):
        assert read_probe(model, ids, (4, 5), True) == before
    assert read_probe(model, ids, (4, 5), True) == after

    # A norm gap and a squared-energy gap can favor different subsets.
    assert norm_matched_layers([5., 14., 9.], 2) == ((1,), (1,))
    assert norm_matched_layers([4., 5., 20., 9.], 3) == ((0, 1), (1,))
    assert norm_matched_layers([0.] * 6, 4) == ((0, 1), (0, 1))
    # Compare the split search with an independent exhaustive small oracle.
    rng = random.Random(3)
    for _ in range(8):
        energies = [rng.randrange(20) for _ in range(9)]
        target = math.sqrt(sum(energies[6:]))
        options = [(abs(math.sqrt(sum(energies[i] for i in subset)) - target), abs(len(subset)-3), subset)
                   for size in range(1, 7) for subset in combinations(range(6), size)]
        assert norm_matched_layers(energies, 6) == (min(options)[2], min(x for x in options if x[1] == 0)[2])

    # Same first token F, different second token: late replacement changes FG
    # into FE. The equal-norm early change is in a feature unused by both prompts.
    layers = model.model.layers
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        embed = model.model.embed_tokens.weight
        embed[3, 2] = embed[5, 0] = embed[7, 0] = 1
        head = model.lm_head.weight
        head[5, 2] = head[4, 0] = head[6, 1] = 1
        last = layers[-1]
        last.norm2.weight.fill_(1)
        last.mlp.gate_proj.weight[0, 0] = last.mlp.up_proj.weight[0, 0] = 1
        reference = [wake.snapshot_state(layer.mlp) for layer in layers]
    probes = [
        {"prompt_ids": [2, 3], "target": "FG", "B_ids": [5, 4], "C_ids": [5, 6],
         "held_out_of_rem": False, "shared_first_token": True},
        {"prompt_ids": [2, 7], "target": "G", "B_ids": [4], "C_ids": [6],
         "held_out_of_rem": True, "shared_first_token": False},
    ]
    nrem_reads = read_stage(model, tok, probes, lens=False, decode=True)
    with torch.no_grad():
        layers[0].mlp.up_proj.weight[1, 6] = last.mlp.down_proj.weight[1, 0] = 3
    rem_reads = read_stage(model, tok, probes, lens=False, decode=True)
    planted = audit_mlp_patches(model, tok, probes, {"after_rem": rem_reads, "nrem_only": nrem_reads},
                                reference, [1, 0])
    causal = planted["causal_mlp_patching"]
    match = causal["norm_matching"]
    assert match["layer_delta_frobenius_sq_in_layer_order"] == [9., 0., 9.]
    ctrl = match["controls"]["norm_matched_nonlate"]
    assert ctrl["layers"] == [1] and ctrl["absolute_norm_gap"] == 0 and match["late_frobenius_norm"] == 3
    for name, record in causal["interventions"].items():
        swapped = name in ("late", "all")
        rows = record["per_probe"]
        assert [row["greedy"] for row in rows] == (["FE", "E"] if swapped else ["FG", "G"])
        for split, idx in (("consolidated", 0), ("heldout", 1)):
            stats = record["by_split"][split]
            assert stats["count"] == stats["intact_em_correct"] == 1
            assert stats["patched_em_correct"] == (0 if swapped else 1)
            assert stats["em_drop_fraction"] == int(swapped)
            direct = nrem_reads[idx] if swapped else rem_reads[idx]
            new, old = direct["final"]["C"], rem_reads[idx]["final"]["C"]
            assert rows[idx]["patched_C_logp"] == new["logp"]
            assert rows[idx]["patched_pact_margin"] == new["margin_vs_other_pacts"]
            assert rows[idx]["C_drop"] == stats["mean_C_drop"] == old["logp"] - new["logp"]
            assert stats["mean_pact_margin_loss"] == old["margin_vs_other_pacts"] - new["margin_vs_other_pacts"]
    assert ctrl["late_minus_control"]["consolidated"]["mean_C_drop"] == 0
    assert ctrl["late_minus_control"]["consolidated"]["em_drop_fraction"] == 1
    assert ctrl["late_minus_control"]["heldout"]["mean_pact_margin_loss"] > 0
    assert ctrl["late_minus_control"]["heldout"]["mean_C_drop"] > 0

    # Exercise both production training paths and report assembly at tiny scale.
    wake.restore_state(model, base)
    model.eval()
    args = argparse.Namespace(seed=42, epochs=1, sleep_lr=.002, lambda_null=0.,
                              bg_rank=3, dense_spectrum=True)
    wt = torch.randint(2, 95, (2, 12))
    energy = wake.measure_bg_energy(model, wt)
    ds = rem.build_rem_benchmark_dataset()
    ds["chains"] = ds["chains"][:11]
    ds["c1_distractors"] = ds["c2_distractors"] = []
    _, items = rem.wake_schedule(ds, "ab", args.seed)
    weights = run_weights(model, tok, wt, energy, items[:2], args)["arms"]
    assert all(len(arm["projections"]) == 9 for arm in weights.values())
    assert weights["ortho"]["sleep"]["n_opt_steps"] > 0
    leakage = [p["adapter"]["bg_energy_fraction"] for p in weights["ortho"]["projections"]]
    assert all(x is not None and x < 1e-8 for x in leakage)
    assert any(p["adapter"]["bg_energy_fraction"] > .01 for p in weights["unprojected"]["projections"])
    wake.restore_state(model, base)
    # Script one accepted proposal per seed for a nonempty matched replay
    # control. Blind proposal discovery itself is covered by the REM suite.
    def fixture_proposals(ctrl, tok, **kwargs):
        accepted = [{"q1": c["q_ab"], "subject_a": c["org"], "b_hat": "Bridge", "c_hat": "Target"}
                    for c in ds["chains"]]
        decisions = [{"q1": c["q1"], "kind": "unaudited", "accepted": True} for c in accepted]
        return accepted, {"n_accepted": len(accepted), "probe_rows": decisions}

    with patch.object(rem.REMSleepWONMController, "discover_rem_bridges_blind", fixture_proposals):
        results = run_rem(model, tok, wt, energy, ds, args)
    assert results["sleep2"]["after_rem"]["n_rem_dreams"] > 0
    assert len(results["single_mlp_replacements"]) == 3
    assert results["mlp_band_replacements"]["middle"] == results["single_mlp_replacements"][1]
    assert results["all_mlp_replacement_matches_nrem"]
    causal = results["causal_mlp_patching"]
    for probe, count in zip(results["probes"], causal["rem_dream_rows_per_probe"], strict=True):
        assert (count == 0) == probe["held_out_of_rem"]
    for patch_result in causal["interventions"].values():
        assert len(patch_result["per_probe"]) == 11
        assert patch_result["by_split"]["consolidated"]["count"] == 1
        assert patch_result["by_split"]["heldout"]["count"] == 10
    assert any(abs(pair["C"]) > 1e-6 for row in results["single_mlp_replacements"]
               for pair in row["effects_per_probe"])
    json.dumps(results, allow_nan=False)
    print("PASS: geometry, paired Sleep, whole-answer patched EM, NREM reconstruction and norm-matched MLP controls")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--model", choices=["Qwen/Qwen3-4B", "HuggingFaceTB/SmolLM2-1.7B-Instruct"],
                        default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    parser.add_argument("--part", choices=["both", "weights", "rem"], default="both")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--bg-rank", type=int, default=256)
    parser.add_argument("--lambda-null", type=float, default=.01)
    parser.add_argument("--sleep-lr", type=float)
    parser.add_argument("--dense-spectrum", action=argparse.BooleanOptionalAction, default=True,
                        help="SVD each stored weight difference (enabled by default)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Full audit requires CUDA with BF16 support")
    if args.sleep_lr is None:
        args.sleep_lr = 3e-4 if "SmolLM2" in args.model else 1e-4
    if (args.epochs < 1 or args.bg_rank < 1 or not math.isfinite(args.lambda_null)
            or args.lambda_null < 0 or not math.isfinite(args.sleep_lr) or args.sleep_lr <= 0):
        parser.error("Invalid training or protection parameters")
    from transformers import AutoTokenizer, __version__ as transformers_version

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    rem.check_answer_prefix(args.model, tok)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = wake.load_causal_lm(args.model, dtype=torch.bfloat16, device_map="cuda").eval()
    wt = wake.load_wt_chunks(tok, split="train[:4000]", n_chunks=64, seqlen=128)
    energy = wake.measure_bg_energy(model, wt, bsz=2)
    ds = rem.build_rem_benchmark_dataset()
    output = args.out or (Path(__file__).resolve().parent / "results" /
                          f"weight_audit_{args.model.split('/')[-1]}_{args.part}_s{args.seed}.json")
    report = {"schema": 1, "model": args.model, "model_commit": getattr(model.config, "_commit_hash", None),
              "seed": args.seed, "torch": str(torch.__version__), "transformers": transformers_version,
              "device": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
              "dtype": "bfloat16", "dense_spectrum": args.dense_spectrum}
    def peaks():
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {"process_lifetime_peak_rss_bytes": int(rss if sys.platform == "darwin" else rss * 1024),
                "part_peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                "part_peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()}

    if args.part in ("weights", "both"):
        torch.cuda.reset_peak_memory_stats()
        pristine = wake.snapshot_state(model) if args.part == "both" else None
        _, items = rem.wake_schedule(ds, "ab", args.seed)
        print("Training paired unprojected and Ortho-Sleep arms", flush=True)
        report["weight_geometry"] = run_weights(model, tok, wt, energy, items, args)
        report["weight_geometry"]["memory"] = peaks()
        if pristine is not None:
            wake.restore_state(model, pristine)
            del pristine
        gc.collect()
        torch.cuda.empty_cache()
    if args.part in ("rem", "both"):
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(args.seed)
        print("Training paired NREM and REM arms and measuring MLP replacements", flush=True)
        report["rem"] = run_rem(model, tok, wt, energy, ds, args)
        report["rem"]["memory"] = peaks()
    output.parent.mkdir(parents=True, exist_ok=True)
    rem.atomic_json_dump(output, report)
    print(output)


if __name__ == "__main__":
    main()
