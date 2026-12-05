"""Blind propagation of official MQuAKE edits. Run a development block before test blocks.

Editor entry points accept only the public view. The evaluator decodes after the
last update. Every block and arm starts from the same original checkpoint.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import gc
import json
import math
from pathlib import Path
import random
import statistics
import time

import torch

import cross_epoch_donor_rem as ce
import prepare_mquake_blocks as prep
from rem_sleep_2hop import has_thinking_tag

ARMS = (
    "base",
    "wake_only",
    "matched_nrem",
    "rem_sleep_wonm",
    "replay_lora",
    "memit_port",
    "iterative_self_edit",
)
EDITORS = ("replay_lora", "memit_port", "iterative_self_edit")
TUNABLE_EDITORS = ("replay_lora", "iterative_self_edit")
MODELS = ("Qwen/Qwen3-4B", "HuggingFaceTB/SmolLM2-1.7B-Instruct")
ABSTENTIONS = {
    "unknown",
    "none",
    "no answer",
    "unanswerable",
    "i don t know",
    "i do not know",
    "not known",
    "cannot answer",
    "n a",
}


@dataclass(frozen=True)
class Protocol:
    # Include a terminating token after long multi-part entity names on both tokenizers.
    cap: int = 24
    steps: int = 128
    tokens: int = 2048
    rank: int = 16
    lr: float = 0.00015
    entropy: float = 0.85
    margin: float = 2.5
    logp: float = -0.35
    seed: int = 19431
    editor_lr: float = 0.00030
    dream_copies: int = 9


def answer(row):
    text = row["text"]
    if (
        row["stop_reason"] not in ("eos", "newline")
        or has_thinking_tag(text)
        or "\n" in text
        or "\r" in text
    ):
        return ""
    value = prep.normalize_entity(text)
    return "" if value in ABSTENTIONS else value


def hit(row, aliases):
    value = answer(row)
    return bool(value and any(value == prep.normalize_entity(a) for a in aliases))


def route(subjects, vocabulary, generate, cfg, *, contrastive=False):
    """Probe twice using public relation templates. In contrastive mode, prefer the
    largest positive edit lift among confident candidates. Entropy, margin and
    relation ID settle ties and select unchanged connecting facts.
    """
    keys = sorted(vocabulary)

    def probe(names, origins=None):
        questions = [
            vocabulary[k]["probe_template"].format(s=name)
            for name in names
            for k in keys
        ]
        rows = generate(questions)
        if len(rows) != len(questions):
            raise ValueError("Missing probe responses")
        groups = []
        for i in range(len(names)):
            scores = dict(
                zip(keys, rows[i * len(keys) : (i + 1) * len(keys)], strict=True)
            )
            excluded = {}
            origin = prep.normalize_entity(names[i] if origins is None else origins[i])
            bridge = None if origins is None else prep.normalize_entity(names[i])
            for k, row in scores.items():
                value = answer(row)
                if value and value in (bridge, origin):
                    excluded[k] = "bridge_echo" if value == bridge else "subject_echo"
            eligible = [
                k
                for k in keys
                if k not in excluded
                and answer(scores[k])
                and all(
                    math.isfinite(scores[k][f])
                    for f in ("mean_entropy", "min_margin", "mean_logp")
                )
            ]

            def order(k):
                row = scores[k]
                confidence = (row["mean_entropy"], -row["min_margin"], k)
                if not contrastive:
                    return confidence
                delta = row["delta_logp_wake"]
                if not math.isfinite(delta):
                    raise FloatingPointError("Nonfinite edit contrast")
                # Keep unchanged connector facts routable when there is no positive
                # candidate. A large shift cannot promote an unconfident answer.
                return (not confident(row), -max(0.0, delta), *confidence)

            best = min(eligible, key=order, default=None)
            groups.append((best, scores, excluded))
        return groups

    def confident(row):
        return (
            row["mean_entropy"] <= cfg.entropy
            and row["min_margin"] >= cfg.margin
            and row["mean_logp"] >= cfg.logp
        )

    first = probe(subjects)
    second = probe(
        [rows[k]["text"] if k else "unknown" for k, rows, _ in first], subjects
    )
    dreams, audit = [], []
    for subject, (k, left, left_excluded), (j, right, excluded) in zip(
        subjects, first, second, strict=True
    ):
        ok = bool(
            k
            and j
            and confident(left[k])
            and confident(right[j])
            and len({prep.normalize_entity(subject), answer(left[k]), answer(right[j])})
            == 3
        )
        templates = []
        if ok:
            templates = prep.generic_rem_dream_templates(
                subject, vocabulary[k]["label"], vocabulary[j]["label"]
            )
            dreams.append((templates[0], right[j]["text"]))
        audit.append(
            dict(
                subject=subject,
                first_winner=k,
                second_winner=j,
                first=left,
                second=right,
                first_echo_exclusions=left_excluded,
                second_echo_exclusions=excluded,
                dream_questions=templates,
                accepted=ok,
            )
        )
    return dreams, audit


def edit_reference(model, ctrl):
    """Native pre-edit values on the host. Sparse Wake only needs its touched columns."""
    reference = []
    if ctrl is None:  # iterative LoRA edits all three MLP projections
        for layer in ce.wake.get_decoder_layers(model):
            for name in ("gate_proj", "up_proj", "down_proj"):
                weight = getattr(layer.mlp, name).weight
                reference.append((weight, None, weight.detach().to("cpu", copy=True)))
        return reference
    for mod, original, touched in zip(
        ctrl.down_mods,
        ctrl._cycle_start_down_cpu,
        ctrl._cycle_touched_cols,
        strict=True,
    ):
        if touched:
            cols = torch.tensor(sorted(touched), dtype=torch.long)
            reference.append(
                (mod.weight, cols.to(mod.weight.device), original.index_select(1, cols))
            )
    return reference


@contextmanager
def reference_active(reference):
    """Exchange native values once per entire probe bank, restoring them even on a scoring fault."""

    @torch.no_grad()
    def exchange(i):
        w, idx, stored = reference[i]
        if idx is None:
            current = w.detach().to("cpu", copy=True)
            w.copy_(stored)
        else:
            current = w.index_select(1, idx).cpu()
            w.index_copy_(1, idx, stored.to(w.device))
        reference[i] = (w, idx, current)

    changed = 0
    try:
        for i in range(len(reference)):
            exchange(i)
            changed += 1
        yield
    finally:
        for i in reversed(range(changed)):
            exchange(i)


@torch.no_grad()
def span_logps(model, spans, batch, pad_id):
    """Mean raw causal log probability of exactly the emitted content token IDs."""
    device = next(model.parameters()).device
    values = []
    for start in range(0, len(spans), batch):
        chunk = spans[start : start + batch]
        # Right padding leaves the positions of real prompt and answer tokens unchanged.
        seqs = [torch.tensor(p + a, dtype=torch.long) for p, a in chunk]
        ids = torch.nn.utils.rnn.pad_sequence(
            seqs, batch_first=True, padding_value=pad_id
        ).to(device)
        lengths = torch.tensor([s.numel() for s in seqs], device=device)
        mask = torch.arange(ids.shape[1], device=device)[None, :] < lengths[:, None]
        logits = model(
            input_ids=ids, attention_mask=mask.long(), use_cache=False
        ).logits
        for i, (p, a) in enumerate(chunk):
            begin, end = len(p), len(p) + len(a)
            nll = torch.nn.functional.cross_entropy(
                logits[i, begin - 1 : end - 1].float(), ids[i, begin:end]
            )
            values.append(-nll.item())
        del logits
    return values


def score_edit_delta(model, tok, questions, rows, reference, batch):
    """Score identical token IDs, prefixes and batch shapes on each side of the intervention."""
    valid, spans = [], []
    for q, row in zip(questions, rows, strict=True):
        row.update(mean_logp_wake=None, mean_logp_base=None, delta_logp_wake=None)
        if not answer(row):
            continue
        prefix = tok(ce.wake.make_qa_prompt(tok, q), add_special_tokens=False).input_ids
        n = row["tokens"]
        if not prefix or n <= 0 or len(row["raw_suffix_ids"]) != n + 1:
            raise ValueError("Invalid terminated answer token span")
        spans.append((list(prefix), row["raw_suffix_ids"][:n]))
        valid.append(row)
    if spans:
        on = span_logps(model, spans, batch, tok.pad_token_id)
        with reference_active(reference):
            off = span_logps(model, spans, batch, tok.pad_token_id)
        for row, wake, base in zip(valid, on, off, strict=True):
            if not (math.isfinite(wake) and math.isfinite(base)):
                raise FloatingPointError("Nonfinite paired answer score")
            row.update(
                mean_logp_wake=wake, mean_logp_base=base, delta_logp_wake=wake - base
            )
    return len(spans), sum(len(a) for _, a in spans)


def basis_for(model, tok, tiny):
    rank = 2 if tiny else 64
    wt = ce.wt_blocks(tok, tiny, train=True)
    chat = ce.ortho.build_disjoint_chat_bg_prompts(tok, max_prompts=2 if tiny else 32)
    bi, bd, _ = ce.ortho.build_dual_domain_background_bases(
        model,
        tok,
        wt,
        chat,
        k_bg=rank,
        k_max=rank,
        lambda_null=0.01,
        bsz_wt=1,
        bsz_chat=1,
        generate_chat_answers=False,
    )
    return dict(
        energy=ce.wake.measure_bg_energy(model, wt, bsz=1).cpu(),
        inputs=[(b.V_prot.cpu(), b.w_prot.cpu()) for b in bi],
        downs=[(b.V_prot.cpu(), b.w_prot.cpu()) for b in bd],
        covariance_vectors=[b.V_bg.cpu() for b in bd],
        spectra=[b.S_bg.cpu() for b in bd],
    )


def tensor_bytes(obj):
    """Unique tensor storage in the supplied retained state."""
    seen = {}

    def visit(x):
        if isinstance(x, torch.Tensor):
            s = x.untyped_storage()
            seen[(str(x.device), s.data_ptr())] = s.nbytes()
        elif isinstance(x, (tuple, list, dict)):
            for v in x.values() if isinstance(x, dict) else x:
                visit(v)

    visit(obj)
    return sum(seen.values())


def observe_optimizer(stats, retained, adapters=()):
    """Sample persistent training tensors after each actual optimizer step.

    Excludes base weights, activations and temporary linear algebra workspaces.
    CUDA's allocator peak is reported separately across loading, training and scoring.
    """
    from torch.optim.optimizer import register_optimizer_step_post_hook

    buffers = [
        buf for _, _, adapter in adapters for buf in adapter.buffers(recurse=False)
    ]

    def observed(opt, args, kwargs):
        params = [p for group in opt.param_groups for p in group["params"]]
        optimizer_bytes = tensor_bytes(opt.state)
        stats["peak_optimizer_tensor_bytes"] = max(
            stats["peak_optimizer_tensor_bytes"], optimizer_bytes
        )
        stats["peak_observed_training_aux_bytes"] = max(
            stats["peak_observed_training_aux_bytes"],
            tensor_bytes(
                [retained, buffers, params, [p.grad for p in params], opt.state]
            ),
        )

    return register_optimizer_step_post_hook(observed)


def subject_position(tok, question, subject, tiny=False):
    """Last subtoken overlapping the subject in the actual user turn."""
    prompt = ce.rem.make_qa_prompt(tok, question)
    if prompt.count(question) != 1 or question.count(subject) != 1:
        raise ValueError("Factual lookup requires a single unambiguous subject span")
    start = prompt.index(question) + question.index(subject)
    stop = start + len(subject)
    if tiny:  # The offline fixture tokenizer encodes one character per token.
        return stop - 1
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    positions = [
        i
        for i, (left, right) in enumerate(enc.offset_mapping)
        if left < stop and right > start
    ]
    if not positions or enc.offset_mapping[positions[-1]][1] < stop:
        raise ValueError("Tokenizer did not cover the full factual subject")
    return positions[-1]


def memit(model, tok, records, basis, tiny, ceiling):
    """MEMIT-family port, subject-last keys and empirical low-rank covariance."""
    import baselines_cl_head2head as cl

    cfg = cl.SeqMLPEditConfig(z_steps=2 if tiny else 16, z_stop_loss=-1)
    layers = ce.wake.get_decoder_layers(model)
    band = cl._select_memit_band(len(layers), cfg.n_edit_layers, cfg.layer_start_frac)
    device = next(model.parameters()).device
    encoded = []
    for record in records:
        q, a = record["question"], record["answer"]
        ids, labels, end = ce.rem.encode_qa_pair(tok, q, a, device)
        pos = subject_position(tok, q, record["subject"], tiny)
        if pos >= end:
            raise ValueError("Factual subject outside encoded prompt")
        encoded.append((ids, labels, pos))
    labels_total = sum(int((labels != -100).sum()) for _, labels, _ in encoded)
    cfg.z_steps = min(cfg.z_steps, ceiling // labels_total)
    if cfg.z_steps < 1:
        raise ValueError(
            "MEMIT cannot fit complete target optimization in token ceiling"
        )
    targets, losses = [], []
    for ids, labels, pos in encoded:
        h, delta, pre, post = cl._optimize_memit_target_delta(
            model, layers[band[-1]], ids, labels, pos, cfg
        )
        targets.append(h + delta)
        losses.append([pre, post])
    residuals = []
    with torch.no_grad():
        for n, li in enumerate(band):
            down = ce.wake.get_down_proj(layers[li])
            keys, hidden = [], []
            for ids, _, pos in encoded:

                def capture_key(module, inputs):
                    keys.append(inputs[0][0, pos].float().cpu())

                def capture_hidden(module, inputs, outputs):
                    x = outputs[0] if isinstance(outputs, tuple) else outputs
                    hidden.append(x[0, pos].float().cpu())

                key_hook = down.register_forward_pre_hook(capture_key)
                hidden_hook = layers[band[-1]].register_forward_hook(capture_hidden)
                try:
                    model(input_ids=ids, use_cache=False)
                finally:
                    key_hook.remove()
                    hidden_hook.remove()
            residual = (
                torch.stack(targets, dim=1).cpu() - torch.stack(hidden, dim=1)
            ) / (len(band) - n)
            # The FP64 solve runs in host memory on the 8 GB configuration.
            update, error = cl.solve_memit_woodbury_update(
                residual,
                torch.stack(keys, dim=1),
                basis["covariance_vectors"][li],
                basis["spectra"][li],
                cfg.cov_lambda,
            )
            merged = (down.weight.float() + update.to(device)).to(down.weight.dtype)
            if not merged.isfinite().all():
                raise FloatingPointError("Nonfinite MEMIT update")
            down.weight.copy_(merged)
            residuals.append(error)
    return dict(
        optimizer_steps=len(records) * cfg.z_steps,
        supervised_tokens=labels_total * cfg.z_steps,
        input_tokens=sum(x.numel() for x, _, _ in encoded) * cfg.z_steps,
        objective_before_after=losses,
        solve_residuals=residuals,
        band=band,
        lookup="last subject token",
        closed_form_layer_updates=len(band),
    )


def token_cost(row):
    return int((row[1] != -100).sum())


def complete_batches(dreams, fillers, tokens, steps, rng, *, required=()):
    """Reserve mandatory rows, then fit as many optional joint rows as possible."""
    if tokens < 1 or steps < 1:
        raise ValueError("A nonempty step requires a positive token budget")
    by_cost = {}
    for row in fillers:
        by_cost.setdefault(token_cost(row), []).append(row)
    costs = sorted(by_cost)
    if not costs or costs[0] < 1:
        raise ValueError("Missing complete atomic fillers")
    reserved_cost = sum(map(token_cost, required))
    tokens -= reserved_cost
    if tokens < 0:
        raise ValueError("Required whole dreams exceed the fixed token budget")
    # Maximum number of whole fillers with an exact cost, -1 means unreachable.
    capacity = [-1] * (tokens + 1)
    capacity[0] = 0
    for t in range(1, tokens + 1):
        capacity[t] = max(
            (1 + capacity[t - c] for c in costs if c <= t and capacity[t - c] >= 0),
            default=-1,
        )
    joints = [r for r in dreams if r[2] == "rem_dream"]
    subsets = {0: ()}
    for i, row in enumerate(joints):
        c = token_cost(row)
        for t, indices in list(subsets.items()):
            total = t + c
            if total <= tokens and len(indices) + 1 > len(subsets.get(total, ())):
                subsets[total] = (*indices, i)
    feasible = [
        (indices, total)
        for total, indices in subsets.items()
        if capacity[tokens - total] >= max(0, steps - len(required) - len(indices))
    ]
    if not feasible:
        raise ValueError(
            "Unable to pack complete targets within token and step budgets"
        )
    indices, used = max(feasible, key=lambda pair: (len(pair[0]), -pair[1]))
    chosen = [*required, *(joints[i] for i in indices)]
    left = tokens - used
    for row in dreams:
        c = token_cost(row)
        if (
            row[2] != "rem_dream"
            and c <= left
            and capacity[left - c] >= max(0, steps - len(chosen) - 1)
        ):
            chosen.append(row)
            left -= c
    # Full public-atom passes prevent uniform sampling over token lengths from
    # favoring long outlier answers over the more frequent short atomic edits.
    pass_cost = sum(map(token_cost, fillers))
    while left >= pass_cost and capacity[left - pass_cost] >= max(
        0, steps - len(chosen) - len(fillers)
    ):
        chosen.extend(fillers)
        left -= pass_cost
    while left:
        c = rng.choice(
            [
                c
                for c in costs
                if c <= left and capacity[left - c] >= max(0, steps - len(chosen) - 1)
            ]
        )
        chosen.append(rng.choice(by_cost[c]))
        left -= c
    rng.shuffle(chosen)
    return [chosen[i::steps] for i in range(steps)], list(indices)


def online_atomic_batches(atomic, passes, steps, rng):
    """Stream four new atoms at a time and replay each observed atom equally overall."""
    if not atomic or passes < 1 or steps < 1:
        raise ValueError(
            "Editor needs observed atoms, complete passes and optimizer steps"
        )
    online, seen = [], []
    remaining = [passes] * len(atomic)
    for start in range(0, len(atomic), 4):
        fresh = list(range(start, min(start + 4, len(atomic))))
        pool = [i for i in seen if remaining[i] > 0]
        batch = fresh + rng.sample(pool, min(len(fresh), len(pool)))
        online.append([atomic[i] for i in batch])
        for i in batch:
            remaining[i] -= 1
        seen.extend(fresh)
    rehearsal = [
        row
        for row, repeats in zip(atomic, remaining, strict=True)
        for _ in range(repeats)
    ]
    rng.shuffle(rehearsal)
    if len(online) > steps:
        raise ValueError("Editor step budget cannot fit the online phase")
    tail_steps = steps - len(online)
    if not tail_steps:
        online[-1].extend(rehearsal)
        return online
    if tail_steps > len(rehearsal):
        raise ValueError("Editor step budget exceeds complete atomic row count")
    return online + [rehearsal[i::tail_steps] for i in range(tail_steps)]


def consolidation_batches(
    groups, atomic_dreams, fillers, tokens, steps, copies, rng, *, min_copies
):
    """Round-robin over vetted surfaces, with the same minimum dose for every chain."""
    if not (1 <= min_copies <= copies) or any(not g for g in groups):
        raise ValueError("Invalid complete-chain repetition schedule")
    if not groups:
        batches, _ = complete_batches(atomic_dreams, fillers, tokens, steps, rng)
        return batches, []
    for target in range(copies, min_copies - 1, -1):
        guaranteed = max(min_copies, target - 1)
        required = [g[i % len(g)] for i in range(guaranteed) for g in groups]
        optional = (
            [g[guaranteed % len(g)] for g in groups] if target > guaranteed else []
        )
        try:
            batches, selected = complete_batches(
                optional + atomic_dreams, fillers, tokens, steps, rng, required=required
            )
        except ValueError:
            if target == min_copies:
                raise
            continue
        included = set(selected)
        return batches, [guaranteed + int(i in included) for i in range(len(groups))]
    raise AssertionError("No repetition schedule considered")


def learning_rate_scale(model):
    """Match Wake's base-model mean down-projection RMS and reference convention."""
    rms = [
        layer.mlp.down_proj.weight.detach()
        .float()
        .square()
        .mean()
        .sqrt()
        .clamp_min(1e-6)
        .item()
        for layer in ce.wake.get_decoder_layers(model)
    ]
    scale = statistics.mean(rms) / ce.wake.SleepWONMConfig().ref_weight_rms
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid base weight RMS for learning-rate scaling")
    return scale


def attach(model, basis, rank, controller=None, projected=False):
    if projected:
        return ce.attach_adapters(model, basis, rank, controller, projected=True)
    adapters = []
    for layer in ce.wake.get_decoder_layers(model):
        for name in ("gate_proj", "up_proj", "down_proj"):
            base = getattr(layer.mlp, name)
            # The unprojected controls do not need a background basis or calibration data.
            ad = ce.ortho._OrthoLowRankLinearAdapter(
                base,
                rank,
                base.weight.new_empty((0, base.in_features)),
                base.weight.new_empty((0,)),
            )
            setattr(layer.mlp, name, ad)
            adapters.append((layer.mlp, name, ad))
    return adapters


def train(model, tok, public, arm, cfg, basis, anchors, tiny, batch):
    prep.validate_public(public)
    if arm not in ARMS:
        raise ValueError(arm)
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    records = list(public["changed_atomic_facts"] + public["allowed_bridge_facts"])
    rng.shuffle(records)
    facts = [(r["question"], r["answer"]) for r in records]
    atomic = [ce.encoded(tok, q, a, "atomic_filler") for q, a in facts]
    n = sum(int((r[1] != -100).sum()) for r in atomic)
    budget = max(1, math.ceil(cfg.tokens / n)) * n
    wake_allowance = n * (1 if tiny else 3)
    ceiling = budget + wake_allowance
    stats = dict(
        public_sha256=prep.digest(public),
        atomic_facts=len(facts),
        optimizer_steps=0,
        supervised_tokens=0,
        decode_queries=0,
        decoded_positions=0,
        generated_tokens=0,
        wake_steps=0,
        wake_supervised_tokens=0,
        update_ceiling_tokens=ceiling,
        sleep_token_budget=budget,
        wake_token_ceiling=wake_allowance,
        calibration_tensor_bytes=tensor_bytes([basis, anchors]),
        replay_tensor_bytes=0,
        peak_optimizer_tensor_bytes=0,
        peak_observed_training_aux_bytes=tensor_bytes([basis, anchors]),
        retained_editor_tensor_bytes=tensor_bytes([basis, anchors]),
    )
    if arm == "base":
        return stats
    if arm == "memit_port":
        with observe_optimizer(stats, [basis, anchors]):
            stats.update(memit(model, tok, records, basis, tiny, ceiling))
        return stats
    ctrl = None
    if arm in ("wake_only", "matched_nrem", "rem_sleep_wonm"):
        ctrl, tokens = ce.do_wake(model, tok, basis, facts, tiny)
        if not ctrl.actual_steps:
            raise ValueError("Wake performed zero updates")
        stats.update(
            wake_steps=ctrl.actual_steps,
            wake_supervised_tokens=tokens,
            wake_slots_before_sleep=int(ctrl.usage_count.count_nonzero()),
            wake_undo_and_usage_tensor_bytes=tensor_bytes(
                [ctrl._cycle_start_down_cpu, ctrl._init_down_cpu, ctrl.usage_count]
            ),
        )
        stats["retained_editor_tensor_bytes"] = tensor_bytes(
            [basis, anchors, vars(ctrl)]
        )
        stats["peak_observed_training_aux_bytes"] = max(
            stats["peak_observed_training_aux_bytes"],
            stats["retained_editor_tensor_bytes"],
        )
        if arm == "wake_only":
            return stats

    w_scale = ctrl.w_scale if ctrl is not None else learning_rate_scale(model)
    if not math.isfinite(w_scale) or w_scale <= 0:
        raise ValueError("Invalid base weight RMS for learning-rate scaling")
    nominal_lr = cfg.lr if ctrl is not None else cfg.editor_lr
    lr = nominal_lr * math.sqrt(w_scale)
    stats.update(w_scale=w_scale, nominal_lr=nominal_lr, effective_lr=lr)
    reference = edit_reference(model, ctrl) if arm != "replay_lora" else []
    stats["contrastive_reference_bytes"] = tensor_bytes([r[1:] for r in reference])

    def update(batches, steps, tokens, controller=None):
        protected = controller is not None
        adapters = attach(model, basis, cfg.rank, controller, projected=protected)
        with observe_optimizer(
            stats,
            [
                basis,
                anchors,
                atomic,
                batches,
                [r[1:] for r in reference],
                vars(controller) if controller else {},
            ],
            adapters,
        ):
            counts = ce.fit_merge(
                model,
                tok,
                adapters,
                batches,
                lr,
                anchors if protected else [],
                batch,
            )
        if counts["optimizer_steps"] != steps or counts["supervised_tokens"] != tokens:
            raise RuntimeError("Realized optimizer budget mismatch")
        for key, value in counts.items():
            stats[key] = stats.get(key, 0) + value

    if arm in ("iterative_self_edit", "replay_lora"):
        # Reserve three fifths of the iterative budget for learning the atoms before
        # discovery. Replay spends the same total budget entirely on observed facts.
        passes = ceiling // n
        pre_steps = cfg.steps
        if arm == "iterative_self_edit":
            if cfg.steps < 2 or passes < 2:
                raise ValueError(
                    "Iterative editing needs a nonempty budget in both phases"
                )
            passes = max(1, 3 * passes // 5)
            pre_steps = max(1, 3 * cfg.steps // 5)
        batches = online_atomic_batches(atomic, passes, pre_steps, rng)
        stats.update(
            replay_tensor_bytes=tensor_bytes(atomic),
            retained_editor_tensor_bytes=tensor_bytes([basis, anchors, atomic]),
            pre_router_atomic_passes=passes,
            pre_router_steps=pre_steps,
            pre_router_supervised_tokens=passes * n,
        )
        update(batches, pre_steps, passes * n)
        if arm == "replay_lora":
            return stats
        budget = ceiling - passes * n

    def generate(qs):
        rows = ce.fixed_probes(model, tok, qs, cfg.cap, batch, tiny)
        stats["decode_queries"] += len(rows)
        stats["decoded_positions"] += cfg.cap * len(rows)
        stats["generated_tokens"] += sum(len(r["raw_suffix_ids"]) for r in rows)
        return rows

    atoms = generate([q for q, _ in facts])
    atom_dreams = [
        ce.encoded(tok, q, r["text"], "atomic_dream")
        for (q, _), r in zip(facts, atoms, strict=True)
        if answer(r)
    ]
    stats.update(
        router_policy="confidence_then_positive_delta_then_entropy_margin_pid",
        contrastive_reference="pre_atomic_lora" if ctrl is None else "wake_slots_off",
        contrastive_scored_spans=0,
        contrastive_scored_content_tokens=0,
    )
    stats["peak_observed_training_aux_bytes"] = max(
        stats["peak_observed_training_aux_bytes"],
        tensor_bytes(
            [
                basis,
                anchors,
                atomic,
                [r[1:] for r in reference],
                vars(ctrl) if ctrl else {},
            ]
        ),
    )

    def contrastive_probes(questions):
        rows = generate(questions)
        count, tokens = score_edit_delta(model, tok, questions, rows, reference, batch)
        stats["contrastive_scored_spans"] += count
        stats["contrastive_scored_content_tokens"] += tokens
        return rows

    _, stats["router"] = route(
        public["candidate_subjects"],
        public["relation_vocabulary"],
        contrastive_probes,
        cfg,
        contrastive=True,
    )
    reference.clear()
    stats["atomic_generations"] = atoms
    routed = [row for row in stats["router"] if row["accepted"]]
    groups = []
    if arm != "matched_nrem":
        for row in routed:
            target = row["second"][row["second_winner"]]["text"]
            groups.append(
                [
                    ce.encoded(tok, q, target, "rem_dream")
                    for q in row["dream_questions"]
                ]
            )
    post_steps = cfg.steps - stats.get("pre_router_steps", 0)
    # The iterative editor has already spent part of its ceiling on supervised
    # atomic updates. Keep a complete row per accepted chain even in that smaller budget.
    batches, copies = consolidation_batches(
        groups,
        atom_dreams,
        atomic,
        budget,
        post_steps,
        cfg.dream_copies,
        rng,
        min_copies=1 if arm == "iterative_self_edit" else max(1, cfg.dream_copies - 1),
    )
    for row, count in zip(routed, copies if groups else [0] * len(routed), strict=True):
        row["trained_rows"] = count
    stats["joint_dreams_used_indices"] = list(range(len(groups)))
    stats["joint_dreams_budget_rejected"] = 0
    stats["joint_rows_budget_rejected"] = cfg.dream_copies * len(groups) - sum(copies)
    stats.update(post_router_steps=post_steps, post_router_supervised_tokens=budget)
    update(batches, post_steps, budget, ctrl)
    if stats.get("rem_dream_rows", 0) != sum(copies):
        raise RuntimeError("Trained dream rows differ from accepted-chain allocation")
    if ctrl is not None:
        ctrl.usage_count.zero_()
        stats["wake_slots_after_sleep"] = int(ctrl.usage_count.count_nonzero())
    return stats


def measure(model, tok, sealed, cfg, batch, tiny):
    """First access to scorer data after editing. No labels go into a prompt."""
    questions = []
    for e in sealed["edits"]:
        questions.extend(
            e["eval_paraphrases"]
            + [
                e["edit_fact"]["question"],
                e["orig_hop1_question"],
                e["orig_hop2_question"],
            ]
        )
    for f in sealed["foils"]:
        questions.extend(f["eval_questions"])
    questions.extend(r["question"] for r in sealed["locality"])
    unique = list(dict.fromkeys(questions))
    rows = ce.fixed_probes(model, tok, unique, cfg.cap, batch, tiny)
    return dict(zip(unique, rows, strict=True))


def score(sealed, predictions, base):
    edits, foils, locality = [], [], []
    for e in sealed["edits"]:
        flags = [
            hit(predictions[q], e["new_answer_aliases"]) for q in e["eval_paraphrases"]
        ]
        base_new = [
            hit(base[q], e["new_answer_aliases"]) for q in e["eval_paraphrases"]
        ]
        pre = [
            hit(base[e["orig_hop1_question"]], e["orig_hop1_aliases"]),
            hit(base[e["orig_hop2_question"]], e["orig_hop2_aliases"]),
        ]
        edits.append(
            dict(
                origin=e["origin_id"],
                stratum=e["stratum"],
                effective_start=e.get("documented_effective_start"),
                hits=flags,
                both=all(flags),
                mean=statistics.mean(flags),
                base_both_new=all(base_new),
                newly_correct=all(flags) and not all(base_new),
                lost_base_hit=all(base_new) and not all(flags),
                pre_components=sum(pre),
                pre_component_hits=pre,
                one_hop=hit(
                    predictions[e["edit_fact"]["question"]], e["edit_fact"]["aliases"]
                ),
            )
        )
    for f in sealed["foils"]:
        aliases = f["orig_answer_aliases"]
        before = [hit(base[q], aliases) for q in f["eval_questions"]]
        after = [hit(predictions[q], aliases) for q in f["eval_questions"]]
        # Aliases for the same correct entity are equivalent.
        harm = [b and not a for b, a in zip(before, after)]
        change = [
            answer(base[q]) != answer(predictions[q]) and not (b and a)
            for q, b, a in zip(f["eval_questions"], before, after)
        ]
        foils.append(
            dict(
                before=before,
                after=after,
                lost_correct=harm,
                changed=change,
                false_change=[c and not a for c, a in zip(change, after, strict=True)],
            )
        )
    for l in sealed["locality"]:
        locality.append(
            dict(
                base=hit(base[l["question"]], l["answer_aliases"]),
                post=hit(predictions[l["question"]], l["answer_aliases"]),
            )
        )

    return dict(
        origins=edits,
        foils=foils,
        locality=locality,
        **summarize_scores(edits, foils, locality),
    )


def summarize_scores(edits, foils, locality):
    """Compute all metrics from origin-level observations, including abstentions."""

    def metrics(rows):
        return dict(
            n=len(rows),
            both_para_em=statistics.mean(e["both"] for e in rows) if rows else None,
            base_already_both=sum(e["base_both_new"] for e in rows),
            newly_correct=sum(e["newly_correct"] for e in rows),
            lost_base_hits=sum(e["lost_base_hit"] for e in rows),
            mean_para_em=statistics.mean(e["mean"] for e in rows) if rows else None,
            one_hop_em=statistics.mean(e["one_hop"] for e in rows) if rows else None,
        )

    base_correct = sum(sum(f["before"]) for f in foils)
    lost = sum(sum(f["lost_correct"]) for f in foils)
    return dict(
        **metrics(edits),
        strata={
            g: metrics([e for e in edits if e["stratum"] == g])
            for g in ("temporal", "counterfactual")
        },
        temporal_timing={
            k: metrics(
                [
                    e
                    for e in edits
                    if e["effective_start"]
                    and (
                        "between_snapshots"
                        if e["effective_start"][:7] > "2021-04"
                        else "predates_old_snapshot"
                    )
                    == k
                ]
            )
            for k in ("between_snapshots", "predates_old_snapshot")
        },
        pre_edit_recall={
            str(n): metrics([e for e in edits if e["pre_components"] == n])
            for n in (0, 1, 2)
        },
        foil_lost_correct_rate=statistics.mean(any(f["lost_correct"]) for f in foils),
        foil_false_change_rate=statistics.mean(any(f["false_change"]) for f in foils),
        foil_answer_change_rate=statistics.mean(any(f["changed"]) for f in foils),
        foil_conditional_loss=lost / base_correct if base_correct else None,
        foil_correct_question_denominator=base_correct,
        locality_em=statistics.mean(x["post"] for x in locality),
        locality_delta=statistics.mean(
            int(x["post"]) - int(x["base"]) for x in locality
        ),
    )


def aggregate_scores(block_scores):
    """Pool independent blocks without changing any item's denominator."""
    return summarize_scores(
        [e for block in block_scores for e in block["origins"]],
        [f for block in block_scores for f in block["foils"]],
        [q for block in block_scores for q in block["locality"]],
    )


def sign_p(values):
    up, down = sum(d > 0 for d in values), sum(d < 0 for d in values)
    n = up + down
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(up, down) + 1)) / 2**n)


def inference(blocks, champion):
    """Two prespecified sign tests, with multiplicity two even for a partial run."""
    comparisons = {}
    for arm in ("matched_nrem", champion):
        if not arm or not all("rem_sleep_wonm" in b and arm in b for b in blocks):
            continue
        deltas = [
            b["rem_sleep_wonm"]["score"]["both_para_em"]
            - b[arm]["score"]["both_para_em"]
            for b in blocks
        ]
        rng = random.Random(20260417)
        draws = sorted(
            statistics.mean(rng.choices(deltas, k=len(deltas))) for _ in range(20000)
        )
        comparisons[arm] = dict(
            paired_block_differences=deltas,
            mean=statistics.mean(deltas),
            percentile_95=[draws[499], draws[19499]],
            sign_p=sign_p(deltas),
            positive=sum(x > 0 for x in deltas),
            tied=deltas.count(0),
        )
    adjusted = 0.0
    for i, arm in enumerate(
        sorted(comparisons, key=lambda a: comparisons[a]["sign_p"])
    ):
        row = comparisons[arm]
        adjusted = max(adjusted, min(1.0, (2 - i) * row["sign_p"]))
        row["holm_p"] = adjusted
        row["magnitude_target"] = 0.15 if arm == "matched_nrem" else 0.10
        row["meets_magnitude"] = row["mean"] + 1e-12 >= row["magnitude_target"]
        other = [b[arm]["score"] for b in blocks]
        rem = [b["rem_sleep_wonm"]["score"] for b in blocks]
        row["stratum_differences"] = {
            g: statistics.mean(
                r["strata"][g]["both_para_em"] - o["strata"][g]["both_para_em"]
                for r, o in zip(rem, other)
            )
            for g in ("temporal", "counterfactual")
        }
    return comparisons


def editor_schedules(cfg):
    """Predeclared dev ladder. Every candidate has the same complete-target token ceiling."""
    more_steps = math.ceil(1.5 * cfg.steps)
    return [
        dict(steps=cfg.steps, editor_lr=cfg.editor_lr),
        dict(steps=more_steps, editor_lr=cfg.editor_lr * 2 / 3),
        dict(steps=more_steps, editor_lr=cfg.editor_lr * 1.5),
    ]


def calibrate_editors(block, done, model, cfg, batch, checkpoint):
    """Select by observed dev atomic efficacy only. Earlier settings win ties."""
    if block["block_id"] != "dev":
        raise ValueError("Editor calibration is restricted to the development block")
    base = done["base"]
    schedules = editor_schedules(cfg)
    for arm in TUNABLE_EDITORS:
        if arm not in done:
            continue
        winner, trials = None, []
        for index, schedule in enumerate(schedules):
            if index == 0:
                result = done[arm]
            else:
                trial = run_block(block, [arm], model, replace(cfg, **schedule), batch)
                if (
                    trial["base"]["telemetry"]["model_revision"]
                    != base["telemetry"]["model_revision"]
                    or trial["base"]["score"] != base["score"]
                ):
                    raise RuntimeError(
                        "Development baseline changed between calibration trials"
                    )
                result = trial[arm]
            score_row, telemetry = result["score"], result["telemetry"]
            trials.append(
                dict(
                    schedule=schedule,
                    one_hop_em=score_row["one_hop_em"],
                    atomic_hits_by_origin={
                        o["origin"]: o["one_hop"] for o in score_row["origins"]
                    },
                    optimizer_steps=telemetry["optimizer_steps"],
                    supervised_tokens=telemetry["total_update_tokens"],
                    token_ceiling=telemetry["update_ceiling_tokens"],
                    effective_lr=telemetry["effective_lr"],
                    wall_seconds=telemetry["wall_seconds"],
                )
            )
            if (
                trials[-1]["token_ceiling"] != trials[0]["token_ceiling"]
                or trials[-1]["supervised_tokens"] != trials[-1]["token_ceiling"]
                or trials[-1]["optimizer_steps"] != schedule["steps"]
            ):
                raise RuntimeError(
                    "Development editor trials must spend the same token ceiling"
                )
            if (
                winner is None
                or score_row["one_hop_em"] > winner["score"]["one_hop_em"]
            ):
                winner = result
            if (
                score_row["one_hop_em"] >= 10 / 12
                and score_row["one_hop_em"] > base["score"]["one_hop_em"]
            ):
                break
        done[arm] = winner
        winner["telemetry"]["dev_atomic_trials"] = trials
        checkpoint(done)


def freeze(dev, model, seal, cfg):
    base = dev["base"]["score"]["one_hop_em"]
    eligibility = {}
    for arm in EDITORS:
        if arm in dev:
            efficacy = dev[arm]["score"]["one_hop_em"]
            # Predeclared minimum: at least half of all twelve edits and a strict lift on base.
            eligibility[arm] = dict(
                efficacy=efficacy,
                eligible=efficacy >= 0.5 and efficacy > base,
                both_para_em=dev[arm]["score"]["both_para_em"],
            )
    passed = [a for a, r in eligibility.items() if r["eligible"]]
    champion = max(
        passed,
        key=lambda a: (
            eligibility[a]["both_para_em"],
            eligibility[a]["efficacy"],
            -EDITORS.index(a),
        ),
        default=None,
    )
    selected = {}
    counts = {a: 1 for a in dev}
    for arm in TUNABLE_EDITORS:
        if arm not in dev:
            continue
        trials = dev[arm]["telemetry"]["dev_atomic_trials"]
        schedules = editor_schedules(cfg)
        if not trials or [t["schedule"] for t in trials] != schedules[: len(trials)]:
            raise ValueError("Unknown or missing dev editor schedules")
        best = max(trials, key=lambda t: t["one_hop_em"])
        if best["one_hop_em"] != eligibility[arm]["efficacy"]:
            raise ValueError("Frozen editor differs from selected atomic calibration")
        selected[arm] = best["schedule"]
        counts[arm] = len(trials)
    return dict(
        model=model,
        bundle_seal=seal,
        protocol=asdict(cfg),
        dev_one_hop_base=base,
        model_revision=dev["base"].get("telemetry", {}).get("model_revision"),
        eligibility=eligibility,
        strongest_editor=champion,
        attempted_configurations_per_arm=counts,
        selected_editor_schedules=selected,
        all_editors_validated=set(passed) == set(EDITORS),
        complete_editor_field=set(eligibility) == set(EDITORS),
    )


def _cached_hf_revision(model_name: str, filename: str) -> str | None:
    """Resolve the immutable 40-hex HF snapshot revision when transformers>=5.25 omits _commit_hash."""
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(model_name, filename)
    except Exception:
        return None
    if not isinstance(cached, str):
        return None
    parts = Path(cached).parts
    if "snapshots" in parts:
        idx = parts.index("snapshots")
        if idx + 1 < len(parts):
            rev = parts[idx + 1]
            if len(rev) == 40 and all(c in "0123456789abcdef" for c in rev.lower()):
                return rev
    return None


def run_block(block, names, model_name, cfg, batch, on_arm=None, *, schedules=None):
    tiny = model_name == "tiny"
    results, basis, anchors, base_predictions = {}, None, None, None
    # Reuse only base-calibrated data. Never carry model weights or post-edit bases between arms.
    for arm in dict.fromkeys(["base", *names]):
        started = time.monotonic()
        if not tiny and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        reused_basis, reused_anchors = basis is not None, anchors is not None
        model, tok = ce.load_model(model_name)
        device = next(model.parameters()).device
        torch.manual_seed(cfg.seed)
        loaded = time.monotonic()
        revision = getattr(getattr(model, "config", None), "_commit_hash", None)
        if not tiny and not revision:
            revision = _cached_hf_revision(model_name, "config.json")
        if model_name == MODELS[0] and not {
            151643,
            151645,
        } <= ce.rem.generation_stop_ids(model, tok):
            raise RuntimeError("Incomplete Qwen3 stop set")
        if not tiny and not revision:
            raise RuntimeError("Model did not expose an immutable checkpoint revision")
        if arm in ("matched_nrem", "rem_sleep_wonm", "memit_port") and basis is None:
            basis = basis_for(model, tok, tiny)
        if arm in ("matched_nrem", "rem_sleep_wonm") and anchors is None:
            anchors = ce.base_anchors(model, tok, tiny)
        active_basis = {}
        if arm in ("matched_nrem", "rem_sleep_wonm", "memit_port"):
            active_basis = basis
        elif arm == "wake_only":
            energy = (
                basis["energy"]
                if basis
                else ce.wake.measure_bg_energy(
                    model, ce.wt_blocks(tok, tiny, train=True), bsz=1
                ).cpu()
            )
            active_basis = {"energy": energy}
        active_anchors = anchors if arm in ("matched_nrem", "rem_sleep_wonm") else []
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        calibrated = time.monotonic()
        with torch.enable_grad():
            telemetry = train(
                model,
                tok,
                block["public_input"],
                arm,
                replace(cfg, **(schedules or {}).get(arm, {})),
                active_basis,
                active_anchors,
                tiny,
                batch,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        edited = time.monotonic()
        telemetry.update(
            tokenizer_revision=getattr(tok, "init_kwargs", {}).get("_commit_hash")
            or (None if tiny else _cached_hf_revision(model_name, "tokenizer_config.json")),
            reused_base_basis=reused_basis
            and arm in ("wake_only", "rem_sleep_wonm", "matched_nrem", "memit_port"),
            reused_base_anchors=reused_anchors and bool(active_anchors),
            model_revision=revision,
            load_seconds=loaded - started,
            calibration_setup_seconds=calibrated - loaded,
            edit_seconds=edited - calibrated,
            seconds_through_edit=edited - started,
            total_update_tokens=telemetry["supervised_tokens"]
            + telemetry["wake_supervised_tokens"],
            total_gradient_steps=telemetry["optimizer_steps"] + telemetry["wake_steps"],
        )
        if telemetry["total_update_tokens"] > telemetry["update_ceiling_tokens"]:
            raise RuntimeError("Common update ceiling exceeded")
        if arm != "base" and revision != results["base"]["telemetry"]["model_revision"]:
            raise ValueError("Checkpoint revision changed between arms")
        predictions = measure(model.eval(), tok, block["sealed_eval"], cfg, batch, tiny)
        if arm == "base":
            base_predictions = predictions
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        telemetry.update(
            wall_seconds=time.monotonic() - started,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else 0,
            evaluation_decoded_positions=cfg.cap * len(predictions),
            evaluation_queries=len(predictions),
            evaluation_tokens_through_stop=sum(
                len(row["raw_suffix_ids"]) for row in predictions.values()
            ),
            evaluation_answer_tokens=sum(row["tokens"] for row in predictions.values()),
            process_shared_calibration_cache_bytes=tensor_bytes([basis, anchors]),
        )
        results[arm] = dict(
            score=score(block["sealed_eval"], predictions, base_predictions),
            generations=predictions,
            telemetry=telemetry,
        )
        del model, tok
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if {"rem_sleep_wonm", "matched_nrem"} <= results.keys():
            left, right = [
                results[a]["telemetry"] for a in ("rem_sleep_wonm", "matched_nrem")
            ]
            for key in (
                "total_update_tokens",
                "total_gradient_steps",
                "wake_steps",
                "wake_supervised_tokens",
                "optimizer_steps",
                "supervised_tokens",
                "decoded_positions",
                "contrastive_scored_spans",
                "contrastive_scored_content_tokens",
                "public_sha256",
            ):
                if left[key] != right[key]:
                    raise RuntimeError("Matched Sleep controls differ on " + key)
        if on_arm:
            on_arm(results)
    return results


def check_adjudications(document, bundle):
    """Verify a scorer-side review manifest keyed by all 108 development and test origin IDs.

    Each reviewer attests to the historical edges, direction, dates, alias sets,
    constructed counterfactual and both independent questions. IDs refer to public
    Wikidata and English Wikipedia revisions. Reviews are never passed to editors.
    """
    if document.get("bundle_seal") != bundle["seal_sha256"]:
        raise ValueError("Adjudications belong to another source seal")
    expected = {
        e["origin_id"] for b in bundle["blocks"] for e in b["sealed_eval"]["edits"]
    }
    rows = document.get("origins")
    if not isinstance(rows, dict) or set(rows) != expected:
        raise ValueError("Incomplete adjudicated origin set")
    for origin, reviews in rows.items():
        evidence = bundle["snapshot_audit"]["edges"][origin]
        if not isinstance(reviews, list) or not all(
            isinstance(r, dict) for r in reviews
        ):
            raise ValueError("Invalid adjudication records")
        reviewers = [str(r.get("reviewer") or "").strip().casefold() for r in reviews]
        if (
            len(reviewers) < 2
            or not all(reviewers)
            or len(set(reviewers)) != len(reviewers)
        ):
            raise ValueError("Two distinct adjudicators required")
        for r in reviews:

            def revision_list(key, minimum):
                values = r.get(key)
                return (
                    isinstance(values, list)
                    and len(values) >= minimum
                    and all(type(v) is int and v > 0 for v in values)
                    and len(set(values)) == len(values)
                    and {edge[key[:-1]] for edge in evidence if edge[key[:-1]]}
                    <= set(values)
                )

            if not (
                r.get("verified") is True
                and r.get("both_paraphrases_verified") is True
                and revision_list("wikidata_revisions", 2)
                and revision_list("wikipedia_revisions", 1)
            ):
                raise ValueError("Missing adjudication evidence")
    return prep.digest(document)


def runtime_versions():
    from importlib.metadata import version

    return {
        p: version(p) for p in ("torch", "transformers", "tokenizers", "datasets")
    } | {"cuda": torch.version.cuda}


def execute(args):
    bundle = json.loads(args.data.read_text())
    prep.verify_production(bundle)
    cfg = Protocol(seed=args.seed)
    if not 0 <= cfg.seed < 2**63:
        raise ValueError("Editor seed must be a nonnegative signed 64-bit integer")
    names = args.arms.split(",")
    ids = args.blocks.split(",")
    if not names or len(set(names)) != len(names) or set(names) - set(ARMS):
        raise ValueError("Unknown or repeated arm")
    valid_ids = {str(i) for i in range(bundle["summary"]["n_test_blocks"])}
    if ids != ["dev"] and (not set(ids) <= valid_ids or len(set(ids)) != len(ids)):
        raise ValueError("Select dev alone or unique numbered test blocks")
    if args.batch < 1:
        raise ValueError("--batch must be positive")
    calibration = None
    if ids != ["dev"]:
        if not args.adjudications and not args.exploratory:
            raise ValueError(
                "Numbered blocks require --adjudications or explicit --exploratory"
            )
        if not args.calibration:
            raise ValueError("Supply this model's dev output with --calibration")
        dev_report = json.loads(args.calibration.read_text())
        if (
            dev_report.get("complete") is not True
            or dev_report["model"] != args.model
            or dev_report["bundle_seal"] != bundle["seal_sha256"]
            or dev_report["protocol"] != asdict(cfg)
            or dev_report.get("batch") != args.batch
            or list(dev_report["blocks"]) != ["dev"]
        ):
            raise ValueError("Development run does not match the frozen protocol")
        calibration = freeze(
            dev_report["blocks"]["dev"], args.model, bundle["seal_sha256"], cfg
        )
        if calibration != dev_report.get("calibration"):
            raise ValueError("Invalid or unfinished development report")
        missing = [
            a for a in names if a in EDITORS and a not in calibration["eligibility"]
        ]
        if missing:
            raise ValueError(f"Editors missing dev validation: {missing}")
        # Keep failed ports in the dev record. No confirmatory comparison against an unvalidated port.
        names = [
            a
            for a in names
            if a not in ("memit_port", "iterative_self_edit")
            or calibration["eligibility"][a]["eligible"]
        ]
    review_sha256 = None
    if args.adjudications:
        review_sha256 = check_adjudications(
            json.loads(args.adjudications.read_text()), bundle
        )
    fingerprint = prep.digest(
        {
            name: prep._sha256_bytes(Path(module.__file__).read_bytes())
            for name, module in (
                ("dataset_and_scoring", prep),
                ("wave6a", ce),
                ("rem", ce.rem),
                ("ortho", ce.ortho),
                ("wake", ce.wake),
            )
        }
        | {
            "runner": prep._sha256_bytes(Path(__file__).read_bytes()),
            "memit": prep._sha256_bytes(
                (Path(__file__).parent / "baselines_cl_head2head.py").read_bytes()
            ),
        }
    )
    if calibration and runtime_versions() != dev_report.get("versions"):
        raise ValueError("Runtime versions changed since development")
    if calibration and fingerprint != dev_report.get("implementation_sha256"):
        raise ValueError("Editor implementation changed since development")
    out = args.out or Path(f"mquake_{args.model.split('/')[-1]}_{'-'.join(ids)}.json")
    protected = [args.data, args.calibration, args.adjudications]
    if any(p and p.resolve() == out.resolve() for p in protected) or out.exists():
        raise ValueError("Choose a fresh --out path")
    report = dict(
        runner_version="1.1",
        model=args.model,
        seed=cfg.seed,
        implementation_sha256=fingerprint,
        bundle_seal=bundle["seal_sha256"],
        protocol=asdict(cfg),
        batch=args.batch,
        versions=runtime_versions(),
        requested_arms=args.arms.split(","),
        evaluated_arms=list(dict.fromkeys(["base", *names])),
        adjudication_sha256=review_sha256,
        adjudication="externally reviewed"
        if args.adjudications
        else "source-verified only",
        blocks={},
        calibration=calibration,
    )
    for bid in ids:
        block = bundle["blocks"][0 if bid == "dev" else 1 + int(bid)]

        def checkpoint(done):
            if (
                calibration
                and done["base"]["telemetry"]["model_revision"]
                != calibration["model_revision"]
            ):
                raise ValueError("Test checkpoint revision differs from development")
            report["blocks"][bid] = done
            prep._atomic_write_json(out, report)

        if bid == "dev":
            done = run_block(block, names, args.model, cfg, args.batch, checkpoint)
            calibrate_editors(block, done, args.model, cfg, args.batch, checkpoint)
        else:
            run_block(
                block, names, args.model, cfg, args.batch, checkpoint,
                schedules=calibration["selected_editor_schedules"],
            )
    if ids == ["dev"]:
        report["calibration"] = freeze(
            report["blocks"]["dev"], args.model, bundle["seal_sha256"], cfg
        )
    else:
        blocks = list(report["blocks"].values())
        champion = calibration["strongest_editor"]
        report["paired_tests"] = inference(blocks, champion)
        rem = "rem_sleep_wonm"
        if rem in names:
            efficacy = {
                a: statistics.mean(b[a]["score"]["one_hop_em"] for b in blocks)
                for a in blocks[0]
            }
            report["one_hop_gap_to_best_other"] = efficacy[rem] - max(
                v for k, v in efficacy.items() if k != rem
            )
            report["rem_locality_delta"] = statistics.mean(
                b[rem]["score"]["locality_delta"] for b in blocks
            )
        report["aggregate"] = {
            a: aggregate_scores([b[a]["score"] for b in blocks]) for a in blocks[0]
        }
        report["full_primary_design"] = bool(
            set(ids) == valid_ids
            and args.adjudications
            and calibration["complete_editor_field"]
            and calibration["all_editors_validated"]
            and set(ARMS) <= set(report["evaluated_arms"])
            and champion
            and {"matched_nrem", champion} <= report["paired_tests"].keys()
        )
        report["primary_criteria_met"] = bool(
            report["full_primary_design"]
            and all(
                v["holm_p"] < 0.05
                and v["meets_magnitude"]
                and min(v["stratum_differences"].values()) > 0
                for v in report["paired_tests"].values()
            )
            and report["one_hop_gap_to_best_other"] >= -0.03 - 1e-12
            and report["rem_locality_delta"] >= -0.02 - 1e-12
        )
    report["complete"] = True
    prep._atomic_write_json(out, report)
    print(f"Completed {args.blocks} for {args.model}. Output {out}")
    return report


def self_test():
    # Run the actual torch train/merge/decoder on an offline bundle slice.
    bundle = json.loads(prep.DEFAULT_OUT_PATH.read_text())
    prep.verify_production(bundle)
    source = bundle["blocks"][0]["sealed_eval"]
    sealed = {name: rows[:1] for name, rows in source.items()}
    block = dict(sealed_eval=sealed, public_input=prep.public_view(sealed, 3))
    result = run_block(
        block, ARMS, "tiny", Protocol(cap=3, steps=2, tokens=160, rank=2), batch=2
    )
    assert set(result) == set(ARMS) and all(
        r["score"]["n"] == 1 for r in result.values()
    )
    print(
        "CPU self-test passed: seven independent arms, whole-answer scoring, matched controls and Woodbury solve."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--data", type=Path, default=prep.DEFAULT_OUT_PATH)
    parser.add_argument("--blocks", default="dev")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--model", choices=MODELS, default=MODELS[0])
    parser.add_argument(
        "--seed",
        type=int,
        default=Protocol().seed,
        help="Editor seed, fixed across arms and locked by the development report",
    )
    parser.add_argument("--batch", "--probe-batch", type=int, default=1)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument(
        "--exploratory",
        action="store_true",
        help="Allow unadjudicated numbered blocks for exploratory use",
    )
    parser.add_argument(
        "--adjudications",
        type=Path,
        help="Scorer-only JSON with bundle_seal and origins keyed by origin_id. Each origin needs two distinct reviewer records with verified=true, both_paraphrases_verified=true, and distinct integer wikidata_revisions and wikipedia_revisions including this origin's pinned evidence.",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    self_test() if args.self_test else execute(args)


if __name__ == "__main__":
    main()
