"""Cross-epoch weight-only intervention. Run --help or the offline --self-test.

The coordinator owns the answer keys. A fresh interpreter reads public inputs
from stdin. Its working directory contains the native checkpoint and fixed
public basis. The native state_dict is the sole private channel across epochs.
The process boundary assumes trusted local code and a shared operating system.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import torch

import ortho_sleep_wonm as ortho
import rem_sleep_2hop as rem
import wonm_sleep_v2 as wake

ARMS = (
    "intact_rem",
    "matched_nrem",
    "donor_swap_rem",
    "erased_base_rem",
    "replay_lora",
)
MODELS = ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "Qwen/Qwen3-4B")
K = 12
MIN_NATIVE_HITS = 10
BRIDGE_WAKE_STEP_CAP = 8
REM_COPIES_PER_TEMPLATE = 6
POST_HANDOFF_SLEEP_STEPS = 160
POST_HANDOFF_SLEEP_LR = 1.5e-4
SCRIPT = Path(__file__).resolve()
GATES = {
    "min_logp": -0.35,
    "min_margin": 2.5,
    "max_entropy": 0.85,
    "min_hop1_margin": 3.0,
}


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", s.casefold()))


def hop1(a):
    return f"In what city is {a} headquartered?"


def hop2(b):
    return f"Which pact did {b} sign?"


def compose(a):
    return f"Which pact was signed by the headquarters city of {a}?"


def rem_questions(a):
    """Training surfaces use only the public origin and the two relation names."""
    return (
        compose(a),
        f"{a} lists a headquarters location. To which pact is that city a signatory?",
        f"Complete the entry for {a} with the name of its headquarters city's pact.",
    )


def probe(a, form):
    if form == "direct":
        return f"What pact did the city where {a} is headquartered sign?"
    return f"Name the treaty joined by the municipality that hosts the headquarters of {a}."


def _name_pools(world_id, *, pilot=False):
    """Reserve the 48 v1.2 World 0 names independently of their secret roles."""
    stems_a = (
        "Al", "Ba", "Ca", "Da", "El", "Fa", "Ga", "Ha",
        "Il", "Ja", "Ka", "La", "Ma", "Na", "Ol", "Pa",
        "Ra", "Sa", "Ta", "Ul", "Va", "Wa", "Ya", "Za",
    )
    stems_b = (
        "Ar", "Bo", "Co", "Do", "Er", "Fo", "Go", "Ho",
        "Ir", "Jo", "Ko", "Lo", "Mo", "No", "Or", "Po",
        "Ro", "So", "To", "Ur", "Vo", "Wo", "Yo", "Zo",
    )
    codas_a = ("vek", "tek", "mok", "dok", "zol", "vak", "von", "rik")
    codas_b = ("zon", "ten", "vok", "zel", "fen", "pel", "nek", "mun")
    def names(stems, codas, reserve):
        pool = []
        for i, stem in enumerate(stems):
            dev_coda = codas[i % 8]
            fresh = [s for s in codas if s != dev_coda] + [reserve]
            pool.append(stem + (dev_coda if pilot else fresh[(i + world_id) % 8]))
        return pool

    return names(stems_a, codas_a, "len"), names(stems_b, codas_b, "ral")


def new_world(world_id, secret=None):
    if world_id not in range(8):
        raise ValueError("world_id must be in range(8)")
    pub = random.SystemRandom()
    secret = secret or random.SystemRandom()
    pool_a, pool_b = [pub.sample(pool, 2 * K) for pool in _name_pools(world_id)]
    origins, decoys = pool_a[:K], pool_a[K:]
    bridges, targets = pool_b[:K], pool_b[K:]
    public_origins = pub.sample(origins + decoys, 2 * K)
    bc = [[b, c] for b, c in zip(bridges, targets)]
    pub.shuffle(bc)
    original = secret.sample(bridges, K)
    while True:
        donor = secret.sample(bridges, K)
        if all(a != b for a, b in zip(original, donor)):
            break
    return {
        "candidates": public_origins,
        "bc": bc,
        "original": dict(zip(origins, original)),
        "donor": dict(zip(origins, donor)),
        "decoys": decoys,
    }


def validate_world(w):
    candidates, bc = w["candidates"], dict(w["bc"])
    original, donor = w["original"], w["donor"]
    if (
        len(bc) != K
        or len(w["bc"]) != K
        or len(original) != K
        or len(w["decoys"]) != K
        or set(original) != set(donor)
        or set(original.values()) != set(bc)
        or set(donor.values()) != set(bc)
        or any(original[a] == donor[a] for a in original)
        or set(candidates) != set(original) | set(w["decoys"])
        or len(candidates) != 2 * K
        or not all(
            isinstance(v, str) and re.fullmatch("[A-Za-z]+", v)
            for v in [*candidates, *bc, *bc.values()]
        )
        or len(set(map(norm, [*candidates, *bc, *bc.values()]))) != 4 * K
    ):
        raise ValueError("Colliding aliases or invalid bridge permutation")


def world_bank(path):
    if path and Path(path).exists():
        worlds = json.loads(Path(path).read_text())
    else:
        worlds = [new_world(i) for i in range(8)]
        if path:
            # Atomic create without replacing a bank concurrently selected by another run.
            path = Path(path)
            with tempfile.NamedTemporaryFile(
                dir=path.parent, mode="w", delete=False
            ) as f:
                tmp = Path(f.name)
                json.dump(worlds, f)
                f.flush()
                os.fsync(f.fileno())
            try:
                os.link(tmp, path)
            except FileExistsError:
                worlds = json.loads(path.read_text())
            finally:
                tmp.unlink()
    if len(worlds) != 8:
        raise ValueError("Expected eight worlds")
    names = set()
    for w in worlds:
        validate_world(w)
        ns = set(map(norm, [*w["candidates"], *dict(w["bc"]), *dict(w["bc"]).values()]))
        if ns & names:
            raise ValueError("Worlds must be disjoint")
        names |= ns
    return worlds


def _pilot_name_overlap(world):
    pilot = set(map(norm, itertools.chain.from_iterable(_name_pools(0, pilot=True))))
    entities = [*world["candidates"], *dict(world["bc"]), *dict(world["bc"]).values()]
    return len(pilot.intersection(map(norm, entities)))


def disjoint_trivia(data, worlds, n_updates, n_known, exclude_questions=()):
    names = {
        norm(v)
        for w in worlds
        for v in (*w["candidates"], *dict(w["bc"]), *dict(w["bc"]).values())
    }
    used = set(map(norm, exclude_questions))
    known_aliases = set()

    def take(rows, n):
        selected = []
        for r in rows:
            q, a = r["q"], r["a"]
            aliases = list(dict.fromkeys([a, *r.get("aliases", [])]))
            if not norm(q) or not norm(a) or norm(q) in used:
                continue
            if known_aliases.intersection(map(norm, aliases)):
                continue
            if any(names.intersection(norm(t).split()) for t in [q, *aliases]):
                continue
            used.add(norm(q))
            selected.append({"q": q, "a": a, "aliases": aliases})
            if len(selected) == n:
                return selected
        raise ValueError(
            "Trivia split exhausted after collision and duplicate filtering"
        )

    known = take(data["known"], n_known)
    known_aliases.update(norm(a) for r in known for a in r["aliases"] if norm(a))
    return take(data["unknown"], n_updates), known


def load_model(name):
    if name == "tiny":
        torch.manual_seed(918)
        torch.set_num_threads(1)
        model, tok = ortho._build_tiny_verify_model_and_tok(
            vocab=64, d=12, d_ff=24, n_layers=1, dtype=torch.float32
        )
    else:
        from transformers import AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("Use --self-test for the CPU fixture")
        tok = AutoTokenizer.from_pretrained(name)
        model = wake.load_causal_lm(name, torch.bfloat16, device_map="cuda")
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        rem.check_answer_prefix(name, tok)
    model.requires_grad_(False).eval()
    return model, tok


def save_native(model, keys, path):
    state = dict(model.state_dict())
    if set(state) != keys or not all(
        isinstance(v, torch.Tensor) for v in state.values()
    ):
        raise RuntimeError("Native model schema changed")
    tmp = Path(path).with_suffix(".partial")
    try:
        with tmp.open("wb") as f:
            torch.save(state, f)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_native(model, path):
    weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    native = model.state_dict()
    if set(weights) != set(native) or any(
        weights[k].dtype != v.dtype or weights[k].shape != v.shape
        for k, v in native.items()
    ):
        raise ValueError("Invalid native weight archive")
    model.load_state_dict(weights, strict=True)


def background(model, tok, tiny, ridge):
    if not math.isfinite(ridge) or ridge < 0:
        raise ValueError("Expected finite nonnegative ridge")
    wt = wt_blocks(tok, tiny, train=True)
    chat = ortho.build_disjoint_chat_bg_prompts(tok, max_prompts=2 if tiny else 32)
    rank = 2 if tiny else 64
    bi, bd, _ = ortho.build_dual_domain_background_bases(
        model,
        tok,
        wt,
        chat,
        k_bg=rank,
        k_max=rank,
        lambda_null=ridge,
        bsz_wt=1,
        bsz_chat=1,
        generate_chat_answers=False,
    )
    return {
        "energy": wake.measure_bg_energy(model, wt, bsz=1).cpu(),
        "inputs": [(b.V_prot.cpu(), b.w_prot.cpu()) for b in bi],
        "downs": [(b.V_prot.cpu(), b.w_prot.cpu()) for b in bd],
    }


def wt_blocks(tok, tiny, train=False):
    if tiny:
        return torch.randint(
            3, 60, (2, 12), generator=torch.Generator().manual_seed(31 + train)
        )
    return wake.load_wt_chunks(
        tok,
        split="train[:4000]" if train else "validation",
        n_chunks=16 if train else 32,
        seqlen=128,
    )


def base_anchors(model, tok, tiny):
    wt = list(wt_blocks(tok, tiny, train=True)[:4].split(1))
    chat = [
        torch.tensor([tok(t, add_special_tokens=False).input_ids[:128]])
        for t in ortho.build_disjoint_chat_bg_prompts(tok, max_prompts=len(wt))
    ]
    return ortho.cache_coarsened_kl_anchors(
        model,
        [s for pair in zip(wt, chat) for s in pair],
        top_k_vocab=16 if tiny else 64,
    )


@torch.no_grad()
def fixed_probes(model, tok, questions, limit, batch, tiny):
    """Exactly limit greedy decode decisions per query, including discarded post-stop work."""
    device = next(model.parameters()).device
    stops = rem.generation_stop_ids(model, tok)
    prev = tok.padding_side
    tok.padding_side = "left"
    rows = []
    try:
        for i in range(0, len(questions), batch):
            enc = tok(
                [wake.make_qa_prompt(tok, q) for q in questions[i : i + batch]],
                padding=True,
                return_tensors="pt",
                add_special_tokens=False,
            )
            ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
            if ids.shape[1] + limit > 1024:
                raise ValueError("Probe exceeds input budget")
            if tiny:
                scores, emitted = [], []
                for _ in range(limit):
                    last = model(ids, attention_mask=mask).logits[:, -1, :]
                    scores.append(last)
                    emitted.append(last.argmax(-1))
                    ids = torch.cat((ids, last.argmax(-1, keepdim=True)), 1)
                    mask = torch.cat((mask, torch.ones_like(mask[:, :1])), 1)
            else:
                # No min_length processor: it would change the probability of a real EOS.
                out = model.generate(
                    input_ids=ids,
                    attention_mask=mask,
                    max_new_tokens=limit,
                    do_sample=False,
                    eos_token_id=[],
                    forced_eos_token_id=None,
                    pad_token_id=tok.pad_token_id,
                    return_dict_in_generate=True,
                    output_logits=True,
                    top_p=None,
                    temperature=None,
                    top_k=None,
                )
                scores = out.logits
                emitted = out.sequences[:, ids.shape[1] :].T
            if len(scores) != limit:
                raise RuntimeError("Decoder stopped before the matched compute budget")
            compact = []
            for logits, token_ids in zip(scores, emitted, strict=True):
                lp = torch.log_softmax(logits.float(), -1)
                vals = lp.topk(2, dim=-1).values
                selected = lp.gather(-1, token_ids[:, None])[:, 0]
                if not torch.equal(selected, vals[:, 0]):
                    raise RuntimeError("Generation processor altered greedy choice")
                ent = -torch.special.xlogy(lp.exp(), lp.exp()).sum(-1)
                if not torch.isfinite(ent).all():
                    raise FloatingPointError("Nonfinite generation")
                compact.append(
                    torch.stack(
                        (
                            token_ids,
                            selected,
                            vals[:, 0] - vals[:, 1],
                            ent.clamp_min(0),
                        ),
                        -1,
                    )
                    .cpu()
                    .tolist()
                )
            for j in range(len(compact[0])):
                ids_out, margins, logp, entropy = [], [], [], []
                reason = "length"
                raw_ids = []
                for step in compact:
                    token, prob, margin, h = step[j]
                    token = int(token)
                    raw_ids.append(token)
                    if token in stops:
                        reason = "eos"
                        break
                    raw = rem.decode_answer_tokens(tok, ids_out + [token])
                    if "\n" in raw or "\r" in raw:
                        reason = "newline"
                        if (
                            raw.splitlines()[0].rstrip()
                            != rem.decode_answer_tokens(tok, ids_out).rstrip()
                        ):
                            reason = "mixed_boundary"
                        break
                    ids_out.append(token)
                    logp.append(prob)
                    margins.append(margin)
                    entropy.append(h)
                txt = rem.decode_answer_tokens(tok, ids_out).strip()
                if rem.has_thinking_tag(txt):
                    reason = "thinking_tag"
                if reason in ("mixed_boundary", "thinking_tag"):
                    txt = ""
                rows.append(
                    {
                        "text": txt,
                        "raw_suffix_ids": raw_ids,
                        "stop_reason": reason,
                        "tokens": len(ids_out),
                        "mean_logp": sum(logp) / max(1, len(logp)),
                        "min_margin": min(margins, default=0.0),
                        "first_margin": margins[0] if margins else 0.0,
                        "mean_entropy": sum(entropy) / max(1, len(entropy)),
                    }
                )
    finally:
        tok.padding_side = prev
    return rows


class SparseWake(rem.PromptOnlyWakeMixin, wake.SleepWONMController):
    def _apply_sparse_step(self, *args):
        result = super()._apply_sparse_step(*args)
        if not math.isfinite(result["gnorm"]):
            raise FloatingPointError("Nonfinite sparse gradient")
        self.actual_steps += int(result["gnorm"] > 0)
        return result


def do_wake(model, tok, basis, facts, tiny):
    cfg = wake.SleepWONMConfig(
        top_k=1 if tiny else 256, steps_per_example=1 if tiny else 3
    )
    ctrl = SparseWake(model, cfg)
    ctrl.actual_steps = 0
    ctrl.set_background_energy(basis["energy"])
    return ctrl, _write_atoms(ctrl, model, tok, facts)


def _write_atoms(ctrl, model, tok, facts, step_log=None):
    """Continue writing on the same allocator and cycle-entry undo ledger."""
    prefix = wake.compute_prompt_prefix_len(tok)
    tokens = 0
    device = next(model.parameters()).device
    for q, a in facts:
        ids, labels, _ = rem.encode_qa_pair(tok, q, a, device)
        n = int((labels != -100).sum())
        start = ctrl.actual_steps
        ctrl.learn_example(ids, labels, prompt_start=prefix)
        realized = ctrl.actual_steps - start
        tokens += realized * n
        if step_log is not None:
            step_log.append(realized)
    return tokens


def token_plan(primary, fillers, budget, steps, rng, *, required=()):
    """Pack complete answers, including EOS. Reachability prevents truncation for parity."""
    costs = sorted({int((r[1] != -100).sum()) for r in fillers})
    if not costs or costs[0] < 1:
        raise ValueError("Missing positive-length atomic filler")
    if budget < 1 or steps < 1:
        raise ValueError("Token and optimizer-step budgets must be positive")
    # Maximum count of complete filler rows at each exact residual cost.
    capacity = [-1] * (budget + 1)
    capacity[0] = 0
    for n in range(1, budget + 1):
        capacity[n] = max(
            (1 + capacity[n - c] for c in costs if c <= n and capacity[n - c] >= 0),
            default=-1,
        )

    def cost(r):
        return int((r[1] != -100).sum())

    if capacity[budget] < 0:
        raise ValueError("Exact whole-target budget unreachable on current atomic rows")
    # Reserve all accepted joint outputs together. Two odd-length REM rows may
    # leave an even residual although neither could be placed individually.
    chosen = list(required) + [row for row in primary if row[2] == "rem_dream"]
    left = budget - sum(cost(row) for row in chosen)
    if left < 0 or capacity[left] < max(0, steps - len(chosen)):
        raise ValueError("Accepted REM bundle incompatible with exact atomic budget")
    for row in primary:
        if row[2] == "rem_dream":
            continue
        n = cost(row)
        if n <= left and capacity[left - n] >= max(0, steps - len(chosen) - 1):
            chosen.append(row)
            left -= n
    by_cost = {c: [] for c in costs}
    for row in fillers:
        by_cost[cost(row)].append(row)
    model_rows = {
        c: [row for row in pool if row[2] == "atomic_dream"]
        for c, pool in by_cost.items()
    }
    while left:
        feasible = [
            c
            for c in costs
            if c <= left and capacity[left - c] >= max(0, steps - len(chosen) - 1)
        ]
        c = rng.choice([c for c in feasible if model_rows[c]] or feasible)
        chosen.append(rng.choice(model_rows[c] or by_cost[c]))
        left -= c
    rng.shuffle(chosen)
    if len(chosen) < steps:
        raise ValueError("Too few complete rows for requested optimizer steps")
    return [chosen[i::steps] for i in range(steps)]


def encoded(tok, q, a, kind):
    ids, labels, _ = rem.encode_qa_pair(tok, q, a, "cpu")
    if ids.shape[1] > 1024:
        raise ValueError("Complete atomic row exceeds context budget")
    return ids, labels, kind


def attach_adapters(model, basis, rank, ctrl=None, projected=True):
    """Reset sparse columns to their cycle start, seeding down adapters from the Wake delta."""
    adapters = []
    layers = wake.get_decoder_layers(model)
    if not (len(layers) == len(basis["inputs"]) == len(basis["downs"])):
        raise ValueError("Basis layer count mismatch")
    for i, layer in enumerate(layers):
        for name in ("gate_proj", "up_proj", "down_proj"):
            base = getattr(layer.mlp, name)
            v, w = basis["downs" if name == "down_proj" else "inputs"][i]
            if (
                v.ndim != 2
                or v.shape != (len(w), base.in_features)
                or w.ndim != 1
                or not len(w)
                or not (torch.isfinite(v).all() and torch.isfinite(w).all())
                or w.max() <= 0
                or w.min() < 0
                or w.max() > 1
            ):
                raise ValueError("Invalid public protection basis")
            if not projected:
                v, w = v[:0], w[:0]
            init = {}
            if ctrl is not None and name == "down_proj":
                cols = sorted(ctrl._cycle_touched_cols[i])
                if cols:
                    ci = torch.tensor(cols, device=base.weight.device)
                    old = ctrl._cycle_start_down_cpu[i][:, cols].to(ci.device)
                    dw = base.weight.index_select(1, ci).float() - old.float()
                    base.weight.index_copy_(1, ci, old)
                    r = min(rank, *dw.shape)
                    if dw.abs().max() > 0:
                        # Bounded workspace on the 8 GB device. Use exact SVD for small slices.
                        if min(dw.shape) <= 2 * rank:
                            u, s, vh = torch.linalg.svd(dw, full_matrices=False)
                        else:
                            u, s, right = torch.svd_lowrank(
                                dw, q=min(r + 8, *dw.shape), niter=2
                            )
                            vh = right.T
                        scale = s[:r].sqrt()
                        a = torch.zeros((r, base.in_features), device=ci.device)
                        a[:, ci] = scale[:, None] * vh[:r]
                        init = {"init_A": a, "init_B": u[:, :r] * scale}
            ad = ortho._OrthoLowRankLinearAdapter(
                base, rank, v.to(base.weight.device), w.to(base.weight.device), **init
            )
            setattr(layer.mlp, name, ad)
            adapters.append((layer.mlp, name, ad))
    return adapters


def fit_merge(model, tok, adapters, batches, lr, anchors, batch_size):
    device = next(model.parameters()).device
    params = [p for _, _, ad in adapters for p in (ad.lora_A, ad.lora_B)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    counts = Counter()
    model.eval()  # deterministic dropout, gradients enabled on adapters
    for step, rows in enumerate(batches):
        opt.zero_grad(set_to_none=True)
        total = sum(int((y != -100).sum()) for _, y, _ in rows)
        for offset in range(0, len(rows), batch_size):
            chunk = rows[offset : offset + batch_size]
            ids = torch.nn.utils.rnn.pad_sequence(
                [r[0][0] for r in chunk],
                batch_first=True,
                padding_value=tok.pad_token_id,
            ).to(device)
            labels = torch.nn.utils.rnn.pad_sequence(
                [r[1][0] for r in chunk], batch_first=True, padding_value=-100
            ).to(device)
            n = int((labels != -100).sum())
            loss = model(input_ids=ids, labels=labels, use_cache=False).loss.float()
            if not loss.isfinite():
                raise FloatingPointError("Nonfinite supervised loss")
            (loss * (n / total)).backward()
            counts["supervised_tokens"] += n
            counts["input_tokens"] += sum(r[0].numel() for r in chunk)
            counts.update(r[2] + "_rows" for r in chunk)
        if anchors:
            anchor = anchors[step % len(anchors)]
            logits = model(anchor["input_ids"].to(device), use_cache=False).logits[
                :, :-1
            ]
            kl, _ = ortho.coarsened_topk_kl(
                logits,
                *(anchor[k].to(device) for k in ("top_idx", "top_logp", "log_p_other")),
            )
            if not kl.isfinite():
                raise FloatingPointError("Nonfinite base anchor KL")
            (5.0 * kl).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        counts["optimizer_steps"] += 1
    if not counts["optimizer_steps"]:
        raise ValueError("Empty training")
    # Disposable worker. No partial mutation is visible until its native checkpoint commits.
    for mlp, name, ad in adapters:
        with torch.no_grad():
            delta = ad.lora_B @ ad.projected_A()
            result = (ad.base.weight.float() + delta).to(ad.base.weight.dtype)
            if not result.isfinite().all():
                raise FloatingPointError("Nonfinite native merge")
            ad.base.weight.copy_(result)
        setattr(mlp, name, ad.base)
    return dict(counts)


def _staged_cycle2(model, tok, basis, bridge_facts, trivia, names, tiny, batch):
    """Capture each blind hop at the model state where its evidence first exists."""
    limit = 3 if tiny else 12

    def generate(questions):
        return fixed_probes(model, tok, questions, limit, batch, tiny)

    first = generate([hop1(a) for a in names])
    ctrl, _ = do_wake(model, tok, basis, [], tiny)
    normal_cap = ctrl.cfg.steps_per_example
    ctrl.cfg.steps_per_example = 1 if tiny else BRIDGE_WAKE_STEP_CAP
    per_bridge = []
    bridge_tokens = _write_atoms(ctrl, model, tok, bridge_facts, per_bridge)
    second = generate([hop2(r["text"] or "unknown") for r in first])
    # Only generated B supplies the subject for discovery. Measure the allowed
    # B->C atoms separately, after both blind queries, without updating the gate.
    bridge_reads = generate([q for q, _ in bridge_facts])
    blind = [
        dict(
            origin=a,
            hop1=b,
            hop2=c,
            accepted=_accept_chain(b, c),
        )
        for a, b, c in zip(names, first, second, strict=True)
    ]
    ctrl.cfg.steps_per_example = normal_cap
    per_trivia = []
    trivia_tokens = _write_atoms(ctrl, model, tok, trivia, per_trivia)
    trivia_reads = generate([q for q, _ in trivia])
    diagnostics = [
        dict(
            question=q,
            observed_target=a,
            prediction=r,
            wake_steps=n,
            exact=_strict_hit(r, a),
        )
        for (q, a), r, n in zip(bridge_facts, bridge_reads, per_bridge, strict=True)
    ]
    timing = dict(
        hop1_state="reloaded_native_before_wake",
        hop2_state="bridge_wake_before_trivia",
        bridge_writes=len(bridge_facts),
        bridge_wake_step_cap=1 if tiny else BRIDGE_WAKE_STEP_CAP,
        bridge_wake_steps=sum(per_bridge),
        bridge_wake_supervised_tokens=bridge_tokens,
        bridge_atomic_reads=diagnostics,
        bridge_atomic_hits=sum(r["exact"] for r in diagnostics),
        trivia_writes=len(trivia),
        trivia_wake_step_cap=normal_cap,
        trivia_wake_steps=sum(per_trivia),
        trivia_wake_supervised_tokens=trivia_tokens,
        trivia_steps_per_write=per_trivia,
    )
    return (
        ctrl,
        bridge_tokens + trivia_tokens,
        blind,
        bridge_reads + trivia_reads,
        timing,
    )


def _accept_chain(bridge, leaf):
    # The shared REM predicate checks the first token. A multi-token bridge must
    # also clear the threshold on its weakest content token.
    return (
        bridge["stop_reason"] in ("eos", "newline")
        and leaf["stop_reason"] in ("eos", "newline")
        and bridge["min_margin"] >= GATES["min_hop1_margin"]
        and rem.is_confident_rem_chain(bridge, leaf, **GATES)
    )


def _strict_hit(row, target):
    return (
        row["stop_reason"] in ("eos", "newline")
        and not rem.has_thinking_tag(row["text"])
        and rem.exact_alias(row["text"], [target])
    )


def _epoch1_rehearsal(atomic, tiny, rng, online=False):
    """Equal coverage of each observed A->B target, including its terminator."""
    steps, nominal = (2, 144) if tiny else (140, 1680)
    total = sum(int((labels != -100).sum()) for _, labels, _ in atomic)
    n = min(steps - 1, math.ceil(len(atomic) / 4))
    repeats = max(math.ceil(nominal / total), 1 + math.ceil((steps - n) / len(atomic)))
    initial = []
    if online:
        # Observe each atom once. Only then rehearse the already observed rows.
        initial = (
            [atomic[i : i + 4] for i in range(0, len(atomic), 4)] if n > 1 else [atomic]
        )
    rows = atomic * (repeats - bool(initial))
    rng.shuffle(rows)
    rest = steps - len(initial)
    batches = initial + [rows[i::rest] for i in range(rest)]
    if not all(batches):
        raise ValueError("Insufficient whole atoms for the Epoch 1 step budget")
    return batches, repeats * total


def phase(
    model, tok, basis, anchors, mode, cycle, facts, names, tiny, batch, *, trivia=None
):
    started = time.perf_counter()
    seed = 1034 + cycle  # arm- and mapping-independent
    torch.manual_seed(seed)
    rng = random.Random(seed)
    if trivia is None:
        # Older phase callers supply one list with relation writes first.
        cut = K if cycle <= 2 else 0
        facts, trivia = facts[:cut], facts[cut:]
    relations = rng.sample(facts, len(facts))
    unrelated = rng.sample(trivia, len(trivia))
    facts = relations + unrelated
    if torch.cuda.is_available() and not tiny:
        torch.cuda.reset_peak_memory_stats()
    rank = 2 if tiny else 32
    atomic = [encoded(tok, q, a, "atomic_filler") for q, a in facts]
    telemetry = {"cycle": cycle, "atomic_writes": len(facts), "training_seed": seed}
    if mode == "replay":
        # Online mini-batch plus a uniform reservoir of previously observed atoms in this window.
        memory, batches = [], []
        for start in range(0, len(atomic), 4):
            chunk = atomic[start : start + 4]
            batches.append(chunk + rng.sample(memory, min(len(chunk), len(memory))))
            for offset, row in enumerate(chunk):
                seen = start + offset + 1
                if len(memory) < 128:
                    memory.append(row)
                else:
                    i = rng.randrange(seen)
                    if i < 128:
                        memory[i] = row
        if cycle == 1:
            batches, telemetry["complete_target_budget"] = _epoch1_rehearsal(
                atomic, tiny, rng, online=True
            )
        adapters = attach_adapters(model, basis, rank, projected=False)
        telemetry.update(fit_merge(model, tok, adapters, batches, 1.5e-4, [], batch))
        if cycle == 1 and (
            telemetry["supervised_tokens"] != telemetry["complete_target_budget"]
            or telemetry["optimizer_steps"] != len(batches)
        ):
            raise RuntimeError("Epoch 1 replay budget mismatch")
        telemetry.update(
            wake_steps=0,
            wake_slots_before=0,
            wake_slots_after=0,
            replay_capacity=128,
            replay_end_count=len(memory),
            decode_queries=0,
            decoded_positions=0,
            answer_tokens=0,
            effective_lr=1.5e-4,
        )
    else:
        limit = 3 if tiny else 12
        questions = [q for q, _ in facts]
        blind = []
        if cycle == 2:
            ctrl, wtoks, blind, atoms, timing = _staged_cycle2(
                model, tok, basis, relations, unrelated, names, tiny, batch
            )
            telemetry.update(timing)
        else:
            ctrl, wtoks = do_wake(model, tok, basis, facts, tiny)
            atoms = fixed_probes(model, tok, questions, limit, batch, tiny)
        dreams = [
            encoded(tok, q, r["text"], "atomic_dream")
            for q, r in zip(questions, atoms)
            if r["text"]
            and r["stop_reason"] in ("eos", "newline")
            and not rem.has_thinking_tag(r["text"])
        ]
        extra = []
        generated = list(atoms)
        for row in blind:
            generated.extend((row["hop1"], row["hop2"]))
            training_questions = (
                rem_questions(row["origin"])
                if row["accepted"] and mode == "rem"
                else ()
            )
            row["rem_training_questions"] = list(training_questions)
            row["rem_rows"] = len(training_questions) * REM_COPIES_PER_TEMPLATE
            for question in training_questions:
                dream = encoded(tok, question, row["hop2"]["text"], "rem_dream")
                extra.extend([dream] * REM_COPIES_PER_TEMPLATE)
        rng.shuffle(extra)
        rng.shuffle(dreams)
        steps = 2 if tiny else (140 if cycle == 1 else POST_HANDOFF_SLEEP_STEPS)
        sleep_lr = 1e-4 if cycle == 1 else POST_HANDOFF_SLEEP_LR
        nominal_budget = (
            (1536 if cycle == 2 else 144) if tiny else (1680 if cycle == 1 else 4096)
        )
        # All permutations have the same multiset of complete atomic suffixes. A
        # multiple of its total always admits at least one exact whole-row packing.
        atomic_total = sum(int((labels != -100).sum()) for _, labels, _ in atomic)
        budget = math.ceil(nominal_budget / atomic_total) * atomic_total
        # Atomic filler can use only observed atomic Wake pairs from this same window.
        if cycle == 1:
            batches, budget = _epoch1_rehearsal(atomic, tiny, rng)
        else:
            required = (
                [(x, y, "required_atomic") for x, y, _ in atomic] if cycle == 2 else []
            )
            batches = token_plan(
                extra + dreams, atomic + dreams, budget, steps, rng, required=required
            )
        if sum(row[2] == "rem_dream" for rows in batches for row in rows) != len(extra):
            raise RuntimeError(
                "REM rows exceeded the prespecified complete-target budget"
            )
        before = int(ctrl.usage_count.count_nonzero())
        if not before:
            raise RuntimeError("Wake did not allocate slots")
        adapters = attach_adapters(model, basis, rank, ctrl)
        telemetry.update(
            fit_merge(model, tok, adapters, batches, sleep_lr, anchors, batch)
        )
        if (
            telemetry["supervised_tokens"] != budget
            or telemetry["optimizer_steps"] != steps
            or telemetry.get("rem_dream_rows", 0) != len(extra)
        ):
            raise RuntimeError("Sleep budget mismatch")
        if cycle == 2 and telemetry.get("required_atomic_rows") != len(facts):
            raise RuntimeError("Incomplete Cycle 2 atomic consolidation")
        # Each touched column was reverted before native adapter merge. Retire this allocator.
        ctrl.usage_count.zero_()
        telemetry.update(
            wake_slots_before=before,
            wake_slots_after=int(ctrl.usage_count.count_nonzero()),
            wake_steps=ctrl.actual_steps,
            wake_supervised_tokens=wtoks,
            probe_rows=blind,
            valid_atomic_dreams=len(dreams),
            accepted_blind_chains=sum(row["accepted"] for row in blind),
            decode_queries=len(generated),
            decoded_positions=len(generated) * limit,
            answer_tokens=sum(r["tokens"] for r in generated),
            generated_stop_counts=dict(Counter(r["stop_reason"] for r in generated)),
            nominal_sleep_lr=sleep_lr,
            effective_sleep_lr=sleep_lr,
            complete_target_budget=budget,
        )
    telemetry["phase_seconds"] = time.perf_counter() - started
    telemetry["peak_device_bytes"] = (
        torch.cuda.max_memory_allocated() if not tiny else 0
    )
    return telemetry


def verify_train_request(req):
    fields = {"model", "cycle", "mode", "atoms", "trivia", "candidates", "batch"}
    if set(req) != fields or req["mode"] not in {"rem", "nrem", "replay"}:
        raise ValueError("Unexpected trainer input")
    n = req["cycle"]
    tiny = req["model"] == "tiny"
    if n not in range(1, 6) or req["batch"] < 1:
        raise ValueError("Invalid training phase")
    if len(req["atoms"]) != (K if n <= 2 else 0):
        raise ValueError("Unexpected relation facts")
    if len(req["trivia"]) != (0 if n == 1 else (2 if tiny else 250)):
        raise ValueError("Unexpected unrelated writes")
    if len(set(req["candidates"])) != (2 * K if n == 2 else 0) or len(
        req["candidates"]
    ) != len(set(req["candidates"])):
        raise ValueError("Invalid candidate list")
    for pair in req["atoms"] + req["trivia"]:
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or not all(isinstance(v, str) and v.strip() for v in pair)
        ):
            raise ValueError("Invalid atomic write")
    if n in (1, 2):
        pattern = (
            r"In what city is ([A-Za-z]+) headquartered\?"
            if n == 1
            else r"Which pact did ([A-Za-z]+) sign\?"
        )
        names = list(req["candidates"])
        for q, a in req["atoms"]:
            match = re.fullmatch(pattern, q)
            if not match or not re.fullmatch("[A-Za-z]+", a):
                raise ValueError("Unexpected relation or entity in atomic input")
            names.extend((match[1], a))
        keys = set(map(norm, names))
        if len(keys) != len(names) or any(
            keys.intersection(norm(t).split()) for pair in req["trivia"] for t in pair
        ):
            raise ValueError("Aliases collide across public inputs")


def run_worker(role, req):
    name = req["model"]
    tiny = name == "tiny"
    if name not in (*MODELS, "tiny"):
        raise ValueError("Unsupported model")
    if role == "train":
        verify_train_request(req)
        if set(os.listdir()) != {"input.pt", "basis.pt"}:
            raise RuntimeError("Unexpected files at training boundary")
    model, tok = load_model(name)
    baseline_keys = set(model.state_dict())
    if role == "prepare":
        torch.manual_seed(4242)
        basis = background(model, tok, tiny, req["ridge"])
        torch.save(basis, "basis.pt")
        save_native(model, baseline_keys, "base.pt")
        if tiny:
            data = {
                k: [
                    {"q": f"{k} prompt {i}", "a": "day" if k == "known" else "sun"}
                    for i in range(n)
                ]
                for k, n in (("known", 3), ("unknown", req["n"]))
            }
        elif req["cache"]:
            data = json.loads(Path(req["cache"]).read_text())
        else:
            data = ortho.prepare_tqa_split_large(
                model,
                tok,
                "trivia.json",
                n_unknown=req["n"] + max(256, req["n"] // 5),
                n_known=160,
                eval_bsz=req["batch"],
            )
        mmlu = (
            [
                {
                    "question": "Pick a color.",
                    "choices": ["red", "yes", "up", "one"],
                    "answer": 0,
                    "subject": "fixture",
                }
            ]
            if tiny
            else wake.load_stratified_mmlu(per_subject=5)
        )
        if len(mmlu) != (1 if tiny else 285):
            raise ValueError("MMLU panel incomplete")
        return {
            "trivia": data,
            "mmlu": mmlu,
            "rank": [len(w) for _, w in basis["downs"]],
        }
    if role == "train":
        anchors = base_anchors(model, tok, tiny) if req["mode"] != "replay" else []
        basis = torch.load("basis.pt", weights_only=True, map_location="cpu", mmap=True)
        if set(basis) != {"inputs", "downs", "energy"}:
            raise ValueError("Unexpected basis fields")
        load_native(model, "input.pt")
        telemetry = phase(
            model,
            tok,
            basis,
            anchors,
            req["mode"],
            req["cycle"],
            req["atoms"],
            req["candidates"],
            tiny,
            req["batch"],
            trivia=req["trivia"],
        )
        if telemetry["wake_slots_after"] != 0:
            raise RuntimeError("Wake state survived consolidation")
        save_native(model, baseline_keys, "output.pt")
        telemetry["boundary"] = {
            "pid": os.getpid(),
            "coordinator_pid": os.getppid(),
            "files": ["basis.pt", "input.pt"],
            "payload_keys": sorted(req),
            "payload_sha256": digest(req),
            "public_data_sha256": digest(
                [req["atoms"], req["trivia"], req["candidates"]]
            ),
            "input_sha256": file_hash("input.pt"),
            "basis_sha256": file_hash("basis.pt"),
            "native_tensor_keys": len(baseline_keys),
        }
        return telemetry
    if role == "handoff":
        if (
            set(req) != {"model", "candidates", "batch"}
            or set(os.listdir()) != {"input.pt"}
            or len(req["candidates"]) != 2 * K
            or len(set(req["candidates"])) != 2 * K
        ):
            raise ValueError("Invalid native recall check")
        load_native(model, "input.pt")
        questions = [hop1(a) for a in req["candidates"]]
        rows = fixed_probes(
            model, tok, questions, 3 if tiny else 12, req["batch"], tiny
        )
        return dict(
            input_sha256=file_hash("input.pt"),
            pid=os.getpid(),
            predictions=dict(zip(req["candidates"], rows, strict=True)),
        )
    if role != "score":
        raise ValueError("Unknown worker")
    # Reference probabilities always come from the untouched model. No scorer output returns to training.
    wt = wt_blocks(tok, tiny)
    bsz = 1
    reference = [
        model(b.to(next(model.parameters()).device), use_cache=False)
        .logits[:, :-1]
        .detach()
        .cpu()
        for b in wt[:12].split(bsz)
    ]
    load_native(model, "input.pt")
    results = {}
    for form in ("direct", "paraphrase"):
        qs = [wake.make_qa_prompt(tok, probe(a, form)) for a in req["candidates"]]
        answers = rem.decode_answer_rows(
            model, tok, qs, max_new_tokens=20, bsz=req["batch"]
        )
        results[form] = dict(zip(req["candidates"], answers, strict=True))
    known = req["known"]
    answers = rem.batched_generate(
        model,
        tok,
        [wake.make_qa_prompt(tok, r["q"]) for r in known],
        max_new_tokens=20,
        bsz=req["batch"],
    )
    scores = [
        wake.token_f1(p, r["aliases"]) if not rem.has_thinking_tag(p) else (0.0, 0.0)
        for p, r in zip(answers, known, strict=True)
    ]
    ppl, kl = measure_validation(model, wt, reference)
    return {
        "forms": results,
        "peak_device_bytes": torch.cuda.max_memory_allocated() if not tiny else 0,
        "known_n": len(known),
        "known_f1": 100 * sum(v[0] for v in scores) / len(scores),
        "known_em": 100 * sum(v[1] for v in scores) / len(scores),
        "mmlu_n": len(req["mmlu"]),
        "mmlu": wake.eval_mmlu(model, tok, req["mmlu"], bsz=req["batch"]),
        "wt_ppl": ppl,
        "wt_kl": kl,
        "ppl_tokens": len(wt) * (wt.shape[1] - 1),
        "kl_tokens": min(12, len(wt)) * (wt.shape[1] - 1),
    }


@torch.no_grad()
def measure_validation(model, wt, reference):
    """Full-vocabulary base-to-current KL with native teacher logits and exact token denominators."""
    device = next(model.parameters()).device
    nll, kl = 0.0, 0.0
    for i, block in enumerate(wt.split(1)):
        b = block.to(device)
        out = model(input_ids=b, labels=b, use_cache=False)
        nll += float(out.loss) * (b.shape[1] - 1)
        if i < len(reference):
            student = out.logits[0, :-1]
            for p, q in zip(reference[i][0].split(16), student.split(16), strict=True):
                lp = p.to(device=device, dtype=torch.float64).log_softmax(-1)
                lq = q.double().log_softmax(-1)
                kl += float((lp.exp() * (lp - lq)).sum())
    ppl = math.exp(nll / (len(wt) * (wt.shape[1] - 1)))
    kl /= len(reference) * (wt.shape[1] - 1)
    if not (math.isfinite(ppl) and math.isfinite(kl) and kl >= -1e-12):
        raise FloatingPointError("Invalid validation metric")
    return ppl, max(0.0, kl)


def invoke(root, role, request, inputs=None):
    directory = Path(tempfile.mkdtemp(dir=root))
    for local, path in (inputs or {}).items():
        os.link(path, directory / local)
    # Deliberately omit parent argv, Python path, custom variables, RNG and open descriptors.
    allowed = (
        "PATH",
        "HOME",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "LD_LIBRARY_PATH",
        "CUDA_VISIBLE_DEVICES",
        "HF_HOME",
        "HF_HUB_CACHE",
        "HF_DATASETS_CACHE",
        "HF_HUB_OFFLINE",
        "HF_DATASETS_OFFLINE",
        "XDG_CACHE_HOME",
        "SSL_CERT_FILE",
        "REQUESTS_CA_BUNDLE",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
    )
    env = {k: os.environ[k] for k in allowed if k in os.environ}
    started = time.perf_counter()
    # -E prevents Python environment injection. -B keeps the source checkout read-only.
    subprocess.run(
        [sys.executable, "-E", "-B", str(SCRIPT), "--worker", role],
        cwd=directory,
        env=env,
        input=json.dumps(request),
        text=True,
        close_fds=True,
        check=True,
    )
    report = directory / "report.json"
    result = json.loads(report.read_text())
    report.unlink()
    (directory / "trivia.json").unlink(missing_ok=True)
    for local in inputs or {}:
        (directory / local).unlink()
    result["process_seconds"] = time.perf_counter() - started
    return directory, result


def score_world(measure, w):
    mapping = dict(w["bc"])
    out = {}
    for form, rows in measure.pop("forms").items():
        if set(rows) != set(w["candidates"]):
            raise ValueError("Incomplete scoring panel")
        keyed, totals = {}, Counter()
        for a, row in rows.items():
            txt = row["raw_generation"].strip()
            refusal = norm(txt) in {
                "",
                "unknown",
                "unassigned",
                "none",
                "i don t know",
                "i do not know",
            }
            invalid = rem.has_thinking_tag(txt)
            complete = row["stop_reason"] == "eos"
            r = dict(
                **row,
                refusal=refusal,
                invalid_thinking=invalid,
                complete_answer=complete,
            )
            if a in w["original"]:
                r["valid_endpoint"] = (
                    complete
                    and not invalid
                    and rem.exact_alias(txt, list(mapping.values()))
                )
                totals["linked_valid_endpoints"] += r["valid_endpoint"]
                for key in ("original", "donor"):
                    expected = mapping[w[key][a]]
                    hit = (
                        complete
                        and not invalid
                        and not refusal
                        and rem.exact_alias(txt, [expected])
                    )
                    r[key + "_target"], r[key + "_hit"] = expected, hit
                    totals[key + "_hits"] += hit
                totals["linked_refusals"] += refusal
            else:
                totals["foil_nonrefusals"] += not refusal
                r["foil_endpoint_hit"] = (
                    complete
                    and not invalid
                    and rem.exact_alias(txt, list(mapping.values()))
                )
                totals["foil_endpoint_hits"] += r["foil_endpoint_hit"]
                totals["foil_refusals"] += refusal
            keyed[a] = r
        out[form] = {
            "rows": keyed,
            "counts": dict(totals),
            "linked_n": K,
            "foil_n": K,
            "original_em_pct": 100 * totals["original_hits"] / K,
            "donor_em_pct": 100 * totals["donor_hits"] / K,
            "erased_null_expected_hits_given_predictions": totals[
                "linked_valid_endpoints"
            ]
            / K,
            "foil_endpoint_pct": 100 * totals["foil_endpoint_hits"] / K,
        }
    return dict(**measure, forms=out)


def criteria(arms):
    def rows(a, c):
        return arms[a]["scores"][str(c)]["forms"]["direct"]["rows"]

    def hits(a, c, key="original"):
        return {o for o, r in rows(a, c).items() if r.get(key + "_hit")}

    result = {}
    if "intact_rem" in arms:
        first, last = hits("intact_rem", 2), hits("intact_rem", 5)
        result.update(
            cycle2_intact=len(first),
            same_origin_survivors=len(first & last),
            survival_pass=bool(first) and len(first & last) >= 0.8 * len(first),
        )
        if "matched_nrem" in arms:
            gain = (len(last) - len(hits("matched_nrem", 5))) / K
            deficit = (
                arms["matched_nrem"]["scores"]["5"]["known_f1"]
                - arms["intact_rem"]["scores"]["5"]["known_f1"]
            )
            result.update(
                eligible_gain=gain,
                em_gain_pass=gain >= 0.15,
                known_deficit_pp=deficit,
                known_pass=deficit <= 2.0,
            )
    if "donor_swap_rem" in arms:
        switch = (
            len(hits("donor_swap_rem", 5, "donor")) - len(hits("donor_swap_rem", 5))
        ) / K
        result.update(donor_switch=switch, donor_switch_pass=switch >= 0.25)
    if "erased_base_rem" in arms:
        p = len(hits("erased_base_rem", 5)) / K
        result.update(erased_em=p, erased_prespecified_check=p <= 1 / K + 0.05)
    return result


def summarize(worlds, arms):
    """Aggregate counts across fresh worlds, keeping paired world effects as the units."""
    stats = {}
    for arm in arms:
        observations = [w["arms"][arm] for w in worlds.values()]
        arm_stats = {}
        for cycle in ("2", "5"):
            arm_stats[cycle] = {}
            for form in ("direct", "paraphrase"):
                panels = [r["scores"][cycle]["forms"][form] for r in observations]
                counts = sum((Counter(p["counts"]) for p in panels), Counter())
                n = sum(p["linked_n"] for p in panels)
                arm_stats[cycle][form] = {
                    "linked_n": n,
                    "foil_n": sum(p["foil_n"] for p in panels),
                    "counts": dict(counts),
                    "original_em_pct": 100 * counts["original_hits"] / n,
                    "donor_em_pct": 100 * counts["donor_hits"] / n,
                }
        stats[arm] = arm_stats
    checks = [w["criteria"] for w in worlds.values()]
    pooled = {}
    if "intact_rem" in arms:
        n = sum(r["cycle2_intact"] for r in checks)
        held = sum(r["same_origin_survivors"] for r in checks)
        pooled.update(
            cycle2_intact=n,
            same_origin_survivors=held,
            survival_pass=bool(n) and 5 * held >= 4 * n,
        )
    if {"intact_rem", "matched_nrem"} <= set(arms):
        gains = [r["eligible_gain"] for r in checks]
        deficits = [r["known_deficit_pp"] for r in checks]
        pooled.update(
            paired_world_em_gains=gains,
            paired_world_known_deficits_pp=deficits,
            em_gain_pass=sum(gains) >= 0.15 * len(gains),
            known_pass=sum(deficits) <= 2 * len(deficits),
        )
    if "donor_swap_rem" in arms:
        effects = [r["donor_switch"] for r in checks]
        pooled.update(
            paired_world_donor_switches=effects,
            donor_switch_pass=sum(effects) >= 0.25 * len(effects),
        )
    if "erased_base_rem" in arms:
        rates = [r["erased_em"] for r in checks]
        pooled.update(
            erased_rates=rates,
            erased_tolerance_pass=sum(rates) / len(rates) <= 1 / K + 0.05,
            erased_forced_choice_expectation=1 / K,
        )
    return {"world_count": len(worlds), "arms": stats, "criteria": pooled}


def _handoff_report(check, expected, candidates, native_sha, *, fixture):
    rows = check["predictions"]
    if (
        check["input_sha256"] != native_sha
        or len(expected) != K
        or set(rows) != set(candidates)
        or not set(expected) <= rows.keys()
    ):
        raise RuntimeError("Native recall check has different weights or origins")
    hits = {a: _strict_hit(rows[a], target) for a, target in expected.items()}
    return dict(
        **check,
        expected_bridges=expected,
        hits=hits,
        exact=sum(hits.values()),
        denominator=K,
        required=MIN_NATIVE_HITS,
        passed=sum(hits.values()) >= MIN_NATIVE_HITS,
        enforced=not fixture,
    )


def execute(args, worlds, ids, arms, out, root):
    started = time.perf_counter()
    overlap = {str(i): _pilot_name_overlap(worlds[i]) for i in ids}
    if len(ids) == 8 and any(overlap.values()):
        raise ValueError(
            "Eight-world evaluation requires a bank disjoint from the v1.2 pilot"
        )
    tiny = args.model == "tiny"
    size = 2 if tiny else 250
    prep, meta = invoke(
        root,
        "prepare",
        {
            "model": args.model,
            "ridge": args.ridge,
            "batch": args.batch,
            "n": (max(ids) + 1) * 4 * size,
            "cache": args.trivia_cache,
        },
    )
    stream, known = disjoint_trivia(
        meta.pop("trivia"),
        worlds,
        (max(ids) + 1) * 4 * size,
        3 if tiny else 150,
        exclude_questions=[row["question"] for row in meta["mmlu"]],
    )
    basis, base = prep / "basis.pt", prep / "base.pt"
    score_args = {
        "known": known,
        "mmlu": meta.pop("mmlu"),
        "batch": args.batch,
        "model": args.model,
    }
    archive = {
        "version": "cross_epoch_donor_rem_v1",
        "protocol_revision": "1.3",
        "model": args.model,
        "arms": arms,
        "world_ids": ids,
        "v12_pilot_name_overlap": overlap,
        "base_sha256": file_hash(base),
        "basis_sha256": file_hash(basis),
        "background": meta,
        "panels_sha256": {k: digest(score_args[k]) for k in ("known", "mmlu")},
        "trivia_stream_sha256": digest(stream),
        "ridge": args.ridge,
        "gate": GATES,
        "hop1_margin_statistic": "minimum over all emitted bridge content tokens",
        "post_handoff_sleep": {
            "optimizer_steps": 2 if tiny else POST_HANDOFF_SLEEP_STEPS,
            "lr": POST_HANDOFF_SLEEP_LR,
            "cycle2_templates": list(rem_questions("{origin}")),
            "copies_per_template": REM_COPIES_PER_TEMPLATE,
        },
        "batch": args.batch,
        "worlds": {},
        "complete": False,
    }

    def publish():
        archive["elapsed_seconds"] = time.perf_counter() - started
        rem.atomic_json_dump(out, archive)

    native_digests = {base: archive["base_sha256"]}

    def train(entry, mode, cycle, atoms, trivia, names):
        req = {
            "model": args.model,
            "batch": args.batch,
            "mode": mode,
            "cycle": cycle,
            "atoms": atoms,
            "trivia": trivia,
            "candidates": names,
        }
        folder, res = invoke(root, "train", req, {"input.pt": entry, "basis.pt": basis})
        if (
            res["boundary"]["input_sha256"] != native_digests[entry]
            or res["boundary"]["basis_sha256"] != archive["basis_sha256"]
            or res["boundary"]["payload_sha256"] != digest(req)
            or res["boundary"]["coordinator_pid"] != os.getpid()
        ):
            raise RuntimeError("Failed clean-process handoff")
        native = folder / "output.pt"
        res["native_sha256"] = native_digests[native] = file_hash(native)
        return native, res

    publish()
    for wi in ids:
        world_start = time.perf_counter()
        w = worlds[wi]
        record = {"world_sha256": digest(w), "arms": {}, "epoch1": {}}
        archive["worlds"][str(wi)] = record
        starters = {"erased": base}
        atoms_bc = [(hop2(b), c) for b, c in w["bc"]]
        score_req = dict(**score_args, candidates=w["candidates"])
        _, obs = invoke(root, "score", score_req, {"input.pt": base})
        record["base"] = score_world(obs, w)

        starts = {
            "intact_rem": "original",
            "matched_nrem": "original",
            "donor_swap_rem": "donor",
            "erased_base_rem": "erased",
            "replay_lora": "replay",
        }
        for start in dict.fromkeys(starts[a] for a in arms):
            if start == "erased":
                continue
            key = "donor" if start == "donor" else "original"
            atoms = [(hop1(a), b) for a, b in sorted(w[key].items())]
            starters[start], record["epoch1"][start] = train(
                base, "replay" if start == "replay" else "nrem", 1, atoms, [], []
            )
            publish()
            _, raw = invoke(
                root,
                "handoff",
                dict(model=args.model, batch=args.batch, candidates=w["candidates"]),
                {"input.pt": starters[start]},
            )
            handoff = _handoff_report(
                raw,
                w[key],
                w["candidates"],
                native_digests[starters[start]],
                fixture=tiny,
            )
            record["epoch1"][start]["native_recall"] = handoff
            if handoff["enforced"] and not handoff["passed"]:
                archive["status"] = "failed_epoch1_native_recall"
                publish()
                raise RuntimeError(
                    f"World {wi} {start} native recall {handoff['exact']}/{K} below "
                    f"{MIN_NATIVE_HITS}/{K}. Failing checkpoint recorded before Epoch 2."
                )
            publish()
        if len({native_digests[p] for p in starters.values()}) != len(starters):
            raise RuntimeError(
                "Intervention produced indistinguishable checkpoint files"
            )
        for arm in arms:
            arm_start = time.perf_counter()
            mode = (
                "replay"
                if arm == "replay_lora"
                else "nrem"
                if arm == "matched_nrem"
                else "rem"
            )
            entry = starters[starts[arm]]
            run = {"phases": {}, "scores": {}}
            record["arms"][arm] = run
            for cycle in range(2, 6):
                start = (4 * wi + cycle - 2) * size
                trivia = [(r["q"], r["a"]) for r in stream[start : start + size]]
                prev = entry
                entry, event = train(
                    entry,
                    mode,
                    cycle,
                    atoms_bc if cycle == 2 else [],
                    trivia,
                    w["candidates"] if cycle == 2 else [],
                )
                if cycle > 2:
                    prev.unlink()
                run["phases"][str(cycle)] = event
                if cycle == 2 and mode != "replay" and starts[arm] != "erased":
                    handoff = record["epoch1"][starts[arm]]["native_recall"]
                    first = {row["origin"]: row["hop1"] for row in event["probe_rows"]}
                    if first.keys() != handoff["predictions"].keys():
                        raise RuntimeError(
                            "Cycle 2 native probe coverage differs from handoff"
                        )
                    # Sealed comparison after the trainer has exited. Never used to select dreams.
                    run["native_readback"] = {
                        "candidate_count": len(first),
                        "changed_origins": [
                            a
                            for a, r in first.items()
                            if any(
                                r[k] != handoff["predictions"][a][k]
                                for k in ("text", "stop_reason")
                            )
                        ],
                        "linked_exact": sum(
                            _strict_hit(first[a], target)
                            for a, target in handoff["expected_bridges"].items()
                        ),
                    }
                if cycle in (2, 5):
                    _, obs = invoke(root, "score", score_req, {"input.pt": entry})
                    run["scores"][str(cycle)] = score_world(obs, w)
                publish()
            entry.unlink()
            run["elapsed_seconds_excluding_epoch1"] = time.perf_counter() - arm_start
        for cycle in range(2, 6):
            budgets = {
                tuple(
                    r["phases"][str(cycle)][k]
                    for k in (
                        "decode_queries",
                        "decoded_positions",
                        "supervised_tokens",
                        "optimizer_steps",
                    )
                )
                for a, r in record["arms"].items()
                if a != "replay_lora"
            }
            if len(budgets) > 1:
                raise RuntimeError("Realized Sleep budgets differ across interventions")
            public_inputs = {
                r["phases"][str(cycle)]["boundary"]["public_data_sha256"]
                for r in record["arms"].values()
            }
            if len(public_inputs) != 1:
                raise RuntimeError("Public training inputs differ across arms")
        record["criteria"] = criteria(record["arms"])
        record["keys"] = w
        record["elapsed_seconds"] = time.perf_counter() - world_start
        for p in set(starters.values()) - {base}:
            p.unlink()
        publish()
    archive["summary"] = summarize(archive["worlds"], arms)
    archive["complete"] = True
    publish()
    return archive


def self_test():
    from types import SimpleNamespace

    with tempfile.TemporaryDirectory(prefix="wave6-self-") as s:
        root = Path(s)
        args = SimpleNamespace(model="tiny", ridge=0.0, batch=4, trivia_cache=None)
        worlds = world_bank(None)
        # Exercise genuine tiny model training, native checkpoint transport, both keyings and C5.
        result = execute(
            args, worlds, [0], ["donor_swap_rem"], root / "audit.json", root
        )
        run = result["worlds"]["0"]["arms"]["donor_swap_rem"]
        assert result["complete"] and set(run["scores"]) == {"2", "5"}
        assert all(
            len(f["rows"]) == 24
            for v in run["scores"].values()
            for f in v["forms"].values()
        )
        phases = list(run["phases"].values())
        assert all(x["wake_slots_after"] == 0 for x in phases)
        handoff = result["worlds"]["0"]["epoch1"]["donor"]["native_recall"]
        assert handoff["input_sha256"] == phases[0]["boundary"]["input_sha256"]
        assert len(handoff["predictions"]) == 2 * K and handoff["denominator"] == K
        assert phases[0]["hop1_state"] == "reloaded_native_before_wake"
        assert phases[0]["hop2_state"] == "bridge_wake_before_trivia"
        assert phases[0]["required_atomic_rows"] == K + 2
        assert (
            phases[0]["boundary"]["input_sha256"]
            == result["worlds"]["0"]["epoch1"]["donor"]["native_sha256"]
        )
        assert all(
            x["native_sha256"] == y["boundary"]["input_sha256"]
            for x, y in itertools.pairwise(phases)
        )
    print("PASS cross-epoch CPU subprocess self-test")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=MODELS, default=MODELS[0])
    ap.add_argument("--worlds", type=int, choices=range(1, 9), default=1)
    ap.add_argument(
        "--world-ids", help="Comma-separated zero-based world IDs, overrides --worlds"
    )
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument(
        "--world-bank",
        type=Path,
        help="Private coordinator-only JSON, created once or reused",
    )
    ap.add_argument(
        "--trivia-cache",
        type=Path,
        help="Optional model-specific known/unknown TriviaQA split",
    )
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--ridge", type=float, default=0.01)
    ap.add_argument(
        "--scratch-dir",
        type=Path,
        help="Local disk for disposable full native checkpoints",
    )
    ap.add_argument(
        "--out",
        type=Path,
        help="New output JSON, atomically published after each phase",
    )
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument(
        "--worker", choices=("prepare", "train", "score", "handoff"), help=argparse.SUPPRESS
    )
    args = ap.parse_args(argv)
    if args.worker:
        res = run_worker(args.worker, json.load(sys.stdin))
        rem.atomic_json_dump("report.json", res)
        return 0
    if args.self_test:
        return self_test()
    try:
        ids = (
            list(range(args.worlds))
            if args.world_ids is None
            else [int(i) for i in args.world_ids.split(",")]
        )
    except ValueError:
        ap.error("World IDs must be comma-separated integers")
    arms = args.arms.split(",")
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(range(8)):
        ap.error("World IDs must be distinct and in [0,7]")
    if not arms or len(arms) != len(set(arms)) or not set(arms) <= set(ARMS):
        ap.error("Invalid or duplicate arm")
    if args.batch < 1 or not math.isfinite(args.ridge) or args.ridge < 0:
        ap.error("Invalid batch size or ridge")
    if args.trivia_cache:
        args.trivia_cache = str(args.trivia_cache.resolve(strict=True))
    worlds = world_bank(args.world_bank)
    if len(ids) == 8 and any(_pilot_name_overlap(w) for w in worlds):
        ap.error("Pilot names found in the eight-world bank. Choose a fresh --world-bank path.")
    tag = args.model.split("/")[-1].lower()
    out = (
        args.out
        or SCRIPT.parent
        / "results"
        / f"cross_epoch_donor_{tag}_{'-'.join(map(str, ids))}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    # A competing process sees either a complete first JSON or an already claimed path.
    with tempfile.NamedTemporaryFile(dir=out.parent, mode="w", delete=False) as f:
        first = Path(f.name)
        try:
            json.dump({"complete": False, "status": "preparing"}, f)
            f.flush()
            os.fsync(f.fileno())
            os.link(first, out)
        finally:
            first.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="wave6-", dir=args.scratch_dir) as tmp:
        execute(args, worlds, ids, arms, out, Path(tmp))
    print(f"Completed {len(ids)} worlds and {len(arms)} arms: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
