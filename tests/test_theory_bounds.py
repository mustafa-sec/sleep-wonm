"""Finite numerical examples, exact counts and archive replays for THEORY_V2.md."""

import math
from fractions import Fraction
from itertools import combinations, product

import numpy as np
import pytest
import torch
import torch.nn.functional as F


DTYPE = torch.float64
TOL = 1e-11


def tensor(values):
    return torch.tensor(values, dtype=DTYPE)


def op(matrix):
    return torch.linalg.matrix_norm(matrix, ord=2).item()


def sq(value):
    return value.square().sum().item()


def le(lhs, rhs):
    assert lhs <= rhs + TOL * max(1.0, abs(rhs))


def ridge(basis, spectrum, eta):
    active = spectrum > 0
    vectors = basis[:, active]
    positive = spectrum[active]
    return torch.eye(basis.shape[0], dtype=DTYPE) - (
        vectors * (positive / (positive + eta))
    ) @ vectors.T


@pytest.mark.parametrize("population,cycles", [("background", range(4)), ("memory", range(1, 4))])
def test_spectral_drift_identity_and_split(population, cycles):
    rng = torch.Generator().manual_seed(10)
    eigenvectors = torch.linalg.qr(torch.randn(6, 6, generator=rng, dtype=DTYPE)).Q
    if population == "memory":
        eigenvectors = eigenvectors[:, [1, 3, 0, 2, 5, 4]]
    spectrum = tensor([8, 4, 1, 0.5, 0.2, 0.05])
    root = eigenvectors * spectrum.sqrt()
    top = eigenvectors[:, :2]
    q = top @ top.T
    eta = 0.2
    current = []
    functions = []
    spectral_bound_terms = []
    frozen_input_error = []
    for m in cycles:
        protected = eigenvectors[:, : m + 3]
        p = ridge(protected, spectrum[: m + 3], eta)
        c = torch.randn(3, 2, generator=rng, dtype=DTYPE) @ torch.randn(
            2, 6, generator=rng, dtype=DTYPE
        )
        d = c @ p
        f = d @ root
        alpha = op(p @ q)
        le(alpha, eta / (4 + eta))
        le(sq(f), op(c) ** 2 * (alpha**2 * 12 + spectrum[2:].sum().item()))
        spectral_bound_terms.append((op(c) * alpha, op(c)))
        functions.append(f)
        current.append(d)
        frozen_input_error.append(0.08 * (m + 1) * root.roll(1, dims=0))
    drift = sq(sum(functions))
    points = math.sqrt(6) * torch.cat((root, -root), dim=1)
    assert drift == pytest.approx(sq(sum(current) @ points) / points.shape[1])
    cross_terms = sum(
        2 * (f * g).sum().item()
        for i, f in enumerate(functions)
        for g in functions[i + 1 :]
    )
    sum_sq = sum(map(sq, functions))
    assert drift == pytest.approx(sum_sq + cross_terms)
    triangle = sum(math.sqrt(sq(f)) for f in functions) ** 2
    le(drift, triangle)
    le(triangle, len(functions) * sum_sq)
    top_bound, norm_sum = map(sum, zip(*spectral_bound_terms))
    le(drift, 12 * top_bound**2 + spectrum[2:].sum().item() * norm_sum**2)
    le(
        math.sqrt(sq(sum(d @ err for d, err in zip(current, frozen_input_error)))),
        sum(op(d) * math.sqrt(sq(err)) for d, err in zip(current, frozen_input_error)),
    )


def test_partial_coverage_and_sharp_cycle_growth():
    eye = torch.eye(3, dtype=DTYPE)
    direction = tensor([0.6, 0.8, 0.0])[:, None]
    q = direction @ direction.T
    basis = eye[:, :1]
    p = ridge(basis, tensor([4.0]), 1)
    residual = op((eye - basis @ basis.T) @ q)
    assert op(p @ q) ** 2 == pytest.approx(0.2**2 + (1 - 0.2**2) * residual**2)
    p = ridge(eye[:, :2], tensor([4.0, 0.01]), 1)
    mixed_direction = direction @ direction.T
    assert op(p @ mixed_direction) > 1 / 5
    update = tensor([[1.0, 0, 0]])
    f = update @ p @ eye[:, :1]
    assert sq(f) == pytest.approx((1 / 5) ** 2)
    assert sq(12 * f) == pytest.approx(12**2 * sq(f))
    assert sq(12 * (eye[2:3] @ p @ eye[:, 2:3])) == pytest.approx(12**2)
    assert sq(f - f) == 0


def test_occupancy_reset_is_independent_of_stream_length():
    k, per_item, cycle_length = 7, 2, 5
    slots = set()
    for _ in range(1000):
        for item in range(cycle_length):
            for j in range(per_item):
                slots.add((per_item * item + j) % k)
            le(len(slots) / k, min(1, per_item * (item + 1) / k))
        slots.clear()
        assert len(slots) / k == 0


def test_fixed_span_coverage_and_rank_one_tail_coefficient():
    eye = torch.eye(3, dtype=DTYPE)
    direction = tensor([1., 2., 2.]) / 3
    q = torch.outer(direction, direction)
    bg, larger = torch.diag(tensor([1, 0, 0])), torch.diag(tensor([1, 1, 0]))
    assert op((eye - larger) @ q) == pytest.approx(2 / 3)
    assert op((eye - bg) @ q) == pytest.approx(math.sqrt(8) / 3)
    # Dropping the initial span makes its coverage bound invalid.
    assert op((eye - (larger - bg)) @ bg) == 1 > op((eye - bg) @ bg)
    protected = ridge(eye[:2, :1], tensor([4]), .1)
    response = tensor([[0., 1.]]) @ protected @ torch.diag(tensor([2., 1.]))
    assert sq(response) == 1


def softmax_kl(z, delta):
    base = z.log_softmax(dim=-1)
    edited = (z + delta).log_softmax(dim=-1)
    return (base.exp() * (base - edited)).sum(dim=-1)


@pytest.mark.parametrize("cycles", [2, 8, 32, 128])
def test_bernoulli_path_budget_does_not_bound_endpoint(cycles):
    delta = 1 / (4 * cycles)
    means = .5 + torch.arange(cycles + 1, dtype=DTYPE) * delta
    probs = torch.stack((means, 1 - means), dim=-1)
    logs = probs.log()
    adjacent = (probs[:-1] * (logs[:-1] - logs[1:])).sum(dim=1)
    endpoint = (probs[0] * (logs[0] - logs[-1])).sum().item()
    for step in adjacent.tolist():
        le(2 * delta**2, step)
        le(step, (8 / 3) * delta**2)
    path = adjacent.sum().item()
    le(path, cycles * (8 / 3) * delta**2)
    le(path, 1 / (6 * cycles))
    assert endpoint == pytest.approx(.5 * math.log(4 / 3), abs=TOL)
    assert endpoint == pytest.approx(-.5 * math.log1p(-4 * (cycles * delta)**2))
    le(endpoint, (8 / 3) * (cycles * delta)**2)
    le(3 * cycles / 4, endpoint / path)
    assert endpoint > path


@pytest.mark.parametrize("q", [0., .85, 1.])
def test_proposition_1_adjacent_budget_and_acquisition(q):
    # Fixed, nonuniform prefix law. Compute the forward KLs from distributions.
    base = tensor([[.1, -.6, .3], [.4, .1, -.2]])
    direction = tensor([[1., -.3, .2], [.1, -.5, .7]])
    logits = [base + scale * direction for scale in (0., .1, -.1, .05)]
    weights = tensor([.25, .75])
    steps = [(weights @ softmax_kl(a, b-a)).item() for a, b in zip(logits, logits[1:])]
    budgets = [(weights @ (b-a).square().sum(dim=1)).item() / 4 for a, b in zip(logits, logits[1:])]
    wake = .8
    for m in range(1, len(logits)):
        le(steps[m-1], budgets[m-1])
        le(sum(steps[:m]), sum(budgets[:m]))
        recalls = [wake * q**age for age in range(m)]
        bound = wake if q == 1 else wake * (1-q**m) / (m*(1-q))
        assert sum(recalls)/m == pytest.approx(bound)
        le(wake * (1 - (m-1)*(1-q)/2), bound)
        # A zero-acquisition cohort satisfies the multiplicative retention
        # recurrence but can invalidate the claimed mean-recall floor.
        assert sum([0.] + recalls[1:])/m < bound


def test_zero_drift_and_zero_recall_loss_allow_zero_budget():
    # Changing a shared logit offset leaves both prefix laws and argmaxes fixed.
    base = tensor([[1., 0.], [0., 1.]])
    offset = torch.full_like(base, 2.)
    step = softmax_kl(base, offset).mean().item()
    targets = torch.tensor([0, 1])
    for cycles in (1, 17, 200):
        recall = ((base + cycles * offset).argmax(dim=1) == targets).to(DTYPE).mean()
        assert cycles * step == 0 and recall.item() == 1


def test_exact_endpoint_kl_under_logit_martingale():
    base = tensor([.8, -.5, .2])
    totals = []
    for first, second in product((-1, 1), repeat=2):
        u = first * tensor([.5, -.2, .1])
        # The scale depends on the past. Only the conditional sign is fair.
        v = second * (1 + .4*first) * tensor([.3, -.1, .4])
        middle = base + u
        path = (softmax_kl(base, u) + softmax_kl(middle, v)).item()
        endpoint = softmax_kl(base, u+v).item()
        cross = ((middle.softmax(0) - base.softmax(0)) @ v).item()
        assert endpoint - path == pytest.approx(cross, abs=TOL)
        totals.append((endpoint, path))
    assert any(abs(e-p) > .001 for e, p in totals)
    assert sum(e for e, _ in totals) == pytest.approx(sum(p for _, p in totals))


def test_endpoint_kl_orthogonal_integrated_hessian():
    # Softmax on a product space factorizes. Disjoint sufficient statistics
    # have zero covariance everywhere along the earlier update.
    x, y = tensor(list(product((0., 1.), repeat=2))).T
    base = .4*x - .7*y
    u, v = 1.1*x, -.8*y
    for t in (0., .3, .7, 1.):
        p = (base + t*u).softmax(0)
        assert (v @ ((torch.diag(p) - torch.outer(p, p)) @ u)).item() == pytest.approx(0, abs=TOL)
    endpoint = softmax_kl(base, u+v).item()
    assert endpoint == pytest.approx((softmax_kl(base, u) + softmax_kl(base+u, v)).item())


def test_paired_origin_discordances_and_unidentified_overlap(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from statistical_significance import _binary_paired_comparison, mcnemar_exact

    perfect = _binary_paired_comparison(20, 0, 20)
    assert perfect["mcnemar"]["p_two_sided"] == 2 / 2**20
    assert perfect["mcnemar"]["p_one_sided_greater"] == 1 / 2**20
    assert perfect["mcnemar"]["pairing_source"] == "uniquely_identified_from_margins"
    assert mcnemar_exact(0, 20)["p_one_sided_greater"] == 1
    assert mcnemar_exact(0, 0)["p_two_sided"] == 1
    assert mcnemar_exact(3, 2)["p_two_sided"] == 1

    ambiguous = _binary_paired_comparison(13, 1, 20)
    assert ambiguous["both_success_bounds_from_margins"] == [0, 1]
    assert ambiguous["mcnemar"] is None and ambiguous["bca_95ci_diff_pct"] is None
    for b, c in ((13, 1), (12, 0)):
        observed = _binary_paired_comparison(13, 1, 20, b_10=b, c_01=c)
        assert observed["mcnemar"]["pairing_source"] == "observed_matched_keys"
        assert observed["mcnemar"]["p_two_sided"] == 2 * (1 if c == 0 else 15) / 2**(b+c)
    for b, c in ((13, None), (11, 0), (14, 2)):
        with pytest.raises(ValueError):
            _binary_paired_comparison(13, 1, 20, b_10=b, c_01=c)


def test_archived_paired_rem_tests_and_repeated_graph_summaries():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "results"
    archive = json.loads((root / "statistical_significance_audit.json").read_text())
    two = archive["breakthrough_c_2hop_rem"]
    three = archive["breakthrough_c_plus_3hop_rem"]
    qwen = next(r for r in two["per_run"] if r["model"] == "Qwen/Qwen3-4B" and r["seed"] == 123)
    for phrasing in ("direct", "para"):
        for row in (qwen[f"{phrasing}_ac_cons20"], three[f"{phrasing}_ad_cons20_rem_vs_nrem"]):
            mc = row["mcnemar"]
            assert (row["n"], mc["b_10"], mc["c_01"]) == (20, 20, 0)
            assert mc["p_two_sided"] == 2 / 2**20 and not mc["reference_only"]

    origin_sets, consol_sets = [], []
    for run in two["per_run"]:
        raw = json.loads((root.parent / run["file"]).read_text())
        probes = raw["arms"]["rem_sleep_wonm"]["sleep2_event"]["rem_audit"]["probe_rows"]
        origin_sets.append({r["q1"] for r in probes})
        consol_sets.append({r["q1"] for r in probes if r["kind"] == "linked" and not r["heldout"]})
    graph = two["shared_graph"]
    assert len(set.intersection(*origin_sets)) == len(set.union(*origin_sets)) == graph["n_origins"] == 80
    assert len(set.union(*consol_sets)) == graph["distinct_consolidated_origins_across_runs"] == 29
    assert sum(map(len, consol_sets)) == graph["consolidated_origin_run_exposures"] == 100
    for phrasing, kt, kc in (("direct", 89, 3), ("para", 98, 1)):
        summary = two["pooled_descriptive"][f"{phrasing}_ac"]
        assert (summary["k_treatment"], summary["k_control"], summary["n"]) == (kt, kc, 100)
        assert "mcnemar" not in summary and "fisher" not in summary
        legacy = two[f"pooled_{phrasing}_ac_rem_vs_nrem"]
        assert legacy["fisher"]["reference_only"]
        graph_swap = legacy["mcnemar"]
        assert graph_swap["reference_only"] and graph_swap["n_blocks"] == 1
        assert graph_swap["scores_under_global_arm_swap"] == [kt-kc, kc-kt]
        assert graph_swap["p_two_sided"] == 1
        for family in ("qwen3_4b_n40", "smollm2_1_7b_n60"):
            assert "mcnemar" not in two[family][f"{phrasing}_ac"]


def test_wake_support_kl_margin_and_feature_collision():
    phi = tensor([[0.02, 1, 2], [0, 1, 3], [0, -1, 4]])
    edit = tensor([[2, 0, 0], [-1, 0, 0]])
    projected = phi * tensor([1, 0, 0])
    logits = tensor([[-0.1, 0.1], [0, 1], [0, 0]])
    corrections = projected @ edit.T
    for x, px, change in zip(phi, projected, corrections):
        overlap = px.norm() / x.norm()
        assert overlap.item() == pytest.approx(abs(px[0].item()) / x.norm().item())
        le(change.norm().item(), op(edit) * px.norm().item())
    kl = softmax_kl(logits, corrections)
    for lhs, rhs in zip(kl, corrections.square().sum(dim=1) / 4):
        le(lhs.item(), rhs.item())
    le(kl.mean().item(), op(edit) ** 2 * sq(projected) / (4 * len(phi)))
    assert corrections[1:].count_nonzero() == 0
    target = tensor([[1, -1], [-2, 2]])
    le((target[0] - target[1]).norm().item() / 2, (corrections[1:] - target).norm(dim=1).max().item())
    assert logits[0, 1] - logits[0, 0] > math.sqrt(2) * op(edit) * projected[0].norm()
    assert (logits + corrections)[0].argmax().item() == 1
    delta = tensor([1e-4, -1e-4])
    assert softmax_kl(tensor([0, 0]), delta).item() / sq(delta) == pytest.approx(0.25, abs=1e-7)
    seq_base = tensor([[0.3, 0], [0, 1], [0, -1]])
    seq_delta = tensor([[0.1, -0.2], [0.2, 0], [-0.2, 0.4]])
    p, q = seq_base.softmax(-1), (seq_base + seq_delta).softmax(-1)
    joint_p, joint_q = p[0, :, None] * p[1:], q[0, :, None] * q[1:]
    chain = softmax_kl(seq_base, seq_delta)
    assert (joint_p * (joint_p.log() - joint_q.log())).sum().item() == pytest.approx(
        (chain[0] + p[0] @ chain[1:]).item()
    )


def test_joint_swiglu_taylor_background_and_route_margin():
    rng = torch.Generator().manual_seed(17)
    w_g, w_u, g_edit, u_edit = torch.randn(4, 7, 3, generator=rng, dtype=DTYPE)
    w_d, d_edit = torch.randn(2, 2, 7, generator=rng, dtype=DTYPE)
    points = torch.randn(25, 3, generator=rng, dtype=DTYPE)
    # Global bounds from differentiating SiLU: |s'| <= 2, |s''| <= 3/2.
    # |t| sigma(t)(1-sigma(t)) <= |t| exp(-|t|) <= 1/e.
    rhs_l2 = []
    changes = []
    divergences = []
    for x in points:
        g, u, a, b = w_g @ x, w_u @ x, g_edit @ x, u_edit @ x
        f = F.silu(g)
        sig = g.sigmoid()
        phi = f * u
        derivative = sig + g * sig * (1 - sig)
        linear = derivative * a * u + f * b
        change = F.silu(g + a) * (u + b) - phi
        amax = a.abs().max().item()
        quad = 0.75 * amax**2 * u.norm().item() + 2 * amax * b.norm().item()
        le((change - linear).norm().item(), quad)
        delta_h = (w_d + d_edit) @ (phi + change) - w_d @ phi
        assert torch.allclose(delta_h, d_edit @ phi + (w_d + d_edit) @ change)
        le((delta_h - d_edit @ phi - w_d @ linear).norm().item(), op(w_d) * quad + op(d_edit) * change.norm().item())
        gain = op(w_d) + op(d_edit)
        terms = ((d_edit @ phi).norm().item(), gain * 2 * u.norm().item() * a.norm().item(),
                 gain * (f.abs().max().item() + 2 * amax) * b.norm().item())
        le(delta_h.norm().item(), sum(terms))
        rhs_l2.append(terms)
        changes.append(sq(delta_h))
        divergences.append(softmax_kl(w_d @ phi, delta_h).item())
    rms = math.sqrt(np.mean(changes))
    le(rms, np.sqrt(np.mean(np.square(rhs_l2), axis=0)).sum())
    le(np.mean(divergences), rms**2 / 4)
    scores, change = tensor([0, 1, -1]), tensor([0.2, -0.1, 0.1])
    assert math.sqrt(2) * change.norm().item() < 1
    assert (scores + change).argmax() == scores.argmax()


def test_joint_swiglu_strict_separation():
    eye = torch.eye(3, dtype=DTYPE)
    seen, unseen, background = eye
    p = eye - background[:, None] @ background[None, :]
    edit = unseen @ p

    def feature(row):
        return F.silu(eye @ row) * (eye @ row)

    baseline = feature(seen)
    assert baseline[1].item() == 0
    for down_weight in [0, 1, -3, 100]:
        assert (down_weight * baseline[1]).item() == 0
    joint = feature(seen + edit)
    assert joint[0] == joint[1] and joint[1] > 0
    assert joint[2] == baseline[2] == 0


@pytest.mark.parametrize("gamma", [0.0, 0.5, 2.0, 8.0])
@pytest.mark.parametrize("beta", [0.7, 1.0])
def test_masked_ratio_and_exponential_suppression(gamma, beta):
    base = tensor([0.12, 0.08, 0.40, 0.40])
    wake = tensor([0.36, 0.24, 0.36, 0.04])
    mask = torch.tensor([True, True, True, False])
    logits = (1 + gamma) * (wake.log() + 5) - gamma * (base.log() - 3)
    q = (beta * logits).masked_fill(~mask, -torch.inf).softmax(0)
    weights = (wake * (wake / base) ** gamma) ** beta * mask
    assert torch.allclose(q, weights / weights.sum())
    if beta == 1:
        ratio = 0.6 * math.exp(-gamma * math.log(3 / 0.9))
        assert (q[2] / q[:2].sum()).item() == pytest.approx(ratio)
        assert q[2].item() == pytest.approx(ratio / (1 + ratio))
        weaker_gap = math.log(2.5 / 0.9)
        le((q[2] / q[:2].sum()).item(), 0.6 * math.exp(-gamma * weaker_gap))


def test_autoregressive_normalization_and_mask_failure():
    base = tensor([[0.5, 0.5], [0.2, 0.8], [0.5, 0.5]])
    wake = tensor([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])
    weights = wake.square() / base
    local = weights / weights.sum(dim=1, keepdim=True)
    seq_local = local[0, :, None] * local[1:]
    seq_global = weights[0, :, None] * weights[1:]
    seq_global /= seq_global.sum()
    assert seq_local.sum().item() == pytest.approx(1)
    assert not torch.allclose(seq_local, seq_global)
    assert (weights[1].log().masked_fill(torch.tensor([True, False]), -torch.inf).softmax(0)[0]).item() == 0
    assert weights[1, 0] / weights[1, 1] > wake[1, 0] / wake[1, 1]


def test_chain_gate_tail_factors_and_precision():
    # Independent Bernoulli construction of admissibility and two score events.
    rows = list(product((False, True), repeat=3))
    probs = [math.prod(p if event else 1 - p for event, p in zip(row, (0.8, 0.5, 0.25))) for row in rows]
    fp = sum(p for row, p in zip(rows, probs) if all(row))
    assert fp == pytest.approx(0.8 * 0.5 * 0.25)
    le(fp, min(0.5, 0.25))
    # A falsely linked continuation can pass any finite margin and negative logp cutoff.
    for strength in [10, 100, 1000]:
        logits = tensor([strength, 0, 0])
        assert logits.log_softmax(0)[0] >= -0.35 and logits[0] - logits[1] >= 2.5
    pi, r0, f0, e0 = 0.2, 0.7, fp, 0.1
    denom = pi * r0 + (1 - pi) * f0
    for r, f, error in product([r0, 0.9], [0, f0], [0, e0]):
        acceptance = pi * r + (1 - pi) * f
        le((1 - pi) * f, (1 - pi) * f0)
        le((1 - pi) * f / acceptance, (1 - pi) * f0 / denom)
        le(pi * (r0 - e0) / denom, pi * (r - error) / acceptance)
    accepted_edge_errors = [{0, 1}, {1, 2}]
    le(len(set.union(*accepted_edge_errors)) / 30, sum(map(len, accepted_edge_errors)) / 30)


def test_probability_bounds_against_exact_binomial_tails():
    delta, n = 0.05, 80
    eps = math.sqrt(math.log(3 / delta) / (2 * n))
    union_upper = 0
    for p, upper in [(0.85, False), (0.05, True), (0.12, True)]:
        # upper means the true rate being greater than the reported upper limit.
        bad = sum(
            math.comb(n, k) * p**k * (1 - p) ** (n - k)
            for k in range(n + 1)
            if (p - k / n if upper else k / n - p) > eps
        )
        le(bad, math.exp(-2 * n * eps**2))
        union_upper += bad
    le(union_upper, delta)


def test_linked_only_precision_needs_no_unlinked_denominator():
    accepted, errors, linked = 7, 2, 9
    r, e = Fraction(accepted, linked), Fraction(errors, linked)
    assert 1 - e / r == Fraction(accepted - errors, accepted)


@pytest.mark.parametrize("policy,expected", [("global", [4, 4, 2, 0]), ("per_layer", [4, 3, 2, 1])])
def test_exact_wall_on_production_allocator(monkeypatch, policy, expected):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from ortho_sleep_wonm import _build_tiny_verify_model_and_tok
    from wonm_sleep_v2 import SleepWONMConfig, SleepWONMController

    model, _ = _build_tiny_verify_model_and_tok(d=4, d_ff=8, n_layers=2, dtype=DTYPE)
    ctrl = SleepWONMController(model, SleepWONMConfig(top_k=4, alloc_policy=policy))
    ctrl.hub_shield[0, 3:] = True
    ctrl.hub_shield[1, 7:] = True
    widths = (~ctrl.hub_shield).sum(dim=1).tolist()
    horizon = sum(widths) // 4 if policy == "global" else min(k // 2 for k in widths)
    assert next(i for i, count in enumerate(expected) if count < 4) == horizon
    if policy == "per_layer":
        assert all(2 * horizon < k for k in widths)
        assert any(2 * (horizon + 1) > k for k in widths)
    for budget in expected + [0]:
        claims = ctrl._select_slots(torch.ones_like(ctrl.bg_e2))
        assert sum(cols.numel() for cols in claims.values()) == budget
        for layer, cols in claims.items():
            assert not ctrl.usage_count[layer, cols].any()
            ctrl.usage_count[layer, cols] += 1
    ctrl.usage_count.zero_()
    assert sum(map(len, ctrl._select_slots(torch.ones_like(ctrl.bg_e2)).values())) == 4


def test_reuse_pair_bound_minimum_and_cap():
    capacity, cap = 4, 5
    minima = {}
    for loads in product(range(cap + 1), repeat=capacity):
        writes = sum(loads)
        reuse = sum(max(n - 1, 0) for n in loads)
        le(max(writes - capacity, 0), reuse)
        pairs = sum(math.comb(n, 2) for n in loads)
        minima[writes] = min(minima.get(writes, pairs), pairs)
    assert max(minima) == cap * capacity
    for writes, minimum in minima.items():
        q, b = divmod(writes, capacity)
        assert minimum == capacity * math.comb(q, 2) + b * q


@pytest.mark.parametrize("loads", [(1, 2, 0), (3, 3, 3), (2, 5, 8)])
def test_reuse_innovations_kl_and_margin_flips(loads):
    step, gap = 0.22, 0.37
    base = tensor([gap / 2, -gap / 2])
    energy = kl = flips = 0.
    for n in loads:
        signs = list(product((-1, 1), repeat=max(n - 1, 0)))
        displacements = tensor([sum(row) for row in signs])[:, None] * tensor([step, -step])
        energy += sq(displacements) / len(signs)
        kl += softmax_kl(base, displacements).mean().item()
        adverse = displacements[:, 1] - displacements[:, 0] > gap
        assert torch.equal((base + displacements).argmax(1) == 1, adverse)
        flips += adverse.sum().item()
    R = sum(max(n - 1, 0) for n in loads)
    assert energy == pytest.approx(2 * step**2 * R)
    floor = 1 / (1 + math.exp(gap + 2 * step * (max(loads) - 1)))
    le(floor * energy / 2, kl)
    le(kl, energy / 4)
    assert flips > 0
    # Identical collisions in the common-shift direction leave predictions invariant.
    assert softmax_kl(base, torch.ones_like(base) * R).item() == pytest.approx(0, abs=TOL)


@pytest.mark.parametrize("cycles", [1, 3, 6])
@pytest.mark.parametrize("eta", [0., .01, .5])
def test_exact_ridge_cycle_scaling_laws(cycles, eta):
    basis = tensor([[0.6], [0.8]])
    p = ridge(basis, tensor([1.0]), eta)
    write = basis.T @ p @ basis
    energies = [sq(sum(signs) * write) for signs in product((-1, 1), repeat=cycles)]
    residual = eta / (1 + eta)
    assert np.mean(energies) == pytest.approx(cycles * residual**2, abs=TOL)
    assert max(energies) == pytest.approx(cycles**2 * residual**2, abs=TOL)


def test_recursive_score_thresholds_and_stopped_chain_mass():
    # Conditional score atoms, in (mean entropy, min margin). Good and bad
    # proposals share a rare atom, so neither acceptance nor recall is perfect.
    a, b, scale = .03, .04, .25
    # These centers separate the corresponding one-sided score quantiles.
    h_good, h_bad, m_good, m_bad = .1, 2., 4., 1.
    dh = scale * math.sqrt(2 * math.log(1 / a))
    db = scale * math.sqrt(2 * math.log(1 / b))
    tau_h = (h_good + dh + h_bad - db) / 2
    tau_m = (m_bad + db + m_good - dh) / 2
    assert h_good + dh <= tau_h <= h_bad - db
    assert m_bad + db <= tau_m <= m_good - dh

    def pass_mass(atoms):
        return sum(p for p, h, m in atoms if h <= tau_h and m >= tau_m)

    good = pass_mass([(1-2*a, .1, 4), (a, 2, 4), (a, .1, 1)])
    bad = pass_mass([(b, .1, 4), (1-b, 2, 1)])
    # Quantile version of (17), with perfectly dependent bad-score tails.
    assert good == pytest.approx(1 - 2*a) and bad == b
    etas = [.05, .07, .09, .03]
    live, stopped, wrong = 1., 0., 0.
    for eta in etas:
        stopped += live * ((1-eta) * (1-good) + eta * (1-bad))
        wrong += live * eta * bad
        live *= (1-eta) * good
    assert live + stopped + wrong == pytest.approx(1)
    assert live == pytest.approx(math.prod((1-e)*(1-2*a) for e in etas))
    bound = 1 - math.prod(1-e*b for e in etas)
    assert 0 < wrong < bound
    le(wrong / (live + wrong), bound / (live + bound))


def test_recursive_mixed_bad_pass_bound_fails_within_genuine_origins():
    # Equal masses at one shared live history. Non-genuine origins all abstain.
    genuine = set(range(2))
    bad = set(range(1, 10))
    passed = {0, 1}
    false = bad & passed
    mixed_bad_pass = Fraction(len(false), len(bad))
    mixed_hazard = Fraction(len(false), 10)
    eta = Fraction(len(genuine & bad), len(genuine))
    genuine_bad_pass = Fraction(len(genuine & false), len(genuine & bad))
    genuine_hazard = Fraction(len(genuine & false), len(genuine))
    assert mixed_hazard == Fraction(1, 10) < mixed_bad_pass == Fraction(1, 9)
    assert genuine_hazard == eta * genuine_bad_pass == Fraction(1, 2)
    assert eta * mixed_bad_pass == Fraction(1, 18) < genuine_hazard
    correct_mass = Fraction(len(passed - bad), 10)
    false_fraction = Fraction(len(false), len(passed))
    assert false_fraction <= mixed_bad_pass / (mixed_bad_pass + correct_mass)
    invalid = eta * mixed_bad_pass
    assert false_fraction > invalid / (invalid + correct_mass)


def test_recursive_product_sharp_with_history_dependent_scores():
    # Enumerate latent probe types. Their posterior among survivors changes
    # after each accepted step. Using unconditional errors as hazards fails.
    paths = {0: [0.5, [.3, .02, .2]], 1: [0.5, [.02, .3, .04]]}
    surviving = [v[0] for v in paths.values()]
    hazards = []
    for depth in range(3):
        incoming = sum(surviving)
        for probe, (_, errors) in paths.items():
            surviving[probe] *= 1 - errors[depth]
        hazards.append(1 - sum(surviving) / incoming)
    exact_error = sum(
        mass * math.prod(e if x else 1-e for x, e in zip(events, errors))
        for mass, errors in paths.values()
        for events in product((False, True), repeat=3) if any(events)
    )
    assert 1 - math.prod(1-h for h in hazards) == pytest.approx(exact_error)
    marginals = [sum(mass * es[i] for mass, es in paths.values()) for i in range(3)]
    assert exact_error > 1 - math.prod(1-h for h in marginals)


def test_ancestral_collision_floor_is_sharp_at_prescribed_recall():
    genuine = np.array([.75, .25, 0.], dtype=np.float64)
    collision_mass = .375
    for shift in (0., .125, .75):
        collision = genuine + np.array([-shift, 0., shift])
        tv = np.abs(genuine - collision).sum() / 2
        for gate in product((0., .25, .5, .75, 1.), repeat=3):
            recall = genuine @ gate
            fcr = collision_mass * (collision @ gate)
            assert fcr >= collision_mass * max(0., recall - tv) - 2e-15
        # Accepting only the first atom attains the lower bound at recall .75.
        assert collision_mass * collision[0] == collision_mass * (genuine[0] - tv)

    # Shared leaf signatures have unequal unlinked multiplicities. Minimize
    # over randomized gates on a quarter grid, including every deterministic optimum.
    counts = np.array([3., 0., 2., 1.], dtype=np.float64)
    gates = np.array(list(product(np.arange(5) / 4., repeat=4)))
    for k in range(1, 5):
        costs = gates[gates.sum(axis=1) >= k] @ counts
        assert costs.min() == np.sort(counts)[:k].sum()


def test_ancestral_margin_bound_charges_only_the_first_wrong_proposal():
    # On an unlinked path earlier extensions can be valid. The final relation
    # is absent. Once a wrong ancestor passes, every descendant passes with
    # certainty. A failed gate stops the path.
    margins = np.arange(7, dtype=np.float64)
    bad_pmf = np.exp2(-margins - 1.)
    bad_pmf[-1] *= 2  # Last atom receives the whole remaining geometric tail.
    prior_bad = np.array([.25, .5, 1.])
    beta = np.array([.3, .5, .4])
    moments = prior_bad * (np.exp(beta[:, None] * margins) @ bad_pmf)
    # Index zero is a correct proposal with a margin above all tested cutoffs.
    masses = np.column_stack((1 - prior_bad, prior_bad[:, None] * bad_pmf))
    for cutoffs in (np.array([1, 2, 4]), np.array([3, 4, 5]), np.array([5, 5, 6])):
        accepted = 0.
        for path in product(range(masses.shape[1]), repeat=3):
            first_bad = next((i for i, atom in enumerate(path) if atom), None)
            if first_bad is not None and margins[path[first_bad] - 1] >= cutoffs[first_bad]:
                accepted += math.prod(masses[i, atom] for i, atom in enumerate(path))
        # Exact first-error contributions from disjoint correct prefixes.
        prefix = np.array([1., 1 - prior_bad[0], np.prod(1 - prior_bad[:2])])
        hazards = prior_bad * np.exp2(-cutoffs.astype(np.float64))
        np.testing.assert_allclose(accepted, prefix @ hazards, rtol=0., atol=2e-15)
        eps = np.minimum(1., moments * np.exp(-beta * cutoffs))
        assert accepted <= 1 - np.prod(1 - hazards) + 2e-15
        assert 1 - np.prod(1 - hazards) <= 1 - np.prod(1 - eps) < 1.
        assert accepted > np.prod(hazards)  # Descendants need no second error.


def test_archived_depth_three_ancestral_margin_grid(monkeypatch):
    import json
    from collections import Counter
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root))
    from rem_sleep_2hop import is_confident_rem_chain

    def probe_rows(suffix):
        run = json.loads((root / "results" / f"rem_sleep_3hop_smollm2-1.7b{suffix}.json").read_text())
        return run["arms"]["rem_sleep_wonm"]["sleep3_event"]["rem_audit"]["probe_rows"]

    rows = probe_rows("_thm5_s42")
    loose = {r["q1"]: r["accepted"] for r in probe_rows("_s42")}
    assert len(rows) == len(loose) == len({r["q1"] for r in rows}) == 105
    hops = [(dict(text=r["c_hat"], **r["hop2_confidence"]),
             dict(text=r["d_hat"], **r["hop3_confidence"])) for r in rows]

    def replay(ancestor, margin, entropy):
        return np.array([is_confident_rem_chain(h2, h3, -.35, margin, entropy, ancestor)
                         for h2, h3 in hops])

    np.testing.assert_array_equal(replay(1., 2.5, .85), [loose[r["q1"]] for r in rows])
    np.testing.assert_array_equal(replay(3., 5.5, .25), [r["accepted"] for r in rows])
    unlinked = np.array([r["kind"] != "linked" for r in rows])
    cons = ~unlinked & ~np.array([r["heldout"] for r in rows])
    joint = np.array([r["joint_exact"] for r in rows])
    np.testing.assert_array_equal(joint, cons)
    assert (cons.sum(), unlinked.sum()) == (20, 75)
    ancestor = np.array([h2["first_margin"] for h2, _ in hops], dtype=np.float64)
    assert (ancestor[cons].min(), ancestor[cons].max()) == (7.999999523162842, 15.375)
    tight_cons = replay(3., 5.5, .25) & cons
    for threshold, false, total in ((1., 6, 24), (2., 2, 19), (3., 0, 17), (4., 0, 17)):
        passed = replay(threshold, 5.5, .25)
        np.testing.assert_array_equal(passed & cons, tight_cons)
        assert ((passed & unlinked).sum(), passed.sum()) == (false, total)

    summary = json.loads((root / "results/theorem5_depth3_ablation.json").read_text())
    grids = summary["depth3_per_origin_roc_and_plateau"]
    axes = set(product((2.5, 3.5, 4.5, 5., 5.5, 6., 6.5), (.1, .2, .25, .4, .6, .85)))
    for key, threshold, expected in (("plateau_2d_at_legacy_hop2_1_0", 1., 0),
                                     ("plateau_2d_at_recorded_hop2", 3., 26)):
        cells = grids[key]["cells"]
        assert len(cells) == len(axes) == 42
        assert {(c["tau_M3"], c["tau_H3"]) for c in cells} == axes
        zero_fcr, high_precision = set(), set()
        for c in cells:
            pair = (c["tau_M3"], c["tau_H3"])
            passed = replay(threshold, *pair)
            n, good, false = passed.sum(), (passed & joint).sum(), (passed & unlinked).sum()
            assert (n, good, false) == (c["n_accepted"], c["n_joint_exact"], c["n_false_unlinked"])
            if false == 0:
                zero_fcr.add(pair)
            if n > 0 and 10 * good >= 9 * n:
                high_precision.add(pair)
        assert zero_fcr == high_precision
        assert len(zero_fcr) == expected

    # Count identical observable leaves independently of the threshold grid.
    def signature(r):
        return r["c_hat"], r["d_hat"], tuple(sorted(r["hop3_confidence"].items()))

    good_leaves = {signature(r) for i, r in enumerate(rows) if cons[i]}
    assert len(good_leaves) == 20
    for threshold, nonzero in ((1., [1, 1, 1, 1, 1, 2, 3]), (3., [])):
        bad = Counter(signature(r) for i, r in enumerate(rows) if unlinked[i] and ancestor[i] >= threshold)
        assert sorted(bad[s] for s in good_leaves if bad[s]) == nonzero
        if threshold == 1.:
            counts = sorted(bad[s] for s in good_leaves)
            assert counts == [0] * 13 + [1] * 5 + [2, 3]
            # Index the distinct genuine signatures, including those with equal copy counts.
            costs = Counter(sum(counts[i] for i in subset)
                            for subset in combinations(range(len(counts)), 16))
            assert sum(costs.values()) == math.comb(20, 16)
            assert min(costs) == 3 and costs[3] == math.comb(5, 3) == 10
            assert Fraction(min(costs), int(unlinked.sum())) == Fraction(3, 75)
    strictest_false = replay(1., 6.5, .1) & unlinked
    assert strictest_false.sum() == 5
    assert all(signature(r) in good_leaves for i, r in enumerate(rows) if strictest_false[i])


@pytest.mark.parametrize("length,vocab,risk", [(1, 2, .05), (3, 7, .12), (5, 31, .3)])
def test_recursive_token_probability_certificate(length, vocab, risk):
    tau_h = -math.log1p(-risk) / length
    tau_m = math.log((vocab - 1) / math.expm1(tau_h))
    logits = torch.zeros((length, vocab), dtype=DTYPE)
    logits[:, 0] = tau_m
    p = logits.softmax(-1)
    # Exact margin extremizer. The entropy bound need not be as tight.
    assert p[:, 0].prod().item() == pytest.approx(1-risk)
    logits[:, 0] += torch.linspace(4, 6, length, dtype=DTYPE)
    p = logits.softmax(-1)
    entropy = -(p * p.log()).sum(1)
    assert entropy.mean().item() <= tau_h
    le(math.exp(-entropy.sum().item()), p[:, 0].prod().item())
    # A TV perturbation can move exactly kappa mass off the greedy endpoint.
    path_mass = p[:, 0].prod().item()
    model = np.array([path_mass, 1-path_mass, 0.])
    truth = model + np.array([-.02, .005, .015])
    assert abs(model-truth).sum()/2 == pytest.approx(.02)
    le(1-risk-.02, truth[0])


@pytest.mark.parametrize("suffix,false_count", [("", 3), ("_s123", 2), ("_s777", 2)])
def test_archived_two_hop_operating_point(monkeypatch, suffix, false_count):
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root))
    from rem_sleep_2hop import is_confident_rem_chain

    report = json.loads((root / "results" / f"rem_sleep_2hop_smollm2-1.7b{suffix}.json").read_text())
    rows = report["arms"]["rem_sleep_wonm"]["sleep2_event"]["rem_audit"]["probe_rows"]
    config = report["config"]
    passed = []
    for row in rows:
        accept = is_confident_rem_chain(
            dict(text=row["b_hat"], **row["hop1_confidence"]),
            dict(text=row["c_hat"], **row["hop2_confidence"]),
            config["rem_min_logp"], config["rem_min_margin"],
            config["rem_max_entropy"], config["rem_min_hop1_margin"],
        )
        assert accept == row["accepted"]
        if accept:
            passed.append(row)
    assert sum(row["kind"] == "linked" for row in rows) == 30
    assert len(rows) == 80
    assert sum(row["joint_exact"] for row in passed) == 30
    assert sum(row["kind"] != "linked" for row in passed) == false_count


def test_archived_smollm2_capacity_and_late_horizon_checkpoints():
    import json
    from pathlib import Path

    result = Path(__file__).resolve().parents[1] / "results" / "ortho_sleep_smollm2-1.7b_n5000_head2head.json"
    run = json.loads(result.read_text())
    roll = {p["n_seen"]: p for p in run["trajectories"]["v1_soft_rollover"]["points"]}
    sleep = run["trajectories"]["v2_ortho_sleep_kl"]["points"]
    capacity = roll[5000]["unique_slots_ever"]
    window = run["sleep_every"]
    assert capacity // run["top_k"] == 652 > window
    assert [pt["n_seen"] for pt in sleep] == list(range(window, 5001, window))
    for pt in sleep:
        assert pt["unique_slots_cycle"] == window * run["top_k"]
        assert pt["cycle_fill_pct"] == pytest.approx(100 * window * run["top_k"] / capacity, abs=.005)
        assert pt["max_cycle_hits"] == 1
    for horizon, expected in [(3500, (72.22, 43.51, .03449)), (4000, (57.93, 33.68, .03781)),
                              (5000, (54.29, 37.89, .04452))]:
        checkpoint = roll[horizon]
        assert tuple(checkpoint[k] for k in ("known_f1", "mmlu_acc", "wt_kl")) == expected
        assert checkpoint["unique_slots_cycle"] == capacity and checkpoint["max_cycle_hits"] == 8
    assert tuple(sleep[-1][k] for k in ("known_f1", "mmlu_acc", "wt_kl")) == (61.50, 43.86, .03026)


@pytest.mark.parametrize("persistence", [0., .4, .9, 1.])
def test_ridge_drift_with_correlated_cycle_signs(persistence):
    cycles, ridge_scale = 7, .2
    p_same = (1 + persistence) / 2
    protected = ridge(tensor([[1.], [0.]]), tensor([1.]), ridge_scale)
    response = (tensor([[1., 0.]]) @ protected)[0, 0].item()
    exact = 0.
    for signs in product((-1, 1), repeat=cycles):
        mass = .5 * math.prod(p_same if a == b else 1 - p_same for a, b in zip(signs, signs[1:]))
        exact += mass * (sum(signs) * response)**2
    pairs = sum((cycles-h)*persistence**h for h in range(1, cycles))
    assert exact == pytest.approx((ridge_scale/(1+ridge_scale))**2 * (cycles + 2*pairs))


@pytest.mark.parametrize("overlap", [False, True])
def test_competitive_routing_union_and_joint_precision(overlap):
    # Ten linked and ten unlinked origins, three probes per origin.
    # Each rival outranks the true schema on two linked origins.
    entropy = torch.full((20, 3), 0.7, dtype=DTYPE)
    entropy[:10, 0] = 0.4
    entropy[:2, 1] = 0.2
    second = slice(0, 2) if overlap else slice(2, 4)
    entropy[second, 2] = 0.1
    entropy[10:12, 1] = 0.3
    entropy[12:14, 2] = 0.3
    passed = entropy <= 0.5
    winners = entropy.argmin(dim=1)
    admitted = passed[torch.arange(20), winners]
    linked_correct = winners[:10] == 0
    r = sum((entropy[:10, s] < entropy[:10, 0]).to(DTYPE).mean().item() for s in (1, 2))
    a = passed[:10, 0].to(DTYPE).mean().item()
    recall_bound = max(0.0, a - r)
    linked_bad = min(1 - recall_bound, r)  # Correct endpoints on the true route.
    unlinked_bad = passed[10:].to(DTYPE).mean(dim=0).sum().item()
    precision_bound = recall_bound / (recall_bound + linked_bad + unlinked_bad)
    recall = (linked_correct & admitted[:10]).to(DTYPE).mean().item()
    precision = (linked_correct & admitted[:10]).sum().item() / admitted.sum().item()
    le(1 - linked_correct.to(DTYPE).mean().item(), r)
    le(recall_bound, recall)
    le(precision_bound, precision)
    assert r == pytest.approx(0.4)
    assert unlinked_bad == pytest.approx(0.4)
    assert recall == pytest.approx(0.8 if overlap else recall_bound)
    assert precision == pytest.approx(8 / 14 if overlap else precision_bound)


def test_disjoint_rival_events_can_give_strict_precision_bound():
    # Four linked origins and one unlinked origin. Schema 0 is the true linked route.
    entropy = tensor([[.4, .2, .7], [.4, .7, .2], [.4, .7, .7],
                      [.4, .7, .7], [.8, .7, .9]])
    margins = tensor([[3, 1, 1], [3, 1, 1], [3, 1, 1], [3, 1, 1], [1, 1, 1]])
    rival_wins = entropy[:4, 1:] < entropy[:4, :1]
    assert not rival_wins.all(dim=1).any()
    r = Fraction(rival_wins.sum().item(), 4)
    winners = entropy.argmin(dim=1)
    accepted = margins[torch.arange(5), winners] >= 2.5
    correct = (winners[:4] == 0) & accepted[:4]
    observed = Fraction(correct.sum().item(), accepted.sum().item())
    assert r == Fraction(1, 2) and observed == 1
    recall_bound, wrong_bound = 1 - r, r
    assert recall_bound / (recall_bound + wrong_bound) < observed


def test_arbitrary_single_score_cutoff_only_certifies_its_own_term():
    # A single greedy binary token of mass .6 passes each loose check individually.
    p = tensor([.6, .4])
    entropy = -(p * p.log()).sum().item()
    margin = (p[0].log() - p[1].log()).item()
    for h, m in ((.7, 4.), (.01, .3)):
        assert (entropy <= h) != (margin >= m)
        entropy_bound, margin_bound = math.exp(-h), 1 / (1 + math.exp(-m))
        assert (entropy_bound if entropy <= h else margin_bound) <= p[0].item()
        assert max(entropy_bound, margin_bound) > p[0].item()


def test_competitive_entropy_gap_with_missing_and_tied_candidates():
    # Exact two-point centered gap, with an independent availability mask.
    # log cosh(z v) <= (z v)^2/2. Equality of entropies can lose the tie.
    v = 0.25
    g = v
    d = tensor([-g - v, -g + v])
    z = g / v**2
    chernoff = math.exp(-g**2 / (2 * v**2))
    mgf = torch.exp(z * (d - d.mean())).mean().item()
    le(mgf, math.exp(z**2 * v**2 / 2))
    pair_tail = (d >= 0).to(DTYPE).mean().item()
    assert pair_tail == 0.5
    le(pair_tail, math.exp(-z * g) * mgf)
    # Uniform product atoms: two true availabilities, four rival availabilities,
    # and two score outcomes. The rival wins entropy ties on mean log probability.
    failures = []
    for true_present, rival_draw, gap in product((False, True), range(4), d.tolist()):
        candidates = [(not true_present, 0.25, 0.2, -3.0, 0),
                      (rival_draw != 0, 0.25 - gap, 0.1, -2.0, 1)]
        failures.append(not true_present or min(candidates)[-1] != 0)
    empirical = tensor(failures).mean().item()
    assert empirical == 0.5 + 0.5 * 0.25 * pair_tail
    le(empirical, 0.5 + 0.5 * 0.25 * chernoff)


def test_missing_rivals_require_conditional_entropy_gap():
    # An absent rival has a placeholder entropy. Pooling it reverses the gap sign.
    true_h = tensor([.5] * 4)
    rival_h = tensor([.25, 1., 1., 1.])
    available = torch.tensor([True, False, False, False])
    gap = true_h - rival_h
    assert gap.mean() < 0 < gap[available].mean()
    outranks = available & (gap >= 0)
    conditional_tail = (gap[available] >= 0).to(DTYPE).mean()
    q = available.to(DTYPE).mean()
    assert outranks.to(DTYPE).mean() == q * conditional_tail == .25


def test_minimum_token_margin_rejects_weak_span_and_can_accept_confident_error():
    margins = tensor([[14, 14, 14, 0.1], [3, 3, 3, 3], [12, 12, 12, 12]])
    logp = torch.stack((margins, torch.zeros_like(margins)), dim=-1).log_softmax(-1)
    entropy = -(logp.exp() * logp).sum(-1).mean(-1)
    avg_logp = logp[..., 0].mean(-1)
    min_margin = (logp[..., 0] - logp[..., 1]).amin(-1)
    assert entropy[0] < entropy[1]
    assert ((entropy <= 0.85) & (avg_logp >= -0.35)).all()
    assert (min_margin >= 2.5).tolist() == [False, True, True]
    assert entropy[2] < entropy[0]  # A confident but false output can win and pass.
    for c, f in product(range(1, 5), repeat=2):
        for g, b in product(range(c + 1), range(f + 1)):
            if g + b < c + f:
                assert ((c - g) / (c + f - g - b) > c / (c + f)) == (b * c > g * f)


@pytest.mark.parametrize(
    "seed,inversions,otherwise_pass,loose_total,loose_good,good,top_routes",
    [(123, 9, 5, 57, 14, 14, 14), (777, 27, 20, 54, 15, 13, 16)],
)
def test_competitive_router_archive_replay(
    seed, inversions, otherwise_pass, loose_total, loose_good, good, top_routes, monkeypatch
):
    import json
    from collections import Counter
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root))
    from rem_sleep_natural_multihop import build_natural_multihop_dataset, exact_alias, normalize_answer

    schemas = ("venture", "landmark", "symphony", "botany", "astronomy")
    path = root / "results" / f"rem_sleep_natural_5schema_smollm2-1.7b_s{seed}.json"
    run = json.loads(path.read_text())
    audit = run["arms"]["rem_sleep_wonm"]["sleep_events"][1]["rem_audit"]
    rows = audit["probe_rows"]
    assert run["seed"] == seed and tuple(audit["router_tie_order"]) == schemas
    assert len(rows) == len({row["q1"] for row in rows}) == 70
    dataset = build_natural_multihop_dataset()
    linked = {c["q_ab"]: c for c in dataset["chains"]}
    hard = {c["q"] for c in dataset["c1_hard_same_schema"]}
    code = {c["q"] for c in dataset["c1_code"]}

    def reject(bridge, candidate, margin):
        texts = [x["text"].strip() for x in (bridge, candidate)]
        norm_b, norm_c = map(normalize_answer, texts)
        stats = ("mean_entropy", "mean_logp", "first_margin", "min_margin")
        reasons = [
            (any(not math.isfinite(x[k]) for x in (bridge, candidate) for k in stats), "nonfinite_confidence"),
            (min(bridge["mean_entropy"], candidate["mean_entropy"]) < 0, "negative_entropy"),
            (not all(texts), "empty_answer"),
            (any(len(t.split()) > 4 for t in texts), "answer_too_long"),
            (norm_c in {"", "unknown", "none", "na", "n a", "null", "unassigned"}, "invalid_target"),
            (norm_c == norm_b, "repeated_bridge"),
            (bridge["first_margin"] < 1.0, "hop1_first_margin"),
            (candidate["mean_logp"] < -0.35, "hop2_mean_logp"),
            (candidate["min_margin"] < margin, "hop2_min_margin"),
            (candidate["mean_entropy"] > 0.85, "hop2_mean_entropy"),
        ]
        return next((reason for fails, reason in reasons if fails), None)

    counts = Counter()
    by_schema = {s: Counter() for s in schemas}
    eligible = {q for q, chain in linked.items() if chain["rem_eligible"]}
    assert {row["q1"] for row in rows} == eligible | hard | code
    for row in rows:
        candidates = row["candidate_scores"]
        assert set(candidates) == set(schemas)
        assert row["thresholds"] == dict(min_margin=2.5, min_logp=-0.35, max_entropy=0.85, min_hop1_margin=1.0)
        bridge = row["hop1_confidence"]
        def rank_key(schema):
            c = candidates[schema]
            return (not c["text"].strip(), c["mean_entropy"], -c["mean_logp"],
                    -c["min_margin"], schemas.index(schema))

        order = sorted(schemas, key=rank_key)
        winner, runner = order[:2]
        top, second = candidates[winner], candidates[runner]
        assert (winner, runner) == (row["winner_schema"], row["runner_up_schema"])
        for prefix, candidate in (("winner", top), ("runner_up", second)):
            assert row[prefix + "_entropy"] == candidate["mean_entropy"]
            assert row[prefix + "_margin"] == candidate["min_margin"]
        gap = second["mean_entropy"] - top["mean_entropy"] if second["text"].strip() else None
        assert row["entropy_gap"] == gap
        passing = set()
        for rank, schema in enumerate(order, 1):
            c = candidates[schema]
            reason = reject(bridge, c, 2.5)
            assert (c["rank"], c["gate_rejection_reason"]) == (rank, reason)
            assert c["rejection_reason"] == (reason if rank == 1 else "lower_router_rank")
            if reason is None:
                passing.add(schema)
        reason = reject(bridge, top, 2.5)
        passed, loose = reason is None, reject(bridge, top, -math.inf) is None
        assert (reason, passed) == (row["rejection_reason"], row["accepted"])
        inverse = top["min_margin"] < second["min_margin"]
        assert not (passed and inverse)

        # Join independently supplied atomic labels only after the blind decision.
        q = row["q1"]
        assert sum([q in linked, q in hard, q in code]) == 1
        route = joint = False
        if q in linked:
            chain = linked[q]
            true = chain["schema"]
            route = winner == true and bool(bridge["text"].strip() and top["text"].strip())
            endpoints = (exact_alias(bridge["text"], chain["aliases_ab"]) and
                         exact_alias(candidates[true]["text"], chain["aliases_bc"]))
            joint = route and endpoints
            ahead = {s for s in order[:order.index(true)] if candidates[s]["text"].strip()}
            valid = true in passing and endpoints
            by_schema[true].update(dict(n=1, correct_pass=valid, displacement=valid * len(ahead),
                                        wrong_pass=true in passing and not endpoints,
                                        passing_rivals=len(passing & ahead)))
        else:
            counts["unlinked_candidate_passes"] += len(passing)
        counts.update(dict(linked=q in linked, hard=q in hard, code=q in code, routes=route,
                           passed=passed, joint=passed and joint, false_unlinked=passed and q not in linked,
                           false_code=passed and q in code, loose=loose, loose_joint=loose and joint,
                           inversions=inverse, inversions_loose=loose and inverse))
    assert (counts["linked"], counts["hard"], counts["code"]) == (20, 25, 25)
    assert (counts["passed"], counts["joint"], counts["routes"]) == (15, good, top_routes)
    assert (counts["inversions"], counts["inversions_loose"]) == (inversions, otherwise_pass)
    assert (counts["loose"], counts["loose_joint"]) == (loose_total, loose_good)
    assert (counts["false_unlinked"], counts["false_code"]) == (15 - good, 0)
    assert audit["rem_precision_pct"] == round(100 * good / 15, 2)
    assert audit["rem_recall_pct"] == 100 * good / 20
    assert audit["false_chain_rate_pct"] == 100 * counts["false_unlinked"] / 50
    # Evaluate the classwise bounds with counts only, independently of which
    # winner was admitted. Here both bounds are attained on the observed graph.
    correct_lower = sum(max(0, c["correct_pass"] - c["displacement"]) for c in by_schema.values())
    wrong_upper = min(20 - correct_lower, sum(min(c["n"], c["wrong_pass"] + c["passing_rivals"])
                                               for c in by_schema.values()))
    unlinked_upper = min(50, counts["unlinked_candidate_passes"])
    assert (correct_lower, wrong_upper, unlinked_upper) == (good, 0, 15 - good)
    assert correct_lower / (correct_lower + wrong_upper + unlinked_upper) == counts["joint"] / counts["passed"]


@pytest.mark.parametrize("k", [2, 3, 12])
@pytest.mark.parametrize("error", [0., 0.05, 0.4, 0.95, 1.])
def test_theorem7_symmetric_channel_pinsker_and_sharp_fano(k, error):
    channel = torch.full((k, k), error / (k - 1), dtype=DTYPE)
    channel.fill_diagonal_(1 - error)
    joint = channel / k
    info = torch.special.xlogy(joint, joint * k**2).sum().item()
    hit = joint.diag().sum().item()
    le(hit, 1 / k + math.sqrt(max(0., info) / 2))
    h = -sum(p * math.log(p) for p in (error, 1-error) if p)
    assert info == pytest.approx(math.log(k) - h - error * math.log(k-1), abs=TOL)
    assert hit == pytest.approx(1-error, abs=TOL)


def test_theorem7_conditional_decoding_with_abstentions():
    # X changes the marginal distribution of W and the decoder. Each row of a
    # decoder includes three endpoints followed by an invalid or refused answer.
    k = 3
    decoder = tensor([[[.5, 0., .1, .4], [0., .7, .2, .1]],
                      [[.1, .2, .1, .6], [.4, .2, 0., .4]]])
    for erased in (True, False):
        chance = valid = mi = actual = tv = 0.
        for x, px in enumerate((.3, .7)):
            p_w0 = tensor([.1, .1, .1] if x == 0 else [.8, .8, .8])
            if not erased:
                p_w0 = tensor([.1, .3, .6] if x == 0 else [.9, .2, .4])
            joint = torch.stack([p_w0, 1 - p_w0], 1) / k
            independent = joint.sum(0).expand_as(joint) / k
            mi += px * torch.special.xlogy(joint, joint / independent).sum().item()
            tv += px * (joint - independent).abs().sum().item() / 2
            answer = joint @ decoder[x]
            actual += px * answer[:, :k].diag().sum().item()
            chance += px * (independent @ decoder[x])[:, :k].diag().sum().item()
            valid += px * answer[:, :k].sum().item()
        assert chance == pytest.approx(valid / k)
        le(abs(actual - chance), tv)
        le(tv, math.sqrt(max(0., mi)/2))
        if erased:
            assert actual == pytest.approx(valid / k)
            assert 0 < actual < 1/k


def test_theorem7_local_constant_and_dependent_world_hits():
    t = 1.e-4
    info = (.5+t)*math.log1p(2*t) + (.5-t)*math.log1p(-2*t)
    assert math.sqrt(info/2)/t == pytest.approx(1., rel=1.e-7)
    # One fixed bijection decoded in every erased world. Perfect hits occur in
    # one world even though the mean forced-choice accuracy is exactly 1/K.
    from itertools import permutations
    fixed = [sum(i == j for i, j in enumerate(p)) for p in permutations(range(4))]
    assert min(fixed) == 0 and max(fixed) == 4
    assert Fraction(sum(fixed), 4 * len(fixed)) == Fraction(1, 4)



@pytest.fixture
def mquake(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import mquake_real_rem

    return mquake_real_rem


def edit_probe(text, lift, *, probability=15/16, **overrides):
    # A binary Wake distribution makes all three confidence statistics exact.
    p = probability
    return dict({
        "text": text,
        "stop_reason": "eos",
        "mean_entropy": -p * math.log(p) - (1-p) * math.log1p(-p),
        "min_margin": math.log(p) - math.log1p(-p),
        "mean_logp": math.log(p),
        "delta_logp_wake": lift,
    }, **overrides)


def paired_route(module, first, second, *, contrastive=True):
    keys = sorted(first)
    assert keys == sorted(second)
    vocab = {key: {"probe_template": "{s} " + key, "label": key} for key in keys}
    banks = iter((first, second))

    def generate(questions):
        bank = next(banks)
        assert len(questions) == len(keys)
        return [bank[q.split()[-1]] for q in questions]

    dreams, [audit] = module.route(
        ["Origin"], vocab, generate, module.Protocol(), contrastive=contrastive
    )
    assert bool(dreams) == audit["accepted"]
    return audit


@pytest.mark.parametrize("edited_hop", [1, 2])
def test_theorem8_probability_one_capture_and_paired_logit_rescue(mquake, monkeypatch, edited_hop):
    from types import SimpleNamespace

    class BinaryLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Parameter(tensor([[math.log(15), 0.], [0., math.log(255)]]))

        def forward(self, input_ids, attention_mask, use_cache):
            return SimpleNamespace(logits=self.table[input_ids])

    class BinaryTokenizer:
        pad_token_id = 0

        def __call__(self, q, add_special_tokens):
            return SimpleNamespace(input_ids=[int(q == "stale")])

    model = BinaryLM()
    wake = model.table.detach().clone()
    base = wake.clone()
    base[0, 0] = math.log(1/3)
    reference = [(model.table, None, base)]
    target = edit_probe("Edited answer", None, raw_suffix_ids=[0, 151645], tokens=1)
    stale = edit_probe("Stale answer", None, probability=255/256, raw_suffix_ids=[1, 151643], tokens=1)
    monkeypatch.setattr(mquake.ce.wake, "make_qa_prompt", lambda tok, q: q)
    assert mquake.score_edit_delta(
        model, BinaryTokenizer(), ["edit", "stale"], [target, stale], reference, 2
    ) == (2, 2)
    assert torch.equal(model.table, wake)
    # The implementation promotes logits to FP32 before computing cross entropy.
    for row, pw, pb in [(target, 15/16, 1/4), (stale, 255/256, 255/256)]:
        assert row["mean_logp_wake"] == pytest.approx(math.log(pw), abs=2e-7)
        assert row["mean_logp_base"] == pytest.approx(math.log(pb), abs=2e-7)
        assert row["delta_logp_wake"] == pytest.approx(math.log(pw/pb), abs=2e-7)
    assert target["min_margin"] < stale["min_margin"]
    assert target["mean_entropy"] > stale["mean_entropy"]
    assert target["mean_logp"] < stale["mean_logp"]
    bank = {"P1": stale, "P2": target}
    connector = {"P1": edit_probe("Connector", 0), "P2": edit_probe("unknown", 0)}
    first, second = (bank, connector) if edited_hop == 1 else (connector, bank)
    key = "first_winner" if edited_hop == 1 else "second_winner"
    for contrastive, expected in [(False, "P1"), (True, "P2")]:
        row = paired_route(mquake, first, second, contrastive=contrastive)
        assert row["accepted"] and row[key] == expected


def test_theorem8_span_length_normalization_can_reverse_the_route(mquake, monkeypatch):
    from types import SimpleNamespace

    class MarkovLM(torch.nn.Module):
        def __init__(self, table):
            super().__init__()
            self.table = torch.nn.Parameter(table)

        def forward(self, input_ids, attention_mask, use_cache):
            return SimpleNamespace(logits=self.table[input_ids])

    class Tokenizer:
        pad_token_id = 0

        def __call__(self, q, add_special_tokens):
            return SimpleNamespace(input_ids=[0] if q == "long" else [0, 1])

    # The second long-answer token sees its own previous ID. Its base greedy
    # continuation differs from the Wake continuation at that prefix.
    wake = tensor([[0., 0., 4.], [0., 4., 0.], [0., 0., 4.]])
    base = wake.clone()
    base[1, 1] = -0.5
    base[2, 2] = -1.
    lm = MarkovLM(wake.clone())
    long = edit_probe("Long answer", None, raw_suffix_ids=[2, 2, 151643], tokens=2)
    short = edit_probe("Short answer", None, raw_suffix_ids=[1, 151645], tokens=1)
    monkeypatch.setattr(mquake.ce.wake, "make_qa_prompt", lambda tok, q: q)
    count = mquake.score_edit_delta(lm, Tokenizer(), ["long", "short"], [long, short],
                                    [(lm.table, None, base)], 2)
    assert count == (2, 3)
    diff = wake.log_softmax(-1) - base.log_softmax(-1)
    true_long = (diff[0, 2] + diff[2, 2]).item() / 2
    true_short = diff[1, 1].item()
    assert true_long < true_short < 2 * true_long
    assert long["delta_logp_wake"] == pytest.approx(true_long, abs=2e-7)
    assert short["delta_logp_wake"] == pytest.approx(true_short, abs=2e-7)
    first = {"P1": edit_probe("Bridge", 0), "P2": edit_probe("unknown", 0)}
    row = paired_route(mquake, first, {"P1": long, "P2": short})
    assert row["accepted"] and row["second_winner"] == "P2"


@pytest.mark.parametrize("epsilon,b", [(0., 0.), (0., .125), (.25, 0.), (.25, .125)])
def test_theorem8_strict_gap_and_extremal_errors(mquake, epsilon, b):
    first = {"P1": edit_probe("Bridge", 0), "P2": edit_probe("unknown", 0)}
    # Exhaust all corners of the error box on either side of its sharp limit.
    for offset, err_edit, err_rival in product((-.03125, 0., .03125), (-b, b), (-b, b)):
        delta = epsilon + 2*b + offset
        target = edit_probe("Target", delta + err_edit)
        rival = edit_probe("Rival", epsilon + err_rival, probability=255/256)
        row = paired_route(mquake, first, {"P1": target, "P2": rival})
        target_wins = row["second_winner"] == "P1"
        assert row["accepted"]
        assert target_wins == (max(0., delta + err_edit) > max(0., epsilon + err_rival))
        if offset > 0:
            assert target_wins
        elif err_edit == -b and err_rival == b:
            assert not target_wins


@pytest.mark.parametrize("edit,stale,offset,expected", [
    (0., 0., 0., "P2"),          # Already edited, both probabilities unchanged.
    (.25, .5, 0., "P2"),         # A passing unrelated relation moves more.
    (.25, 0., -.5, "P2"),        # Zero pairwise error hides a common negative offset.
    (.25, .25, 0., "P2"),        # Equal positive lift, entropy settles the tie.
    (.5, -.5, -.25, "P1"),       # Negative rival lift clips, positive edit survives.
])
def test_theorem8_interference_and_null_fallback(mquake, edit, stale, offset, expected):
    first = {"P1": edit_probe("Bridge", 0), "P2": edit_probe("unknown", 0)}
    second = {"P1": edit_probe("Target", edit + offset),
              "P2": edit_probe("Rival", stale + offset, probability=255/256)}
    row = paired_route(mquake, first, second)
    assert row["accepted"] and row["second_winner"] == expected


@pytest.mark.parametrize("excluded,reason,overrides", [
    ("the Brídge!", "bridge_echo", {}),
    ("ORIGIN.", "subject_echo", {}),
    ("unknown", None, {}),
    ("<think>guess</think> Leaf", None, {}),
    ("Leaf", None, {"stop_reason": "length"}),
    ("Leaf", None, {"mean_entropy": .851}),
    ("Leaf", None, {"min_margin": 2.49}),
    ("Leaf", None, {"mean_logp": -.351}),
])
def test_theorem8_non_echo_and_full_gate_precede_lift(mquake, excluded, reason, overrides):
    first = {"P1": edit_probe("Órigin!", 20.), "P2": edit_probe("Bridge", 0.)}
    second = {"P1": edit_probe(excluded, 10., **overrides), "P2": edit_probe("Leaf two", 0.)}
    row = paired_route(mquake, first, second)
    assert row["first_echo_exclusions"] == {"P1": "subject_echo"}
    assert row["second_echo_exclusions"] == ({"P1": reason} if reason else {})
    assert row["accepted"] and row["first_winner"] == row["second_winner"] == "P2"
    # A genuine self-loop has the same structural rejection as a hallucinated echo.
    second["P2"] = edit_probe("Bridge", 0.)
    assert not paired_route(mquake, first, second)["accepted"]


@pytest.mark.parametrize("ridge_value,tail", [(0., 0.), (0., .25), (.2, 0.), (.2, .25)])
def test_theorem8_orthogonal_prefix_bound(ridge_value, tail):
    q = torch.diag(tensor([1., 1., 0.]))
    p = ridge(torch.eye(3, dtype=DTYPE)[:, :2], tensor([4., 2.]), ridge_value)
    c = tensor([[1., -.5, 1.], [.3, 1., -1.]])
    down = tensor([[1., 1.], [-.5, 1.], [.25, -.5]])
    lipschitz = down.norm(dim=1).max().item()
    h = tensor([[1., -2., tail], [2., .5, -2*tail]])
    base = tensor([[.2, -1., .4], [-.1, .9, 1.]])
    v = h @ p.T @ c.T
    u = v @ down.T
    shift = (base + u).log_softmax(-1) - base.log_softmax(-1)
    expected = u - torch.logsumexp(base.log_softmax(-1) + u, -1, keepdim=True)
    torch.testing.assert_close(shift, expected, atol=TOL, rtol=0)
    for token_shift, logit_change in zip(shift, u):
        le(token_shift.abs().max().item(), (logit_change.max()-logit_change.min()).item())
    mean_lift = (shift[0, 0] + shift[1, 1]).item() / 2
    response = 2 * lipschitz * v.norm(dim=-1).mean().item()
    le(abs(mean_lift), response)
    tail_norm = (h - h @ q).norm(dim=1)
    upper = 2 * lipschitz * op(c) * (op(p @ q) * (h @ q).norm(dim=1) + tail_norm)
    le(response, upper.mean().item())
    assert op(p @ q) == pytest.approx(ridge_value / (2 + ridge_value))
    if ridge_value == tail == 0:
        assert shift.count_nonzero() == 0
    else:
        assert abs(mean_lift) > 0


def test_theorem8_small_mean_background_response_allows_a_large_rival_lift():
    # A perfectly protected sketch misses one direction reached by a routed prefix.
    p = torch.diag(tensor([0., 1.]))
    rare = 1.e-6
    le(sq(p @ torch.diag(tensor([math.sqrt(1-rare), math.sqrt(rare)]))), rare)
    shift = tensor([0., 1.]).log_softmax(-1)[1].item() + math.log(2)
    assert shift > .3


@pytest.mark.parametrize("n,gap,s", [(4, .5, 2), (8, 1., 3), (12, 1.5, 5)])
def test_theorem8_finite_sample_tails_against_production_ranking(mquake, n, gap, s):
    # Exhaust the binomial law of n fair signs. Every rival shares the same
    # error and the edited candidate has the opposite error (strong dependence).
    keys = [f"P{i}" for i in range(s)]
    first = {k: edit_probe("unknown", 0.) for k in keys}
    first[keys[0]] = edit_probe("Bridge", 0.)
    misroute = positive_null = 0.
    threshold = .25 + gap / 2
    for plus in range(n + 1):
        e = (2 * plus - n) / n
        mass = math.comb(n, plus) / 2**n
        second = {k: edit_probe("Rival", .25 + e, probability=255/256) for k in keys}
        second[keys[-1]] = edit_probe("Target", .25 + gap - e)
        row = paired_route(mquake, first, second)
        assert row["accepted"]
        loses = row["second_winner"] != keys[-1]
        assert loses == (2 * e >= gap)
        misroute += mass * loses
        any_null_above = max(v["delta_logp_wake"] for k, v in second.items() if k != keys[-1]) > threshold
        positive_null += mass * any_null_above
    bound = min(1., s * math.exp(-n * gap**2 / 8))
    le(misroute, bound)
    le(positive_null, min(1., (s-1) * math.exp(-n * (threshold-.25)**2/2)))
    assert 0 < misroute < 1
    if n == 12:
        assert bound < .2


def test_theorem8_joint_bound_and_null_rate_coverage():
    # Finite population law with all unavailable or misranked edited spans
    # producing a false write, so both inequalities in (32) attain equality.
    pi, f = Fraction(3, 4), Fraction(1, 4)
    hazards = []
    for unavailable, noisy in [(Fraction(1, 5), Fraction(1, 4)), (Fraction(1, 3), Fraction(1, 8))]:
        hazards.append(unavailable + (1-unavailable) * noisy)
    u1, u2 = hazards
    correct = pi * (1-u1) * (1-u2)
    false = pi * u1 + pi * (1-u1) * u2 + (1-pi) * f
    r = (1-u1) * (1-u2)
    assert false == pi*(1-r) + (1-pi)*f
    assert correct / (correct+false) == pi*r / (pi*r + pi*(1-r) + (1-pi)*f)
    # Exact noncoverage of the one-sided finite-sample certificate on null origins.
    n, gamma = 48, .05
    for rate in (.01, .2, .5, .9, 1.):
        radius = math.sqrt(math.log(1 / gamma) / (2*n))
        miss = sum(math.comb(n, k) * rate**k * (1-rate)**(n-k)
                   for k in range(n+1) if rate > min(1., k/n + radius))
        le(miss, gamma)


def test_theorem8_qwen_dev_confidence_winners_have_no_paired_lift():
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "results" / "mquake_qwen3_4b_dev.json"
    audit = json.loads(path.read_text())["blocks"]["dev"]["rem_sleep_wonm"]["telemetry"]["router"]
    by_subject = {r["subject"]: r for r in audit}
    for subject, bridge, stale, margin in [
        ("Louis van Gaal", "Manchester United F.C.", "Old Trafford", 4.5),
        ("Kubuntu", "Canonical Group", "University of Toronto", 2.5),
    ]:
        row = by_subject[subject]
        assert row["accepted"] and row["first"][row["first_winner"]]["text"] == bridge
        leaf = row["second"][row["second_winner"]]
        assert (leaf["text"], leaf["min_margin"]) == (stale, margin)
        assert "mean_logp_base" not in leaf and "delta_logp_wake" not in leaf



def test_theorem8_simulated_edit_banks_through_paired_scorer_and_router(mquake, monkeypatch):
    from types import SimpleNamespace

    rng = np.random.default_rng(8051)
    count, relations = 48, ("P1", "P2", "P3")
    vocab = {k: {"probe_template": "{s} " + k, "label": k} for k in relations}
    subjects = [f"Origin {i}" for i in range(count)]
    bridges = [f"Bridge {i}" for i in range(count)]
    prompts = [f"{name} {key}" for name in bridges for key in relations]
    context = {q: i + 4 for i, q in enumerate(prompts)}
    intended = rng.integers(len(relations), size=count)
    width = len(prompts) + 4
    wake = torch.full((width, width), -60., dtype=DTYPE)
    base = wake.clone()
    true_lifts = {}
    for i, target in enumerate(intended):
        rival = (target + 1) % len(relations)
        edit_lift = rng.uniform(.4, .9)
        for j, key in enumerate(relations):
            q = f"{bridges[i]} {key}"
            pw = .995 if j == rival else rng.uniform(.94, .965)
            lift = edit_lift if j == target else rng.uniform(0., .05)
            if i % 3 == 1 and j == rival:
                lift = edit_lift + .2
            if i % 3 == 2:
                lift = 0.
            pb = pw * math.exp(-lift)
            for table, prob in [(wake, pw), (base, pb)]:
                table[context[q], j + 1] = math.log(prob)
                table[context[q], 0] = math.log1p(-prob)
            true_lifts[q] = lift

    class ProbeLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Parameter(wake.clone())

        def forward(self, input_ids, attention_mask, use_cache):
            return SimpleNamespace(logits=self.table[input_ids])

    class Tokenizer:
        pad_token_id = 0

        def __call__(self, q, add_special_tokens):
            return SimpleNamespace(input_ids=[context[q]])

    lm = ProbeLM()
    monkeypatch.setattr(mquake.ce.wake, "make_qa_prompt", lambda tok, q: q)
    leaves = {}
    for q, index in context.items():
        logp = wake[index].log_softmax(-1)
        top, ids = logp.topk(2)
        leaves[q] = dict(text=f"Leaf {ids[0].item()}", tokens=1,
                         raw_suffix_ids=[ids[0].item(), 151645], stop_reason="eos",
                         mean_entropy=-(logp.exp() @ logp).item(),
                         min_margin=(top[0]-top[1]).item(), mean_logp=top[0].item())
    assert mquake.score_edit_delta(lm, Tokenizer(), prompts, list(leaves.values()),
                                   [(lm.table, None, base)], 12) == (len(prompts), len(prompts))
    assert torch.equal(lm.table, wake)
    for q in prompts:
        assert leaves[q]["delta_logp_wake"] == pytest.approx(true_lifts[q], abs=3e-7)

    def generate(questions):
        if questions[0] in leaves:
            assert questions == prompts
            return [leaves[q] for q in questions]
        return [edit_probe(bridge if j == 0 else "unknown", 0.)
                for bridge in bridges for j in range(len(relations))]

    for contrastive in (False, True):
        dreams, rows = mquake.route(subjects, vocab, generate, mquake.Protocol(),
                                   contrastive=contrastive)
        assert len(dreams) == count
        for i, (row, target) in enumerate(zip(rows, intended, strict=True)):
            rival = (target + 1) % len(relations)
            expected = target if contrastive and i % 3 == 0 else rival
            assert row["accepted"] and row["second_winner"] == relations[expected]



def test_theorem8_margin_order_can_disagree_with_entropy_in_a_larger_vocabulary():
    def stats(logits):
        lp = tensor(logits).log_softmax(0)
        return -(lp.exp() @ lp).item(), (lp[0]-lp[1]).item(), lp[0].item()

    target_h, target_m, target_lp = stats([0., -3., -40., -40., -40.])
    rival_h, rival_m, rival_lp = stats([0., -4., -4., -4., -4.])
    assert 2.5 < target_m < rival_m
    assert target_h < rival_h < .85 and min(target_lp, rival_lp) > -.35


def test_theorem8_base_probability_ceiling_and_equality_limit():
    base = tensor([.98, .999, .99])
    ceiling = -base.log().mean().item()
    assert 0 < ceiling < .02
    for wake in (base, tensor([.99, .98, .9995]), torch.ones_like(base)):
        lift = (wake.log() - base.log()).mean().item()
        le(lift, ceiling)
        if torch.equal(wake, base):
            assert lift == 0
        if torch.all(wake == 1):
            assert lift == pytest.approx(ceiling, abs=TOL)


def test_theorem8_lexicographic_ties_use_margin_then_string_id(mquake):
    # Equal measured entropy can occur after rounding. Mean log probability
    # gates once and does not settle a tie between two passing probes.
    first = {k: edit_probe("Bridge" if k == "P2" else "unknown", 0.) for k in ("P2", "P10")}
    second = {"P2": edit_probe("Target", 1., mean_logp=-.25, min_margin=4.),
              "P10": edit_probe("Rival", 1., mean_logp=-.01, min_margin=3.)}
    assert paired_route(mquake, first, second)["second_winner"] == "P2"
    second["P10"]["min_margin"] = 4.
    assert paired_route(mquake, first, second)["second_winner"] == "P10"


def test_theorem9_switching_rivals_exact_loss_and_prefix_specific_budget():
    # Rows represent fixed prefix/rival pairs. The closest rival changes twice.
    initial = tensor([1, 4, 6])
    adverse = tensor([[-.5, 3, 1], [-.5, -2, 5], [.25, -1, -2]])
    initial_margin = initial.min().item()
    assert len(set((initial - adverse.cumsum(0)).argmin(1).tolist())) > 1
    for k in range(len(adverse) + 1):
        drift = adverse[:k].sum(0)
        end = initial - drift
        assert initial_margin - end.min() == (drift - (initial - initial_margin)).max()
        le((initial - adverse[:k].abs().sum(0)).min().item(), end.min().item())

    # An initially distant rival can absorb more drift than the smallest margin.
    adverse = tensor([.25, 2, 3])
    assert (initial - adverse).min() > 0 and initial_margin <= adverse.max()


@pytest.mark.parametrize("cycles", [0, 1, 3, 8])
def test_theorem9_nonlinear_hybrid_network_all_prefixes(cycles):
    # A readout sums all visible positions after a tanh hidden layer. Replacing
    # the first and then the second weight gives distinct intermediate inputs.
    rng = torch.Generator().manual_seed(1909)
    inputs = torch.randn(3, 4, generator=rng, dtype=DTYPE)
    first = torch.randn(3, 3, generator=rng, dtype=DTYPE)
    second = torch.randn(4, 3, generator=rng, dtype=DTYPE)
    projections = [torch.diag(tensor(v)) for v in ([.125, 0, 1], [1, .25, 0])]
    prefixes = [inputs[:, :i] for i in range(1, inputs.shape[1] + 1)]
    target_ids = [(second @ (first @ h).tanh()).sum(1).argmax().item() for h in prefixes]

    def gaps(left, right):
        rows = []
        for h, target in zip(prefixes, target_ids):
            logits = (right @ (left @ h).tanh()).sum(1)
            rows.extend(logits[target] - logits[r] for r in range(len(logits)) if r != target)
        return torch.stack(rows)

    initial = gaps(first, second)
    assert initial.min() > 0
    budget = torch.zeros_like(initial)
    for _ in range(cycles):
        old = gaps(first, second)
        writes = [.05 * torch.randn(w.shape, generator=rng, dtype=DTYPE) for w in (first, second)]
        # Start each further window from its actual merged native checkpoint.
        ideal = [w + c @ p for w, c, p in zip((first, second), writes, projections)]
        new_first, new_second = [w.to(torch.bfloat16).to(DTYPE) for w in ideal]
        err1, err2 = new_first - ideal[0], new_second - ideal[1]
        hybrid = gaps(new_first, second)
        final = gaps(new_first, new_second)
        costs = []
        for h, target in zip(prefixes, target_ids):
            hidden = (new_first @ h).tanh()
            # The two Lipschitz bounds include the sum across prefix positions.
            read_gain = math.sqrt(h.shape[1])
            first_response = op(writes[0]) * (projections[0] @ h).norm() + op(err1) * h.norm()
            second_response = op(writes[1]) * (projections[1] @ hidden).norm() + op(err2) * hidden.norm()
            for rival in range(len(second)):
                if rival == target:
                    continue
                first_cost = read_gain * (second[target] - second[rival]).norm() * first_response
                second_cost = read_gain * math.sqrt(2) * second_response
                i = len(costs)
                le(abs((old - hybrid)[i].item()), first_cost.item())
                le(abs((hybrid - final)[i].item()), second_cost.item())
                costs.append(first_cost + second_cost)
        budget += torch.stack(costs)
        first, second = new_first, new_second
        le((initial - budget).min().item(), final.min().item())
    if cycles == 0:
        assert torch.equal(initial, gaps(first, second)) and not budget.any()


@pytest.mark.parametrize("rho", [0., .125, .75, 1.])
@pytest.mark.parametrize("cycles", [1, 3])
def test_theorem9_coherent_writes_attain_uniform_and_pairwise_budgets(rho, cycles):
    # One comparison with known scalar downstream gain. Reverse every sign
    # for the favorable case to distinguish a worst-case bound from a prediction.
    c = tensor([[0., 0.]])
    x = tensor([1.5, 0.])
    p = torch.diag(tensor([rho, 1.]))
    budget = 0.
    for k in range(1, cycles + 1):
        b = k / 4
        eps = k / 64
        raw, error = tensor([[-b, 0.]]), tensor([[-eps, 0.]])
        c = c + raw @ p + error
        budget += 2 * x.norm().item() * (rho * b + eps)
        adverse_gap = 4 + 2 * (c @ x).item()
        favorable_gap = 4 - 2 * (c @ x).item()
        assert adverse_gap == pytest.approx(4 - budget)
        assert favorable_gap == pytest.approx(4 + budget)


@pytest.mark.parametrize("ridge_value,tail", [(0., 0.), (0., .5), (.25, 0.), (.25, .5), (.25, 1.)])
def test_theorem9_ridge_and_uncovered_memory_energy(ridge_value, tail):
    basis = tensor([[1.], [0.]])
    p = ridge(basis, tensor([1.]), ridge_value)
    # The second column is at a different position in the same prefix.
    h = torch.diag(tensor([math.sqrt(1 - tail**2), tail]))
    rho_squared = sq(p @ h) / sq(h)
    residual = ridge_value / (1 + ridge_value)
    assert rho_squared == pytest.approx(residual**2 * (1 - tail**2) + tail**2)
    if tail == 1:
        assert rho_squared == 1


@pytest.mark.parametrize("margin,step", [(1., 2.), (1., 1.), (1., .25), (1.125, .25), (1., 1 / 128)])
def test_theorem9_unprotected_first_tie_or_loss(margin, step):
    gaps = [margin]
    while gaps[-1] >= 0:
        gaps.append(gaps[-1] - step)
    # Index zero is the rival, so the decoder resolves ties against the target.
    predictions = [torch.argmax(tensor([0., g])).item() for g in gaps]
    assert predictions.index(0) == math.ceil(margin / step)
    assert next(k for k, g in enumerate(gaps) if g < 0) == math.floor(margin / step) + 1


@pytest.mark.parametrize("exponent,margin_factor", [
    (-4, .5), (0, .5), (0, 1.), (0, 1.5), (6, 1.), (6, 1.5),
])
def test_theorem9_native_bf16_merge_attains_quantization_boundary(monkeypatch, exponent, margin_factor):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from ortho_sleep_wonm import _OrthoLowRankLinearAdapter

    scale = 2.**exponent
    half_ulp = scale / 256
    weight = tensor([[scale, scale + 2 * half_ulp]])
    h = tensor([1., 1.])
    layer = torch.nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        layer.weight.copy_(weight)
    adapter = _OrthoLowRankLinearAdapter(
        layer, 1, (h / h.norm()).float()[None, :], torch.ones(1),
        init_B=torch.ones(1, 1), init_A=tensor([[half_ulp, -half_ulp]]),
    )
    merged, delta, _ = adapter.merge_into_base()
    delta = delta.to(DTYPE)
    assert (delta @ h).item() == 0
    stored = merged.weight.detach().to(DTYPE)
    error = stored - (weight + delta)
    assert torch.equal(stored, tensor([[scale, scale]]))
    assert torch.equal(error, torch.full_like(error, -half_ulp))
    cost = 2 * half_ulp
    assert op(error) * h.norm().item() == pytest.approx(cost)
    assert op(error) == pytest.approx(.5 * torch.full_like(error, 2 * half_ulp).norm().item())
    bias = margin_factor * cost - (weight @ h).item()
    before, after = [(w @ h).item() + bias for w in (weight, stored)]
    assert before > 0 and before - after == cost
    assert torch.argmax(tensor([0., after])).item() == int(before > cost)


@pytest.mark.parametrize("weak_step", [0, 1, 2])
def test_theorem9_greedy_preservation_includes_late_tokens_and_stop(weak_step):
    target = (1, 2, 3)  # 3 terminates the answer. 0 is an off-path rival.
    margins = tensor([2., 2., 2.])
    margins[weak_step] = .75
    costs = tensor([.25, .25, .25])

    def decode(gaps):
        sequence = []
        while tuple(sequence) == target[:len(sequence)] and len(sequence) < len(target):
            i = len(sequence)
            logits = torch.full((4,), -8., dtype=DTYPE)
            logits[0], logits[target[i]] = 0., gaps[i]
            sequence.append(logits.argmax().item())
        return tuple(sequence)

    assert decode(margins) == target
    for k in range(1, 4):
        decoded = decode(margins - k * costs)
        if k < 3:
            assert margins.min() > k * costs.max() and decoded == target
        else:
            assert decoded[:weak_step] == target[:weak_step] and decoded[weak_step] == 0
            if weak_step == 2:
                assert decoded[:2] == target[:2] and decoded[-1] != target[-1]


def test_theorem9_endpoint_recovery_does_not_imply_all_checkpoint_survival():
    gaps = tensor([.5, -.25, .25, .5])
    losses = gaps[:-1] - gaps[1:]
    assert losses.sum().item() == 0 and losses.abs().sum().item() > gaps[0]
    assert gaps[-1] == gaps[0] and not (gaps > 0).all()


@pytest.mark.parametrize("all_adverse", [True, False])
def test_theorem9_empirical_survival_curve_and_first_divergent_rival(all_adverse):
    # Two target decisions per origin, with a single rival favored on ties.
    # The last origin was already wrong at acquisition and stays off the panel.
    initial = tensor([[.25, 2.], [1., .5], [2., 1.], [1.5, 2.], [-.5, 1.]])
    changes = torch.full_like(initial, -.25)
    if not all_adverse:
        changes[0, 0] *= -1
    initial_hits = (initial > 0).all(1)
    survivors = initial_hits.clone()
    for k in range(7):
        gaps = initial + k * changes
        hits = (gaps > 0).all(1)
        survivors &= hits
        certified = initial_hits & (initial.min(1).values > k * .25)
        assert (certified & ~survivors).sum() == 0
        if all_adverse:
            assert torch.equal(certified, survivors)
        elif k > 0:
            assert survivors.sum() > certified.sum()
        for origin in torch.where(initial_hits & ~hits)[0]:
            first_divergence = torch.where(gaps[origin] <= 0)[0][0]
            drift = -k * changes[origin, first_divergence]
            assert drift >= initial[origin, first_divergence]


def test_theorem9_unprojected_bias_change_must_enter_the_budget():
    # A completely protected input alone cannot control an independent readout bias.
    h = tensor([1., 0.])
    raw, p = tensor([[32., -8.]]), torch.diag(tensor([0., 1.]))
    initial_gap, bias_change = .25, -.5
    merged_gap = initial_gap + (raw @ p @ h).item() + bias_change
    assert (p @ h).norm() == 0 and merged_gap < 0
    assert initial_gap - merged_gap == abs(bias_change)


@pytest.mark.parametrize("channel_hit", [.5, .625, 1.])
def test_theorem9_information_ceiling_and_margin_survival_need_no_independence(channel_hit):
    # Uniform binary key J and a symmetric weight channel W. Acquisition and
    # the budget both depend on W. Enumerate the joint law, including abstention.
    info = sum(p * math.log(2 * p) for p in (channel_hit, 1 - channel_hit) if p)
    certified = persistent = terminal = valid = 0.
    for key, weight_bit in product(range(2), repeat=2):
        mass = .5 * (channel_hit if key == weight_bit else 1 - channel_hit)
        # The fragile W=1 branch initially abstains then emits key class 1.
        predictions = [0, 0, 0, 0] if weight_bit == 0 else [None, 1, 1, 1]
        margin, cost = (1., .25) if weight_bit == 0 else (.25, 1.)
        certified += mass * (predictions[0] == key and margin > cost)
        persistent += mass * all(out == key for out in predictions)
        terminal += mass * (predictions[-1] == key)
        valid += mass * (predictions[-1] is not None)
    assert certified == persistent == channel_hit / 2 and terminal == channel_hit
    le(persistent, terminal)
    le(terminal, min(1., .5 + math.sqrt(info / 2)))
    if channel_hit == .5:
        assert terminal == valid / 2


@pytest.mark.parametrize("arm,key,form,initial,retained", [
    ("intact_rem", "original_hit", "direct", 4, 2),
    ("intact_rem", "original_hit", "paraphrase", 3, 2),
    ("donor_swap_rem", "donor_hit", "direct", 7, 2),
    ("donor_swap_rem", "donor_hit", "paraphrase", 7, 5),
])
def test_theorem9_wave6a_same_origin_endpoint_survival(arm, key, form, initial, retained):
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "results" / "cross_epoch_donor_smollm2_1_7b_pilot_v12.json"
    archive = json.loads(path.read_text())
    run = archive["worlds"]["0"]["arms"][arm]
    assert set(run["scores"]) == {"2", "5"}
    assert [run["phases"][k]["atomic_writes"] for k in ("3", "4", "5")] == [250] * 3
    hits = []
    for k in ("2", "5"):
        rows = run["scores"][k]["forms"][form]["rows"]
        assert sum(key in r for r in rows.values()) == 12
        hits.append({origin for origin, row in rows.items() if row.get(key)})
    before, after = hits
    assert (len(before), len(after), len(before & after)) == (initial, retained, retained)


@pytest.mark.parametrize("eta", [0.0, 0.25])
def test_referee_ridge_uses_positive_metric_support(monkeypatch, eta):
    from pathlib import Path
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from ortho_sleep_wonm import LayerNullSpaceBasis, right_project_null

    singular = tensor([0, 2, 3])
    config = SimpleNamespace(lambda_null=eta, med_s2_bg=2.)
    weights = LayerNullSpaceBasis._compute_ridge_weights(config, singular)
    identity = torch.eye(3, dtype=DTYPE)
    actual = right_project_null(identity.float(), identity.float(), weights.float())
    expected = ridge(identity, singular.square(), 2 * eta)
    torch.testing.assert_close(actual.double(), expected, atol=6e-8, rtol=0)
    assert actual[0, 0] == 1
    assert torch.equal(ridge(identity, torch.zeros_like(singular), eta), identity)


def test_referee_noncommuting_domain_projectors_and_joint_fit():
    a = tensor([[1.], [0.]])
    b = tensor([[1.], [1.]]) / math.sqrt(2)
    pa, pb = [ridge(v, tensor([1.]), 0) for v in (a, b)]
    joint_basis = torch.linalg.qr(torch.cat((a, b), dim=1)).Q
    joint = ridge(joint_basis, tensor([1., 1.]), 0)
    assert op(joint) == pytest.approx(0)
    assert op(pa @ pb - pb @ pa) == pytest.approx(.5)
    assert op(pa @ pb) == pytest.approx(1 / math.sqrt(2))
    assert (pb @ pa @ b).norm().item() == pytest.approx(.5)


def test_referee_rounded_basis_leaks_on_fully_covered_input(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from ortho_sleep_wonm import right_project_null

    u = tensor([[1., 1.]]) / math.sqrt(2)
    ideal = ridge(u.T, tensor([1.]), 0)
    runtime = right_project_null(torch.eye(2), u.half(), torch.ones(1)).double()
    leak = (runtime @ u.T).norm().item()
    assert (ideal @ u.T).norm() < TOL < leak
    le(leak, op(runtime - ideal))


def test_referee_adaptive_write_requires_conditional_second_moment():
    unit = torch.eye(2, dtype=DTYPE)
    marginal = unit / 2
    # The chosen write and the evaluation input have the same index.
    responses = [sq(x[None, :] @ x) for x in unit]
    marginal_formula = [float(x @ marginal @ x) for x in unit]
    conditional_formula = [float(x @ torch.outer(x, x) @ x) for x in unit]
    assert np.mean(responses) == np.mean(conditional_formula) == 1
    assert np.mean(marginal_formula) == .5


@pytest.mark.parametrize("slots,budget,fill,full", [
    (1, 1, 1., True), (5, 2, .8, True), (4, 2, 1., True), (2, 3, 1., False)
])
def test_referee_full_writes_and_strict_reserve(slots, budget, fill, full):
    window = max(1, slots // budget)
    remaining = set(range(slots))
    claims = []
    for _ in range(window):
        allocated = set(sorted(remaining)[:budget])
        remaining -= allocated
        claims.append(len(allocated))
    assert (min(claims) == budget) == full == (window * budget <= slots)
    assert 1 - len(remaining) / slots == pytest.approx(fill)
    assert bool(remaining) == (window * budget < slots)


def test_referee_memory_shield_fallback_changes_eligible_pool(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from ortho_sleep_wonm import _build_tiny_verify_model_and_tok
    from wonm_sleep_v2 import SleepWONMConfig, SleepWONMController

    model, _ = _build_tiny_verify_model_and_tok(d=4, d_ff=8, n_layers=2, dtype=DTYPE)
    ctrl = SleepWONMController(model, SleepWONMConfig(top_k=4, alloc_policy="global"))
    ctrl.mem_shield.fill_(True)
    ctrl.mem_shield[0, 0] = False
    claims = ctrl._select_slots(torch.ones_like(ctrl.bg_e2))
    assert sum(cols.numel() for cols in claims.values()) == 4
    assert sum(int(ctrl.mem_shield[layer, cols].sum()) for layer, cols in claims.items()) >= 3


@pytest.mark.parametrize("kept", [1, 2, 3])
def test_referee_coarsening_gap_is_conditional_tail_kl(kept):
    p = tensor([.6, .39, .01])
    q = tensor([.6, .01, .39])

    def kl(left, right):
        return float(left @ (left.log() - right.log()))

    if kept == len(p):
        coarse, correction = kl(p, q), 0.
    else:
        pt, qt = p[kept:], q[kept:]
        coarse = kl(torch.cat((p[:kept], pt.sum()[None])), torch.cat((q[:kept], qt.sum()[None])))
        correction = float(pt.sum()) * kl(pt / pt.sum(), qt / qt.sum())
    assert kl(p, q) == pytest.approx(coarse + correction)
    if kept == 1:
        assert coarse == 0 < correction


def test_referee_joint_feature_kl_with_zero_down_edit_and_softmax_gauge():
    x = tensor([1., -1.])
    # One SwiGLU unit, old gate zero, up activation one, fixed down readout x.
    base = torch.zeros_like(x)
    change = F.silu(tensor(1.)) * x
    divergence = softmax_kl(base, change).item()
    assert 0 < divergence <= sq(change) / 4
    assert softmax_kl(base, torch.full_like(x, 8.)).item() == pytest.approx(0)


def test_referee_top_k_membership_needs_kth_boundary_gap():
    scores = tensor([10, 1, .99])
    rival_change = tensor([0, -.02, .02])
    old = scores.topk(2).indices.tolist()
    new = (scores + rival_change).topk(2).indices.tolist()
    assert math.sqrt(2) * rival_change.norm() < scores[0] - scores[1]
    assert old == [0, 1] and new == [0, 2]
    small_change = rival_change / 8
    assert math.sqrt(2) * small_change.norm() < scores[1] - scores[2]
    assert (scores + small_change).topk(2).indices.tolist() == old


@pytest.mark.parametrize("beta", [.5, 1., 2.])
def test_referee_tempered_group_odds_and_sampler_mask(monkeypatch, beta):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from zerobuf_sleep_wonm import contrastive_wake_delta_logits, sample_top_p

    wake = tensor([.6, .3, .1])
    base = tensor([.4, .2, .4])
    gamma = .5
    logits = contrastive_wake_delta_logits(wake.log(), base.log(), gamma=gamma, tau_plaus=3)
    prob = (beta * logits.double()).softmax(0)
    gap = math.log(1.5 / .25)
    odds = wake[-1]**beta / (wake[:2]**beta).sum() * math.exp(-beta * gamma * gap)
    assert float(prob[-1] / prob[:2].sum()) == pytest.approx(float(odds), rel=5e-7)
    naive = contrastive_wake_delta_logits(wake.log(), base.log(), gamma=0, tau_plaus=0)
    masked = contrastive_wake_delta_logits(wake.log(), base.log(), gamma=gamma, tau_plaus=0)
    assert torch.isfinite(naive).all() and torch.isfinite(masked).tolist() == [True, False, False]
    for temperature in (0, 1 / beta):
        assert sample_top_p(logits[None], temperature, .01, tensor([[.99]])).item() == 0


def test_referee_zero_prevalence_and_empty_acceptance():
    linked = np.zeros(4, dtype=bool)
    for admitted in ([False, True, True, False], [False] * 4):
        n = sum(admitted)
        assert np.count_nonzero(linked & admitted) == 0
        assert np.count_nonzero(~linked & admitted) == n
        if n:
            assert np.count_nonzero(linked & admitted) / n == 0
        else:
            with pytest.raises(ZeroDivisionError):
                Fraction(0, n)


def test_referee_zero_deviation_atom_passes_the_recursive_inclusive_gate(mquake):
    from rem_sleep_natural_multihop import _chain_rejection_reason as reject

    good = dict(text="Bridge", first_margin=3., mean_entropy=.25, mean_logp=-.1, min_margin=3.)
    bad = dict(good, text="Wrong")
    assert reject(good, bad, min_margin=3., max_entropy=.25) is None
    assert reject(good, bad, min_margin=math.nextafter(3., math.inf)) == "hop2_min_margin"
    assert reject(good, bad, max_entropy=math.nextafter(.25, 0.)) == "hop2_mean_entropy"


def test_referee_shared_leaf_signature_fractional_and_deterministic_gates():
    # Each of two genuine origins and one unlinked origin presents the same leaf.
    counts = (2, 1)
    fractional = [g for g in (Fraction(0), Fraction(1, 2), Fraction(1)) if counts[0] * g >= 1]
    deterministic = [g for g in fractional if g.denominator == 1]
    assert min(counts[1] * g for g in fractional) == Fraction(1, 2)
    assert min(counts[1] * g for g in deterministic) == 1
    # An oracle accepting by origin bypasses the identical observation.
    oracle = [True, True, False]
    assert sum(oracle[:2]) >= 1 and int(oracle[2]) < min(fractional)


@pytest.mark.parametrize("second", [(False, False, True, True), (True, True, False, False)])
def test_referee_joint_gate_lower_bound_requires_joint_mass(second):
    first = np.array([True, True, False, False])
    second = np.array(second)
    intersection = np.mean(first & second)
    lower = max(0., 1 - np.mean(~first) - np.mean(~second))
    assert lower <= intersection <= min(first.mean(), second.mean())
    assert intersection == (0 if np.array_equal(second, ~first) else .5)


@pytest.mark.parametrize("prior", [[1.], [.5, .5], [.75, .25]])
def test_referee_erased_channel_validity_and_nonuniform_prior(prior):
    prior = tensor(prior)
    k = prior.numel()
    # Decoder class probabilities and an explicit abstention column.
    prediction = tensor([.75] + [0.] * (k - 1) + [.25])
    joint = torch.outer(prior, prediction)
    valid = float(joint[:, :k].sum())
    hit = float(joint[:, :k].diag().sum())
    assert hit == pytest.approx(float(prior @ prediction[:k]))
    if torch.allclose(prior, torch.full_like(prior, 1 / k)):
        assert hit == pytest.approx(valid / k)
    else:
        assert hit > valid / k
        le(hit, float(prior.max()))


def test_referee_conditioning_on_handoff_can_bias_erased_chance():
    # Uniform keys, constant erased weights, a fixed valid guess and a key-dependent screen.
    keys = np.arange(4)
    guess = np.zeros_like(keys)
    success = keys == guess
    assert success.mean() == .25
    assert success[success].mean() == 1
    assert np.bincount(keys[success], minlength=4).tolist() == [1, 0, 0, 0]


def test_referee_pinsker_uses_same_validity_under_reference_law():
    # Non-erased binary symmetric channel. Invalid output occurs only at weight index 1.
    joint = tensor([[.45, .05], [.05, .45]])
    reference = torch.outer(joint.sum(1), joint.sum(0))
    info = float((joint * (joint / reference).log()).sum())
    valid = float(joint[:, 0].sum())
    assert valid == float(reference[:, 0].sum())
    assert reference[0, 0] == valid / 2
    le(float(joint[0, 0]), valid / 2 + math.sqrt(info / 2))


def test_referee_postselection_changes_a_fixed_span_error_tail():
    errors = tuple(product((-1., 1.), repeat=2))
    fixed = sum(a > 0 for a, _ in errors)
    selected = sum(max(a, b) > 0 for a, b in errors)
    assert Fraction(fixed, len(errors)) == Fraction(1, 2)
    assert Fraction(selected, len(errors)) == Fraction(3, 4)
    # At x=1 a 1-sub-Gaussian fixed-span tail can no longer be used for the selected span.
    assert fixed / len(errors) < math.exp(-.5) < selected / len(errors)


def test_referee_single_passing_candidate_and_rejected_true_route(mquake):
    first = {"P": edit_probe("Bridge", -5.)}
    second = {"P": edit_probe("Target", -7.)}
    assert paired_route(mquake, first, second)["accepted"]
    second["P"] = edit_probe("Target", 100., min_margin=.25)
    assert not paired_route(mquake, first, second)["accepted"]


def test_referee_bf16_forward_error_is_distinct_from_merge_error():
    before = tensor([[1., 1. + 2.**-7]])
    after = tensor([[1., 1. + 2.**-6]])
    h = tensor([1., 1.])
    assert all(torch.equal(w, w.bfloat16().double()) for w in (before, after))
    exact = float(((after - before) @ h).item())
    # Perform both native forward calls independently of the real matrix difference.
    outputs = [float(F.linear(h.bfloat16(), w.bfloat16()).item()) for w in (before, after)]
    actual = outputs[1] - outputs[0]
    assert exact == 2.**-7 and actual == 2.**-6
    cost = op(after - before) * float(h.norm())
    assert actual > cost
    le(actual, cost + abs(actual - exact))


@pytest.mark.parametrize("exponent", [-20, 0, 12])
def test_referee_bf16_spacing_at_binade_boundary(exponent):
    edge = 2.**exponent
    below = edge * 2.**-8
    above = edge * 2.**-7
    neighbors = tensor([edge - below, edge, edge + above])
    assert torch.equal(neighbors.bfloat16().double(), neighbors)
    for step in (-below, above):
        midpoint = edge + step / 2
        stored = float(tensor(midpoint).bfloat16())
        assert stored == edge and abs(stored - midpoint) == abs(step) / 2


def test_referee_bf16_subnormal_and_overflow_require_cast_hypothesis():
    # Exact reference spacing for BF16's gradual underflow regime.
    spacing = 2.**-133
    halfway = spacing / 2
    assert halfway == spacing - halfway
    assert abs(spacing - 0.) > halfway  # A flush of an exact subnormal can exceed half spacing.
    assert torch.isinf(tensor(2.**128).bfloat16())


@pytest.mark.parametrize("favorite", [0, 1, 2])
def test_referee_fixed_tie_priority_gives_exact_greedy_condition(favorite):
    for scores in product((0, 1), repeat=3):
        wins = all(scores[favorite] > scores[r] if r < favorite else scores[favorite] >= scores[r]
                   for r in range(len(scores)) if r != favorite)
        assert wins == (int(tensor(scores).argmax()) == favorite)


def test_referee_centering_over_writes_cannot_replace_vocabulary_centering():
    shifts = tensor([[1., 1.], [-1., -1.]])
    assert torch.equal(shifts.mean(0), torch.zeros(2, dtype=DTYPE))
    assert float(shifts.square().sum(1).mean()) == 2
    assert torch.count_nonzero(shifts - shifts.mean(1, keepdim=True)) == 0
    assert softmax_kl(torch.zeros_like(shifts), shifts).abs().max() < TOL


@pytest.mark.parametrize("seed,reentries", [(42, 0), (123, 1), (777, 0)])
def test_referee_recursive_archive_counts_reentry_separately_from_joint_exact(seed, reentries):
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "results" / f"rem_sleep_3hop_smollm2-1.7b_thm5_s{seed}.json"
    arm = json.loads(path.read_text())["arms"]["rem_sleep_wonm"]
    parents = {row["q1"]: row for row in arm["sleep2_event"]["rem_audit"]["probe_rows"]}
    leaves = arm["sleep3_event"]["rem_audit"]["probe_rows"]
    assert len(leaves) == len({row["q1"] for row in leaves}) == 105
    restarted = []
    for row in leaves:
        parent = parents.get(row["q1"])
        parent_passed = bool(parent and parent["accepted"])
        assert parent_passed == row["parent_accepted"]
        assert row["joint_exact"] == (row["c_exact"] and row["d_exact"])
        if row["accepted"] and not parent_passed:
            restarted.append(row)
    assert len(restarted) == reentries
    assert all(row["kind"] == "hard_city" and not row["joint_exact"] for row in restarted)


def test_referee_restarting_a_stopped_chain_needs_its_own_hazard():
    # Two equally likely origins. One first probe is rejected, one correctly passes.
    parent = [False, True]
    bad_leaf = [True, False]
    stopped_mass = sum(p and b for p, b in zip(parent, bad_leaf)) / 2
    assert stopped_mass == 0  # Valid zero hazard along uninterrupted paths.
    restart_hazard = sum(bad_leaf) / 2
    assert restart_hazard == 1 - (1 - 0) * (1 - .5) == .5


def test_referee_content_confidence_does_not_certify_a_terminator():
    content = tensor([.999, .001])
    stop = tensor([.10, .90])  # EOS is the first token in this distribution.
    content_entropy = -(content * content.log()).sum().item()
    assert math.exp(-content_entropy) > .99
    assert float(content[0] * stop[0]) < .1 < math.exp(-content_entropy)
    assert stop.argmax().item() != 0


@pytest.mark.parametrize("true_text,rivals,failure", [
    ("", [], True), ("leaf", [], False), ("leaf", [("", 0.)], False),
    ("leaf", [("other", 1.)], False), ("leaf", [("other", .1)], True),
])
def test_referee_routing_with_empty_or_deterministic_competition(true_text, rivals, failure):
    # Tuple ordering matches the entropy router with log probability and margin tied.
    rows = [(true_text, .5)] + rivals
    keys = [(not bool(text), entropy, -0., -3., i) for i, (text, entropy) in enumerate(rows)]
    error = not true_text or min(keys)[-1] != 0
    outrank = sum(bool(text) and keys[i] < keys[0] for i, (text, _) in enumerate(rows) if i)
    unavailable = int(not true_text)
    bound = unavailable + (1 - unavailable) * min(1, outrank)
    assert error == failure == bool(bound)


def test_referee_overlapping_aliases_change_erased_chance():
    aliases = [{"A", "Shared"}, {"B", "Shared"}, {"C"}, {"D"}]
    guesses = ["Shared"] * len(aliases)
    hits = sum(guess in group for guess, group in zip(guesses, aliases))
    assert Fraction(hits, len(aliases)) == Fraction(2, 4) > Fraction(1, 4)


def test_referee_tied_covariance_eigenspaces_can_have_different_coverage():
    sigma = torch.eye(2, dtype=DTYPE)
    protect = torch.diag(tensor([0., 1.]))
    responses = []
    for q in (torch.diag(tensor([1., 0.])), torch.diag(tensor([0., 1.]))):
        assert torch.equal(sigma @ q, q)
        responses.append(op(protect @ q))
        tail = sigma - q
        le(sq(protect), op(protect @ q)**2 * q.trace().item() + tail.trace().item())
    assert responses == [0., 1.]
    assert sq(protect @ torch.zeros_like(sigma)) == 0


def test_referee_fano_completion_only_randomizes_invalid_answers():
    keys = ["A", "A", "B", "B"]
    guesses = ["A", "B", None, None]
    hit = Fraction(sum(j == g for j, g in zip(keys, guesses)), len(keys))
    valid = Fraction(sum(g is not None for g in guesses), len(keys))
    completed_hits = [int(j == (draw if g is None else g))
                      for j, g in zip(keys, guesses) for draw in ("A", "B")]
    assert Fraction(sum(completed_hits), len(completed_hits)) == hit + (1 - valid) / 2


def test_referee_length_cap_and_forced_token_have_no_extra_rival():
    before = tensor([[2., 2.], [4., 1.], [1., 5.]])
    after = tensor([[-2., 9.], [2., 1.], [8., 0.]])
    # First token is forced. The second position is the last one inside the cap.
    allowed = [[0], [0, 1], [0, 1]]
    def decode(logits, cap):
        return [max(ids, key=lambda i: float(row[i])) for row, ids in zip(logits[:cap], allowed)]
    assert decode(before, 2) == decode(after, 2) == [0, 0]
    assert decode(before, 3) != decode(after, 3)
    assert after[1, 0] - after[1, 1] == 1


def test_theorem8_measured_gap_uncertainty_on_a_fixed_bank():
    # All values are exactly representable. Opposing endpoint errors attain 2b.
    measured = (1.0, 0.75, -0.5)
    b = 0.125
    measured_gap = measured[0] - max(map(abs, measured[1:]))
    possible = []
    for offsets in product((-b, 0., b), repeat=len(measured)):
        ideal = [x + e for x, e in zip(measured, offsets)]
        possible.append(ideal[0] - max(map(abs, ideal[1:])))
    assert min(possible) == measured_gap - 2*b == 0
    # Absolute rival lift is a sufficient envelope. The deployed rank clips below zero.
    assert 0.5 - abs(-1.) < 0 and max(0., 0.5) > max(0., -1.)


def edited_hop_observations(module, archive, dataset):
    """Yield one edited-hop observation per origin on the recorded bridge history."""
    assert archive["complete"] and archive["bundle_seal"] == dataset["seal_sha256"]
    cfg = module.Protocol(**archive["protocol"])

    def passing(row):
        return (row["mean_entropy"] <= cfg.entropy and row["min_margin"] >= cfg.margin
                and row["mean_logp"] >= cfg.logp)

    for block in dataset["blocks"]:
        block_id = block["block_id"].removeprefix("block_")
        if block_id not in archive["blocks"]:
            continue
        arm = archive["blocks"][block_id]["rem_sleep_wonm"]
        edits = {e["subject"]: e for e in block["sealed_eval"]["edits"]}
        hits = {o["origin"]: o["both"] for o in arm["score"]["origins"]}
        vocab = block["public_input"]["relation_vocabulary"]
        subjects = set()
        for row in arm["telemetry"]["router"]:
            subject = row["subject"]
            assert subject not in subjects
            subjects.add(subject)
            first_id = row["first_winner"]
            bridge = row["first"][first_id]["text"] if first_id else "unknown"
            banks = iter(((subject, row["first"]), (bridge, row["second"])))

            def generated(questions):
                prompt_subject, bank = next(banks)
                assert questions == [vocab[k]["probe_template"].format(s=prompt_subject)
                                     for k in sorted(vocab)]
                for v in bank.values():
                    if module.answer(v):
                        assert 0 < v["tokens"] == len(v["raw_suffix_ids"]) - 1
                        assert math.isfinite(v["mean_logp_base"]) and v["mean_logp_base"] <= 0
                        assert v["delta_logp_wake"] == v["mean_logp_wake"] - v["mean_logp_base"]
                    else:
                        assert v["delta_logp_wake"] is None
                return [bank[k] for k in sorted(vocab)]

            _, [replay] = module.route([subject], vocab, generated, cfg, contrastive=True)
            for field in ("accepted", "first_winner", "second_winner",
                          "first_echo_exclusions", "second_echo_exclusions"):
                assert replay[field] == row[field]
            if subject not in edits:
                continue

            e = edits[subject]
            origin = e["origin_id"]
            obs = dict(origin=origin, accepted=row["accepted"], both=hits[origin])
            hop = e["edited_hop"]
            if hop and (not first_id or not module.hit(row["first"][first_id], e["hop1_aliases"])):
                yield dict(obs, status="unobserved_history")
                continue
            key = ("first", "second")[hop]
            intended = e["relation_pair"][hop]
            aliases = e["new_answer_aliases"] if hop else e["hop1_aliases"]
            live = {k: v for k, v in row[key].items() if module.answer(v)
                    and k not in replay[key + "_echo_exclusions"]
                    and all(math.isfinite(v[f]) for f in ("min_margin", "mean_entropy", "mean_logp"))}
            candidates = {k: v for k, v in live.items() if passing(v)}
            rivals = {k: v for k, v in candidates.items() if k != intended}
            wrong = {k: v for k, v in rivals.items() if not module.hit(v, aliases)}
            # A base-greedy content certificate and a descriptive low-lift cutoff.
            supported = {k: v for k, v in wrong.items() if abs(v["delta_logp_wake"]) <= .10
                         and v["tokens"] * v["mean_logp_base"] > -math.log(2)}
            base_floors = []
            for v in supported.values():
                log_p = v["tokens"] * v["mean_logp_base"]
                base_floors.append(log_p - math.log(-math.expm1(log_p)) if log_p < 0 else math.inf)
            margin_id = min(candidates, key=lambda k: (-candidates[k]["min_margin"],
                            candidates[k]["mean_entropy"], k), default=None)
            wake_id = replay[key + "_winner"]
            good = intended in candidates and module.hit(candidates[intended], aliases)
            obs.update(
                margin_hit=good and margin_id == intended, wake_hit=good and wake_id == intended,
                margin_wrong=margin_id in wrong, margin_supported=margin_id in supported,
                wrong_margin=max((v["min_margin"] for v in wrong.values()), default=None),
                supported_margin=max((v["min_margin"] for v in supported.values()), default=None),
                base_margin_floor=max(base_floors, default=None),
                has_rival=bool(rivals),
                epsilon=max((abs(v["delta_logp_wake"]) for v in rivals.values()), default=0.),
            )
            if not good:
                correct_span = intended in live and module.hit(live[intended], aliases)
                status = "failed_gate" if correct_span else "missing_correct_span"
                yield dict(obs, status=status)
                continue
            delta = candidates[intended]["delta_logp_wake"]
            gap = delta - obs["epsilon"]
            if gap > 0:
                assert obs["wake_hit"]
            yield dict(obs, status="positive" if gap > 0 else "nonpositive", delta=delta, gap=gap)
        assert edits.keys() <= subjects and len(subjects) == 2 * len(edits)


def read_edited_hop_archive(module, filename):
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    archive = json.loads((root / "results" / filename).read_text())
    dataset = json.loads((root / "data/mquake_blocks_v1.json").read_text())
    rows = list(edited_hop_observations(module, archive, dataset))
    assert len({r["origin"] for r in rows}) == len(rows) == 12 * len(archive["blocks"])
    return rows


def test_theorem8_eight_block_wake_delta_certificate(mquake):
    from collections import Counter

    rows = read_edited_hop_archive(mquake, "mquake_smollm2_1p7b_8blocks_v11.json")
    assert Counter(r["status"] for r in rows) == dict(unobserved_history=17, missing_correct_span=10,
                                                       failed_gate=10, positive=35, nonpositive=24)
    positive = [r for r in rows if r["status"] == "positive"]
    assert sum(r["has_rival"] for r in positive) == 19
    assert Counter((r["accepted"], r["both"]) for r in positive) == {
        (True, True): 31, (True, False): 2, (False, False): 2,
    }


@pytest.mark.parametrize("stale_margin", [3., 6., 12., 24.])
def test_corollary81_strict_lift_beats_arbitrary_passing_confidence(mquake, stale_margin):
    p = 1 / (1 + math.exp(-stale_margin))
    target = edit_probe("Edited", math.log(2))
    rival = edit_probe("Rival", 0., probability=p)
    bank = {"P1": target, "P2": rival}
    connector = {"P1": edit_probe("Connector", 0.), "P2": edit_probe("unknown", 0.)}
    assert rival["min_margin"] > target["min_margin"]
    assert paired_route(mquake, bank, connector)["first_winner"] == "P1"
    # Keep Wake confidence fixed. Equal positive lifts expose the entropy tie-break.
    rival["delta_logp_wake"] = target["delta_logp_wake"]
    assert paired_route(mquake, bank, connector)["first_winner"] == "P2"


def test_corollary81_fixed_logit_shift_and_unidentified_base_margin():
    x = tensor([0., 2., 5., 15., 30.])
    d = F.logsigmoid(x + 1) - F.logsigmoid(x)
    assert torch.all(d[:-1] > d[1:]) and 0 < d[-1] < 1e-12
    p = .8
    margins = []
    for probs in ([p, 1-p, 0.], [p, (1-p)/2, (1-p)/2]):
        margins.append(math.log(probs[0] / max(probs[1:])))
    assert margins[1] - margins[0] == pytest.approx(math.log(2))
    path = [.8, .7]
    product_prob = math.prod(path)
    assert product_prob > .5
    assert min(math.log(v / (1-v)) for v in path) >= math.log(product_prob / (1-product_prob))


@pytest.mark.parametrize("model,expected", [
    ("smollm2_1p7b", (11, 9, 8, 0, 0, 9, 8)),
    ("qwen3_4b", (9, 6, 4, 5, 3, 3, 4)),
])
def test_corollary81_dev_edited_hop_banks(mquake, model, expected):
    rows = read_edited_hop_archive(mquake, f"mquake_{model}_dev_v11.json")
    assert len(rows) == 12
    observed = [r for r in rows if "epsilon" in r]
    assert all(r["accepted"] and r["both"] for r in observed if r["status"] == "positive")
    assert (len(observed), sum("delta" in r for r in observed),
            sum(r["status"] == "positive" for r in observed),
            *(sum(r[k] for r in observed) for k in
              ("margin_wrong", "margin_supported", "margin_hit", "wake_hit"))) == expected


def test_corollary81_shared_dev_origins_do_not_order_rival_margins(mquake):
    families = [{r["origin"]: r for r in read_edited_hop_archive(mquake, f"mquake_{model}_dev_v11.json")}
                for model in ("smollm2_1p7b", "qwen3_4b")]
    smol, qwen = families
    assert smol.keys() == qwen.keys()
    pairs = [(smol[i].get("supported_margin"), qwen[i].get("supported_margin")) for i in smol]
    assert sorted((a, b) for a, b in pairs if a is not None and b is not None) == [
        (3.875, 3.75), (4.25, 4.5),
    ]


@pytest.mark.parametrize("family,extrema,retention", [
    ("smollm2_1_7b", [(5.625, 1.75), (4.375, 2.875)], [(4, 2), (3, 2), (7, 2), (7, 5)]),
    ("qwen3_4b", [(9., 7.25), (9.5, 4.875)], [(2, 1), (4, 4), (6, 5), (5, 2)]),
])
def test_theorem9_dual_family_handoff_and_endpoint_calibration(family, extrema, retention):
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    archive = json.loads((root / "results" / f"cross_epoch_donor_{family}_pilot_v12.json").read_text())
    world = archive["worlds"]["0"]
    for index, (name, key) in enumerate((("intact_rem", "original"), ("donor_swap_rem", "donor"))):
        arm = world["arms"][name]
        phase = arm["phases"]["2"]
        assert phase["boundary"]["input_sha256"] == world["epoch1"][key]["native_sha256"]
        assert world["epoch1"][key]["wake_slots_after"] == 0
        assigned = world["keys"][key]
        rows = {r["origin"]: r["hop1"] for r in phase["probe_rows"]}
        linked = [rows[i]["min_margin"] for i in assigned]
        decoys = [rows[i]["min_margin"] for i in world["keys"]["decoys"]]
        assert len(linked) == len(decoys) == 12
        assert all(rows[i]["text"] == v and rows[i]["stop_reason"] in ("eos", "newline")
                   for i, v in assigned.items())
        assert (min(linked), max(decoys)) == extrema[index]
        assert sum((x > y) + .5 * (x == y) for x in linked for y in decoys) == 144
        assert [arm["phases"][c]["atomic_writes"] for c in ("3", "4", "5")] == [250] * 3
        for j, form in enumerate(("direct", "paraphrase")):
            before, after = [{i for i, v in arm["scores"][c]["forms"][form]["rows"].items()
                              if v.get(key + "_hit")} for c in ("2", "5")]
            initial, survivors = retention[2 * index + j]
            assert (len(before), len(after & before), len(after)) == (initial, survivors, survivors)
            for c in ("2", "5"):
                erased = world["arms"]["erased_base_rem"]["scores"][c]["forms"][form]["rows"]
                assert all(not (erased[i]["valid_endpoint"] or erased[i]["original_hit"]
                                or erased[i]["donor_hit"]) for i in assigned)


def test_theorem7_membership_auc_can_be_perfect_with_zero_key_information():
    # X gives the subject. W records which of four subjects are linked,
    # independent of a uniform permutation assigning endpoints to the linked pair.
    keys = [(0, 1), (1, 0)]
    scores = [1., 1., 0., 0.]
    assert all(x > y for x in scores[:2] for y in scores[2:])
    for subject in (0, 1):
        conditional = [sum(key[subject] == j for key in keys) / len(keys) for j in (0, 1)]
        assert conditional == [.5, .5]
        assert sum(p * math.log(p / .5) for p in conditional) == 0


def test_mquake_foil_loss_denominators_from_raw_answers(mquake):
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    archive = json.loads((root / "results/mquake_smollm2_1p7b_8blocks_v11.json").read_text())
    dataset = json.loads((root / "data/mquake_blocks_v1.json").read_text())
    expected = {"base": (0, 0), "wake_only": (3, 82), "matched_nrem": (3, 82),
                "rem_sleep_wonm": (2, 77), "replay_lora": (4, 84), "memit_port": (6, 91),
                "iterative_self_edit": (3, 87)}
    assert set(expected) == set(archive["aggregate"])
    for arm, (lost, changed_wrong) in expected.items():
        before_counts, lost_counts, changed_counts = [], [], []
        for b in dataset["blocks"][1:]:
            arms = archive["blocks"][b["block_id"].removeprefix("block_")]
            for f, score in zip(b["sealed_eval"]["foils"], arms[arm]["score"]["foils"], strict=True):
                q = f["eval_questions"]
                base = [arms["base"]["generations"][s] for s in q]
                post = [arms[arm]["generations"][s] for s in q]
                before, after = [[mquake.hit(v, f["orig_answer_aliases"]) for v in rows]
                                 for rows in (base, post)]
                losses = [x and not y for x, y in zip(before, after, strict=True)]
                false = [mquake.answer(x) != mquake.answer(y) and not ok
                         for x, y, ok in zip(base, post, after, strict=True)]
                assert [before, after, losses, false] == [score[k] for k in
                                                         ("before", "after", "lost_correct", "false_change")]
                before_counts.append(sum(before))
                lost_counts.append(sum(losses))
                changed_counts.append(any(false))
        assert (before_counts.count(0), before_counts.count(1), before_counts.count(2)) == (87, 9, 0)
        assert sum(n > 0 for n in lost_counts) == sum(lost_counts) == lost
        assert sum(changed_counts) == changed_wrong
        totals = archive["aggregate"][arm]
        assert (totals["foil_lost_correct_rate"], totals["foil_conditional_loss"],
                totals["foil_false_change_rate"]) == (lost / 96, lost / 9, changed_wrong / 96)


def test_proposition1_integer_bernoulli_certificate_at_fractional_boundaries():
    # Enumerate both budget tests using rational arithmetic, including a vacuous
    # certificate and a recall-limited window that meets the threshold exactly.
    cost, loss = Fraction(2, 5), Fraction(1, 4)
    for budget in (0, Fraction(3, 10), cost, 1, 2):
        for tolerance in (0, Fraction(1, 8), Fraction(3, 16), Fraction(1, 4)):
            last = min(budget // cost, 1 + (2 * tolerance) // loss)
            admitted = [m for m in range(1, 10)
                        if m * cost <= budget and (m - 1) * loss / 2 <= tolerance]
            assert admitted == list(range(1, last + 1))
            for m in admitted:
                geometric = sum((1 - loss) ** h for h in range(m)) / m
                assert geometric >= 1 - tolerance


def test_theorem7_partial_channel_can_exceed_valid_output_chance_below_forced_choice():
    # Four uniform keys. Reveal the key on one independent draw in eight and
    # otherwise emit an abstention. W is the actual output of this channel.
    k = 4
    joint = torch.zeros((k, k + 1), dtype=DTYPE)
    joint[:, :k].fill_diagonal_(1 / (8 * k))
    joint[:, k] = 7 / (8 * k)
    reference = joint.sum(1, keepdim=True) * joint.sum(0)
    mi = torch.special.xlogy(joint, joint / reference).sum().item()
    p = joint[:, :k].diag().sum().item()
    valid = joint[:, :k].sum().item()
    assert valid / k < p < 1 / k
    assert mi == pytest.approx(valid * math.log(k))
    assert 0 < 2 * (p - valid / k) ** 2 <= mi
    assert p == min(valid, valid / k + math.sqrt(mi / 2))


def test_theorem9_downstream_windows_need_joint_secret_independence():
    # Constant W and X. Every coordinate alone is independent of the key.
    # Two individually fair inputs together reveal it at the terminal step.
    from itertools import product

    worlds = [(j, u, u ^ j) for j, u in product(range(2), repeat=2)]
    for column in (1, 2):
        assert sorted((row[0], row[column]) for row in worlds) == list(product(range(2), repeat=2))
    assert sum((left ^ right) == j for j, left, right in worlds) == len(worlds)
