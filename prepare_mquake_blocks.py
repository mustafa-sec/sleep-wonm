#!/usr/bin/env python3
"""
Sealed Real-World MQuAKE Block Builder (`prepare_mquake_blocks.py`)
===================================================================

Downloads, SHA-256-pins, filters, audits, and seals real-world multi-hop
factual edit blocks from official MQuAKE-Remastered (`henryzhongsc/MQuAKE-Remastered`,
ICLR 2025, CC-BY-4.0) with optional fallback to official `princeton-nlp/MQuAKE`
(`MQuAKE-CF-3k-v2.json` + `MQuAKE-T.json`).

Outputs `wonm-v2/data/mquake_blocks_v1.json` containing:
  - 1 development calibration block (`dev`, 12 edits = 6 temporal + 6 counterfactual)
  - 8 disjoint connected-component test blocks (`block_0` .. `block_7`,
    12 edits each = 96 sealed real-world multi-hop edits: 48 temporal + 48 counterfactual)
  - Per block:
      * 2 held-out unseen evaluation paraphrases per origin (never exposed in training)
      * 12 type-matched unlinked real-entity foils (shuffled unlabeled into candidate subjects)
      * 12 unrelated real-entity locality questions (100% QID- and alias-disjoint)
  - Strict separation between `public_input` (passed to every comparator arm with exact
    information parity) and `sealed_eval` (accessed ONLY by the post-edit scorer).

Usage:
  python3 wonm-v2/prepare_mquake_blocks.py --self-test
  python3 wonm-v2/prepare_mquake_blocks.py
  python3 wonm-v2/prepare_mquake_blocks.py --check
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import tempfile
from typing import Any, Optional
import urllib.request


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_PATH = SCRIPT_DIR / "data" / "mquake_blocks_v1.json"
DEFAULT_CACHE_DIR = Path("/tmp/wonm_mquake_cache")

# Official pinned upstream artifacts (SHA-256 verified at download time)
REMASTERED_SOURCES: dict[str, dict[str, Any]] = {
    "T": {
        "name": "MQuAKE-Remastered-T",
        "url": "https://huggingface.co/datasets/henryzhongsc/MQuAKE-Remastered/resolve/b54712d4b464d7e2d4edccd4022f95ddbcb719e7/data/T-00000-of-00001.parquet",
        "filename": "MQuAKE-Remastered-T.parquet",
        "sha256": "7ac75092f2241749d520a2f17ee65d00737354ed9931d372cf4c702ba5802e7f",
        "license": "CC-BY-4.0",
    },
    "CF3k": {
        "name": "MQuAKE-Remastered-CF3k",
        "url": "https://huggingface.co/datasets/henryzhongsc/MQuAKE-Remastered/resolve/b54712d4b464d7e2d4edccd4022f95ddbcb719e7/data/CF3k-00000-of-00001.parquet",
        "filename": "MQuAKE-Remastered-CF3k.parquet",
        "sha256": "12c8bc1fe1a5e6b9edc15e2348898a92b4c6b50f6a0693793239af9c0cf9eee0",
        "license": "CC-BY-4.0",
    },
    "CF9k": {
        "name": "MQuAKE-Remastered-CF9k",
        "url": "https://huggingface.co/datasets/henryzhongsc/MQuAKE-Remastered/resolve/b54712d4b464d7e2d4edccd4022f95ddbcb719e7/data/CF9k-00000-of-00001.parquet",
        "filename": "MQuAKE-Remastered-CF9k.parquet",
        "sha256": "74f5cd123b2b6d4117398d543400e9a6d4c730814b0ea42cbfadbbfc8d309534",
        "license": "CC-BY-4.0",
    },
}

PRINCETON_SOURCES: dict[str, dict[str, Any]] = {
    "T": {
        "name": "princeton-nlp/MQuAKE-T",
        "url": "https://raw.githubusercontent.com/princeton-nlp/MQuAKE/fb43dadc2d8cd19d08ce81c63d957b59deb3f3cd/datasets/MQuAKE-T.json",
        "filename": "MQuAKE-T.json",
        "sha256": "58500a1d4aaf9e036c23a1d9dd6be2d73d693e35a695614842f211ea5aff59f2",
        "license": "see upstream dataset terms",
    },
    "CF3k": {
        "name": "princeton-nlp/MQuAKE-CF-3k-v2",
        "url": "https://raw.githubusercontent.com/princeton-nlp/MQuAKE/fb43dadc2d8cd19d08ce81c63d957b59deb3f3cd/datasets/MQuAKE-CF-3k-v2.json",
        "filename": "MQuAKE-CF-3k-v2.json",
        "sha256": "f82091cbb668cef8f2537f79f1768af1840184450b347ff8c344336090ddc71e",
        "license": "see upstream dataset terms",
    },
}

# Canonical 1-hop probe templates for all 37 Wikidata relation PIDs in MQuAKE-Remastered.
# Used strictly for 1-hop blind REM probing; NEVER copied from held-out multi-hop eval questions.
RELATION_PROBE_TEMPLATES: dict[str, tuple[str, str]] = {
    "P6": (
        "head of government",
        "What is the name of the current head of the {s} government?",
    ),
    "P19": ("place of birth", "Which city was {s} born in?"),
    "P20": ("place of death", "Which city did {s} die in?"),
    "P26": ("spouse", "Who is {s} married to?"),
    "P27": ("country of citizenship", "What is the country of citizenship of {s}?"),
    "P30": ("continent", "Which continent is {s} located in?"),
    "P35": ("head of state", "What is the name of the current head of state in {s}?"),
    "P36": ("capital", "What is the capital of {s}?"),
    "P37": ("official language", "What is the official language of {s}?"),
    "P40": ("child", "Who is the child of {s}?"),
    "P50": ("author", "Who is the author of {s}?"),
    "P69": ("alma mater", "Which university was {s} educated at?"),
    "P106": ("occupation", "What is the occupation of {s}?"),
    "P108": ("employer", "Who is the employer of {s}?"),
    "P112": ("founder", "Who founded {s}?"),
    "P136": ("genre", "What genre is {s} associated with?"),
    "P140": ("religion", "Which religion is {s} affiliated with?"),
    "P159": (
        "headquarters location",
        "Which city is the headquarters of {s} located in?",
    ),
    "P169": ("chief executive officer", "Who is the chief executive officer of {s}?"),
    "P170": ("creator", "Who created {s}?"),
    "P175": ("performer", "Who performed {s}?"),
    "P176": ("manufacturer", "Which company manufactures {s}?"),
    "P178": ("developer", "Who is the developer of {s}?"),
    "P286": ("head coach", "Who is the head coach of {s}?"),
    "P364": ("original language", "What is the original language of {s}?"),
    "P407": ("language of work", "Which language was {s} written in?"),
    "P413": ("position played", "What position does {s} play?"),
    "P449": ("original broadcaster", "Who is the original broadcaster of {s}?"),
    "P488": ("chairperson", "Who is the chairperson of {s}?"),
    "P495": ("country of origin", "Which country did {s} originate from?"),
    "P641": ("sport", "Which sport is {s} associated with?"),
    "P740": ("location of formation", "Where was {s} founded?"),
    "P800": ("notable work", "What notable work is {s} known for?"),
    "P937": ("work location", "Which city did {s} work in?"),
    "P1037": ("director", "Who is the director of {s}?"),
    "P1308": ("officeholder", "Who is the officeholder of {s}?"),
    "P1412": ("language spoken", "What language does {s} speak?"),
}

# Known anomalous/corrupted MQuAKE-T entity edits excluded prior to model use and logged in attrition.
KNOWN_ANOMALOUS_REWRITES: frozenset[tuple[str, str, str]] = frozenset(
    {
        (
            "annapurna pictures",
            "P159",
            "vietnam",
        ),  # country erroneously recorded as city HQ
        ("fc bayern munich", "P159", "sabener strasse"),  # street name instead of city
        ("google", "P159", "googleplex"),  # building name instead of city
        (
            "paul farmer",
            "P108",
            "harvard medical school",
        ),  # overlapping institutional alias
    }
)


def _strip_accents_ascii(text: str) -> str:
    import unicodedata

    nfkd = unicodedata.normalize("NFKD", str(text))
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def normalize_entity(text: Any) -> str:
    """Case-, punctuation-, article-, and diacritic-normalized string for strict matching."""
    s = _strip_accents_ascii(str(text or "")).casefold()
    s = re.sub(r"[\W_]+", " ", s).strip()
    s = re.sub(r"^(?:the|a|an)\s+", "", s).strip()
    return s


def sanitize_aliases(canonical: str, raw_aliases: Optional[list[Any]]) -> list[str]:
    """
    Keep canonical answer first, followed by clean deduplicated aliases.
    Drops emoji-only/symbol-only strings, single-character noise tokens, and
    excessively long strings (> 80 chars) that cause spurious matches.
    """
    seen: set[str] = set()
    out: list[str] = []
    for item in [canonical, *(raw_aliases or [])]:
        s = str(item or "").strip()
        if not s or len(s) > 80:
            continue
        norm = normalize_entity(s)
        if not norm:
            continue
        if len(norm) < 2 and norm != normalize_entity(canonical):
            continue
        if norm not in seen:
            seen.add(norm)
            out.append(s)
    return out


def generic_rem_dream_templates(
    subject_a: str, rel1_label: str, rel2_label: str
) -> list[str]:
    """
    Generic, relation-label-only REM dream templates that NEVER use or inspect
    sealed MQuAKE evaluation questions.
    """
    return [
        f"State the {rel2_label} of the {rel1_label} of {subject_a}.",
        f"Name the {rel2_label} linked to the {rel1_label} of {subject_a}.",
        f"Report the {rel2_label} for the {rel1_label} of {subject_a}.",
    ]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, delete=False, encoding="utf-8"
    ) as tmp:
        tmp_path = Path(tmp.name)
        try:
            json.dump(payload, tmp, indent=2, ensure_ascii=False, allow_nan=False)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _download_pinned(spec: dict[str, Any], cache_dir: Path) -> tuple[bytes, str]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_path = cache_dir / spec["filename"]
    if local_path.is_file():
        raw = local_path.read_bytes()
        sha = _sha256_bytes(raw)
        if spec.get("sha256") is None or sha == spec["sha256"]:
            return raw, sha
    req = urllib.request.Request(
        spec["url"], headers={"User-Agent": "wonm-v2-mquake-prep/1.0"}
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} downloading {spec['url']}")
        raw = resp.read()
    sha = _sha256_bytes(raw)
    if spec.get("sha256") is not None and sha != spec["sha256"]:
        raise ValueError(
            f"SHA-256 mismatch for {spec['name']}: expected {spec['sha256']}, got {sha}"
        )
    local_path.write_bytes(raw)
    return raw, sha


def _load_remastered_split(
    split_key: str, cache_dir: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import pyarrow.parquet as pq  # type: ignore

    spec = REMASTERED_SOURCES[split_key]
    raw, sha = _download_pinned(spec, cache_dir)
    rows = pq.read_table(io.BytesIO(raw)).to_pylist()
    meta = {
        "name": spec["name"],
        "url": spec["url"],
        "license": spec["license"],
        "bytes": len(raw),
        "sha256": sha,
        "raw_row_count": len(rows),
    }
    return rows, meta


def _normalize_princeton_row(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize a princeton-nlp/MQuAKE JSON row to match MQuAKE-Remastered column names."""
    orig = raw.get("orig") or {}
    rws = []
    for rw in raw.get("requested_rewrite") or []:
        t_new = rw.get("target_new") or {}
        t_true = rw.get("target_true") or {}
        rws.append(
            {
                "prompt": rw.get("prompt", ""),
                "question": rw.get("question", ""),
                "relation_id": rw.get("relation_id", ""),
                "subject": rw.get("subject", ""),
                "target_new_id": t_new.get("id", ""),
                "target_new_str": t_new.get("str", ""),
                "target_true_id": t_true.get("id", ""),
                "target_true_str": t_true.get("str", ""),
            }
        )
    return {
        "case_id": raw.get("case_id"),
        "questions": raw.get("questions") or [],
        "answer": raw.get("answer", ""),
        "answer_alias": raw.get("answer_alias") or [],
        "new_answer": raw.get("new_answer", ""),
        "new_answer_alias": raw.get("new_answer_alias") or [],
        "single_hops": raw.get("single_hops") or [],
        "new_single_hops": raw.get("new_single_hops") or [],
        "requested_rewrite": rws,
        "orig_triples": orig.get("triples") or [],
        "orig_triples_labeled": orig.get("triples_labeled") or [],
        "new_triples": orig.get("new_triples") or [],
        "new_triples_labeled": orig.get("new_triples_labeled") or [],
        "edit_triples": orig.get("edit_triples") or [],
    }


def _load_princeton_split(
    split_key: str, cache_dir: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    spec = PRINCETON_SOURCES[split_key]
    raw, sha = _download_pinned(spec, cache_dir)
    parsed = json.loads(raw.decode("utf-8"))
    rows = [_normalize_princeton_row(r) for r in parsed]
    meta = {
        "name": spec["name"],
        "url": spec["url"],
        "license": spec["license"],
        "bytes": len(raw),
        "sha256": sha,
        "raw_row_count": len(rows),
    }
    return rows, meta


def _relation_info(pid: str, fallback_label: str = "") -> dict[str, str]:
    if pid in RELATION_PROBE_TEMPLATES:
        lbl, tmpl = RELATION_PROBE_TEMPLATES[pid]
        return {"relation_id": pid, "label": lbl, "probe_template": tmpl}
    clean_lbl = str(fallback_label or pid).strip()
    return {
        "relation_id": pid,
        "label": clean_lbl,
        "probe_template": f"What is the {clean_lbl} of {{s}}?",
    }


def _filter_2hop_candidates(
    rows: list[dict[str, Any]],
    *,
    source_name: str,
    stratum: str,
    rejected_ids: Optional[dict[str, list[int]]] = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """
    Strictly filter MQuAKE rows to clean, verified 2-hop single-edit chains and
    record exact per-reason attrition counts before any model use.
    """
    attr = Counter()
    kept: list[dict[str, Any]] = []
    seen_case_keys: set[tuple[str, str, str, str]] = set()

    def reject(row, reason):
        attr[reason] += 1
        if rejected_ids is not None:
            rejected_ids.setdefault(reason, []).append(row["case_id"])

    for r in rows:
        sh = r.get("single_hops") or []
        nsh = r.get("new_single_hops") or []
        ot = r.get("orig_triples") or []
        nt = r.get("new_triples") or []
        otl = r.get("orig_triples_labeled") or []
        ntl = r.get("new_triples_labeled") or []
        rws = r.get("requested_rewrite") or []
        qs = r.get("questions") or []

        if (
            len(sh) != 2
            or len(nsh) != 2
            or len(ot) != 2
            or len(nt) != 2
            or len(otl) != 2
            or len(ntl) != 2
        ):
            reject(r, "not_2hop")
            continue
        if len(rws) != 1:
            reject(r, "multi_edit_gt1")
            continue

        # Select 2 distinct held-out unseen paraphrases
        distinct_qs: list[str] = []
        seen_q_norms: set[str] = set()
        for q in qs:
            q_s = str(q or "").strip()
            qn = normalize_entity(q_s)
            if q_s and qn and qn not in seen_q_norms:
                seen_q_norms.add(qn)
                distinct_qs.append(q_s)
            if len(distinct_qs) == 2:
                break
        if len(distinct_qs) < 2:
            reject(r, "insufficient_paraphrases")
            continue

        # Chain continuity: hop0.obj == hop1.subj in both original and edited graphs
        if ot[0][2] != ot[1][0] or nt[0][2] != nt[1][0]:
            reject(r, "broken_chain_continuity")
            continue

        subj_a = str(ntl[0][0] or "").strip()
        bridge_old = str(otl[0][2] or "").strip()
        bridge_new = str(ntl[0][2] or "").strip()
        ans_old = str(r.get("answer") or "").strip()
        ans_new = str(r.get("new_answer") or "").strip()
        r1_pid = str(nt[0][1] or "").strip()
        r2_pid = str(nt[1][1] or "").strip()
        if not (
            subj_a
            and bridge_old
            and bridge_new
            and ans_old
            and ans_new
            and r1_pid
            and r2_pid
        ):
            reject(r, "empty_or_invalid_text")
            continue
        if any(len(x) > 80 for x in (subj_a, bridge_old, bridge_new, ans_old, ans_new)):
            reject(r, "empty_or_invalid_text")
            continue
        if any(
            "<think" in x.lower()
            for x in (subj_a, bridge_old, bridge_new, ans_old, ans_new, *distinct_qs)
        ):
            reject(r, "empty_or_invalid_text")
            continue

        old_aliases = sanitize_aliases(ans_old, r.get("answer_alias"))
        new_aliases = sanitize_aliases(ans_new, r.get("new_answer_alias"))
        old_norm_set = {normalize_entity(a) for a in old_aliases}
        new_norm_set = {normalize_entity(a) for a in new_aliases}
        if not old_norm_set or not new_norm_set or (old_norm_set & new_norm_set):
            reject(r, "unchanged_or_alias_overlap_answer")
            continue

        # Verify labeled triple endpoints match recorded old/new answers
        if normalize_entity(otl[1][2]) != normalize_entity(ans_old) or normalize_entity(
            ntl[1][2]
        ) != normalize_entity(ans_new):
            reject(r, "triple_answer_mismatch")
            continue

        rw = rws[0]
        rw_subj = str(rw.get("subject") or "").strip()
        rw_rel = str(rw.get("relation_id") or "").strip()
        rw_true = str(rw.get("target_true_str") or "").strip()
        rw_new = str(rw.get("target_new_str") or "").strip()
        if normalize_entity(rw_true) == normalize_entity(
            rw_new
        ) or not normalize_entity(rw_new):
            reject(r, "noop_rewrite")
            continue

        # Identify which hop was rewritten (0 = hop-1 A->B_new, 1 = hop-2 B->C_new)
        hop0_changed = ot[0] != nt[0]
        hop1_changed = ot[1] != nt[1]
        if (
            hop0_changed
            and normalize_entity(rw_subj) == normalize_entity(subj_a)
            and rw_rel == r1_pid
        ):
            edited_hop = 0
            if normalize_entity(rw_new) != normalize_entity(bridge_new):
                reject(r, "rewrite_hop_mismatch")
                continue
        elif (
            hop1_changed
            and not hop0_changed
            and normalize_entity(rw_subj) == normalize_entity(bridge_new)
            and rw_rel == r2_pid
        ):
            edited_hop = 1
            if normalize_entity(rw_new) != normalize_entity(ans_new):
                reject(r, "rewrite_hop_mismatch")
                continue
        else:
            reject(r, "rewrite_hop_mismatch")
            continue

        if (
            ot[0][0] != nt[0][0]
            or [t[1] for t in ot] != [t[1] for t in nt]
            or nt[edited_hop][2] != rw.get("target_new_id")
            or ot[edited_hop][2] != rw.get("target_true_id")
            or normalize_entity(rw_true) != normalize_entity(otl[edited_hop][2])
            or r.get("edit_triples") != [nt[edited_hop]]
            or any(
                normalize_entity(h.get("answer")) != normalize_entity(t[2])
                for hops, triples in [(sh, otl), (nsh, ntl)]
                for h, t in zip(hops, triples)
            )
        ):
            reject(r, "inconsistent_atomic_endpoints")
            continue
        # Filter known anomalous edits and degenerate entity self-loops
        if (
            normalize_entity(rw_subj),
            rw_rel,
            normalize_entity(rw_new),
        ) in KNOWN_ANOMALOUS_REWRITES:
            reject(r, "ambiguous_or_anomalous_edit")
            continue
        if (
            len(
                {
                    normalize_entity(subj_a),
                    normalize_entity(bridge_new),
                    normalize_entity(ans_new),
                }
            )
            < 3
        ):
            reject(r, "ambiguous_or_anomalous_edit")
            continue

        # Ensure generic REM templates never collide with sealed held-out paraphrases
        r1_info = _relation_info(r1_pid, str(ntl[0][1]))
        r2_info = _relation_info(r2_pid, str(ntl[1][1]))
        rem_tmpls_norm = {
            normalize_entity(t)
            for t in generic_rem_dream_templates(
                subj_a, r1_info["label"], r2_info["label"]
            )
        }
        if any(normalize_entity(q) in rem_tmpls_norm for q in distinct_qs):
            reject(r, "rem_template_eval_collision")
            continue

        # Require clean 1-hop questions for both hops in new_single_hops
        q_h1 = str(nsh[0].get("question") or "").strip()
        q_h2 = str(nsh[1].get("question") or "").strip()
        if not q_h1 or not q_h2:
            reject(r, "empty_or_invalid_text")
            continue
        # Ensure 1-hop questions differ from sealed 2-hop eval questions
        if (
            normalize_entity(q_h1) in seen_q_norms
            or normalize_entity(q_h2) in seen_q_norms
        ):
            reject(r, "one_hop_eval_collision")
            continue

        dedup_key = (
            normalize_entity(subj_a),
            r1_pid,
            r2_pid,
            normalize_entity(ans_new),
        )
        if dedup_key in seen_case_keys:
            reject(r, "duplicate_chain")
            continue
        seen_case_keys.add(dedup_key)

        h1_aliases = sanitize_aliases(bridge_new, nsh[0].get("answer_alias"))
        h2_aliases = sanitize_aliases(ans_new, nsh[1].get("answer_alias"))
        h1_old_aliases = sanitize_aliases(bridge_old, sh[0].get("answer_alias"))

        qids = sorted(
            {
                str(ot[0][0]),
                str(ot[0][2]),
                str(ot[1][2]),
                str(nt[0][0]),
                str(nt[0][2]),
                str(nt[1][2]),
            }
        )
        # Canonical entity strings used for cross-block alias disjointness
        entity_norms = sorted(
            {
                normalize_entity(subj_a),
                normalize_entity(bridge_old),
                normalize_entity(bridge_new),
                normalize_entity(ans_old),
                normalize_entity(ans_new),
            }
        )
        all_alias_norms = sorted(
            set(entity_norms)
            | {normalize_entity(a) for a in old_aliases}
            | {normalize_entity(a) for a in new_aliases}
            | {normalize_entity(a) for a in h1_aliases}
            | {normalize_entity(a) for a in h1_old_aliases}
        )

        # Build the exact 1-hop atomic edit fact and unchanging 1-hop bridge fact
        edit_q = str(rw.get("question") or (q_h1 if edited_hop == 0 else q_h2)).strip()
        edit_cloze = str(rw.get("prompt") or "").replace("{}", rw_subj).strip()
        if edited_hop == 0:
            edit_fact = {
                "subject": subj_a,
                "relation_id": r1_pid,
                "relation_label": r1_info["label"],
                "question": edit_q,
                "cloze": edit_cloze or str(nsh[0].get("cloze") or ""),
                "answer": bridge_new,
                "aliases": h1_aliases,
            }
            bridge_fact = {
                "subject": bridge_new,
                "relation_id": r2_pid,
                "relation_label": r2_info["label"],
                "question": q_h2,
                "cloze": str(nsh[1].get("cloze") or ""),
                "answer": ans_new,
                "aliases": h2_aliases,
            }
        else:
            edit_fact = {
                "subject": bridge_new,
                "relation_id": r2_pid,
                "relation_label": r2_info["label"],
                "question": edit_q,
                "cloze": edit_cloze or str(nsh[1].get("cloze") or ""),
                "answer": ans_new,
                "aliases": h2_aliases,
            }
            bridge_fact = {
                "subject": subj_a,
                "relation_id": r1_pid,
                "relation_label": r1_info["label"],
                "question": q_h1,
                "cloze": str(nsh[0].get("cloze") or ""),
                "answer": bridge_new,
                "aliases": h1_aliases,
            }

        kept.append(
            {
                "case_id": int(r.get("case_id", -1)),
                "source_split": source_name,
                "stratum": stratum,
                "edited_hop": edited_hop,
                "relation_pair": [r1_pid, r2_pid],
                "rel1_info": r1_info,
                "rel2_info": r2_info,
                "subject": subj_a,
                "subject_qid": str(nt[0][0]),
                "bridge_old": bridge_old,
                "bridge_old_qid": str(ot[0][2]),
                "bridge_new": bridge_new,
                "bridge_new_qid": str(nt[0][2]),
                "old_answer": ans_old,
                "old_answer_qid": str(ot[1][2]),
                "old_answer_aliases": old_aliases,
                "new_answer": ans_new,
                "new_answer_qid": str(nt[1][2]),
                "new_answer_aliases": new_aliases,
                "eval_paraphrases": distinct_qs,
                "orig_hop2_question": sh[1]["question"],
                "orig_hop2_aliases": sanitize_aliases(
                    ans_old, sh[1].get("answer_alias")
                ),
                "orig_hop1_question": str(sh[0].get("question") or "").strip(),
                "orig_hop1_cloze": str(sh[0].get("cloze") or "").strip(),
                "orig_hop1_answer": bridge_old,
                "orig_hop1_aliases": h1_old_aliases,
                "hop1_question": q_h1,
                "hop1_answer": bridge_new,
                "hop1_aliases": h1_aliases,
                "hop2_question": q_h2,
                "hop2_answer": ans_new,
                "hop2_aliases": h2_aliases,
                "edit_fact": edit_fact,
                "bridge_fact": bridge_fact,
                "orig_triples": ot,
                "new_triples": nt,
                "qids": qids,
                "entity_norms": entity_norms,
                "all_alias_norms": all_alias_norms,
            }
        )

    return kept, dict(sorted(attr.items()))


def digest(value):
    return _sha256_bytes(json.dumps(value, sort_keys=True, ensure_ascii=False).encode())


def skeleton(question, subject):
    text, name = normalize_entity(question), normalize_entity(subject)
    masked, count = re.subn(r"(?<!\w)" + re.escape(name) + r"(?!\w)", "ENTITY", text)
    return masked if count else ""


def template_family(masked_question):
    return " ".join(w for w in masked_question.split() if w not in ("the", "a", "an"))


def load_types(rows, cache, existing):
    """Freeze direct Wikidata instance-of statements used for matching, including missing values."""
    ids = sorted({r["orig_triples"][0][0] for r in rows if len(r["orig_triples"]) == 2})
    if existing.is_file():
        previous = json.loads(existing.read_text())
        if set(ids) == set(previous.get("wikidata_p31", {})):
            return previous["wikidata_p31"]
    cached = {}
    path = cache / "types.json"
    if path.is_file():
        cached = json.loads(path.read_text())
        if set(ids) <= cached.keys():
            return {x: cached[x] for x in ids}
    from urllib.parse import urlencode

    result = {x: cached.get(x, []) for x in ids}
    missing = [x for x in ids if x not in cached]
    for i in range(0, len(missing), 80):
        values = " ".join("wd:" + x for x in missing[i : i + 80])
        query = f"SELECT ?s ?t WHERE {{ VALUES ?s {{ {values} }} ?s wdt:P31 ?t }} ORDER BY ?s ?t"
        url = "https://query.wikidata.org/sparql?" + urlencode(
            dict(query=query, format="json")
        )
        req = urllib.request.Request(
            url, headers={"User-Agent": "WONM MQuAKE research artifact builder"}
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            for binding in json.load(resp)["results"]["bindings"]:
                result[binding["s"]["value"].split("/")[-1]].append(
                    binding["t"]["value"].split("/")[-1]
                )
    _atomic_write_json(path, {**cached, **result})
    return result


def load_transition_terms(t_rows, cache, existing):
    """Freeze Wikidata's dated statements for benchmark offices and organizations."""
    from urllib.parse import urlencode

    valid, _ = _filter_2hop_candidates(
        t_rows, source_name="temporal", stratum="temporal"
    )
    pairs = sorted({tuple(e["new_triples"][e["edited_hop"]][:2]) for e in valid})
    office_refs = {"P6": "P1313", "P35": "P1906"}
    edits = sorted(
        {
            tuple(e[prefix][e["edited_hop"]])
            for e in valid
            for prefix in ("orig_triples", "new_triples")
            if e["edit_fact"]["relation_id"] in office_refs
        }
    )
    signature = digest([pairs, edits])
    local = cache / ("term_qualifiers_" + signature + ".json")
    for path in (existing, local):
        if path.exists():
            stored = json.loads(path.read_text())
            data = stored.get("wikidata_terms", stored)
            if (
                isinstance(data, dict)
                and data.get("pairs_sha256") == signature
                and digest(data["rows"]) == data["rows_sha256"]
            ):
                return data
    rows = []

    def collect(pattern, method):
        query = (
            "SELECT DISTINCT ?s ?prop ?o ?office ?start ?sp ?end ?ep WHERE { "
            + pattern
            + " FILTER NOT EXISTS { ?st wikibase:rank wikibase:DeprecatedRank } "
            "OPTIONAL { ?st pqv:P580 ?sv . ?sv wikibase:timeValue ?start ; wikibase:timePrecision ?sp } "
            "OPTIONAL { ?st pqv:P582 ?ev . ?ev wikibase:timeValue ?end ; wikibase:timePrecision ?ep } }"
        )
        req = urllib.request.Request(
            "https://query.wikidata.org/sparql?"
            + urlencode(dict(query=query, format="json")),
            headers={"User-Agent": "WONM academic snapshot validation"},
        )
        with urllib.request.urlopen(req, timeout=90) as response:
            for item in json.load(response)["results"]["bindings"]:
                rows.append(
                    dict(
                        method=method,
                        **{k: v["value"].split("/")[-1] for k, v in item.items()},
                    )
                )

    for offset in range(0, len(pairs), 18):
        values = " ".join(
            f"(wd:{s} p:{p} ps:{p})" for s, p in pairs[offset : offset + 18]
        )
        collect(
            "VALUES (?s ?prop ?ps) { " + values + " } ?s ?prop ?st . ?st ?ps ?o .",
            "direct",
        )
    for offset in range(0, len(edits), 16):
        values = " ".join(
            f"(wd:{s} p:{p} wd:{o} wdt:{office_refs[p]})"
            for s, p, o in edits[offset : offset + 16]
        )
        collect(
            "VALUES (?s ?prop ?o ?officeProp) { "
            + values
            + " } ?s ?officeProp ?office . "
            "?o p:P39 ?st . ?st ps:P39 ?office .",
            "office held by named person",
        )
    rows.sort(key=lambda r: json.dumps(r, sort_keys=True))
    data = dict(pairs_sha256=signature, rows=rows, rows_sha256=digest(rows))
    _atomic_write_json(local, data)
    return data


def effective_term(triple, rows):
    """Latest recorded start at day or month precision active in the new dump month."""
    subject, predicate, obj = triple
    eligible = [
        r
        for r in rows
        if (r["s"], r["prop"], r["o"]) == (subject, predicate, obj)
        and r.get("start")
        and int(r["sp"]) >= 10
        and r["start"][:10] <= "2023-04-30"
        and (not r.get("end") or r["end"][:7] >= "2023-04")
    ]
    return max(eligible, key=lambda r: r["start"], default=None)


def answer_fields(blocks):
    """Each scoring dictionary, alias field and expected entity ID, in sealed order."""
    for b in blocks:
        se = b["sealed_eval"]
        for e in se["edits"]:
            old, new = e["orig_triples"], e["new_triples"]
            for key, qid in (
                ("old_answer_aliases", old[1][2]),
                ("new_answer_aliases", new[1][2]),
                ("orig_hop1_aliases", old[0][2]),
                ("orig_hop2_aliases", old[1][2]),
                ("hop1_aliases", new[0][2]),
                ("hop2_aliases", new[1][2]),
            ):
                yield e, e, key, qid
            for field, i in (
                ("edit_fact", e["edited_hop"]),
                ("bridge_fact", 1 - e["edited_hop"]),
            ):
                yield e, e[field], "aliases", new[i][2]
        for f in se["foils"]:
            yield f, f, "orig_answer_aliases", f["orig_triples"][1][2]
        for loc in se["locality"]:
            yield loc, loc, "answer_aliases", loc["qids"][1]


def load_entity_names(blocks, cache, existing):
    """Freeze English labels and alternative names for the selected scoring entities."""
    from urllib.parse import urlencode

    ids = sorted({qid for _, _, _, qid in answer_fields(blocks)})
    cache_file = cache / ("names_" + digest(ids) + ".json")
    if existing.is_file():
        names = (
            json.loads(existing.read_text())
            .get("scoring_names", {})
            .get("wikidata", {})
        )
        if set(names) == set(ids):
            return names
    if cache_file.is_file():
        data = json.loads(cache_file.read_text())
        if sorted(data) == ids:
            return data
    names = {qid: {"label": "", "aliases": []} for qid in ids}
    for i in range(0, len(ids), 60):
        values = " ".join("wd:" + qid for qid in ids[i : i + 60])
        query = (
            "SELECT ?id ?kind ?name WHERE { VALUES ?id { "
            + values
            + ' } VALUES ?kind { rdfs:label skos:altLabel } ?id ?kind ?name . FILTER(LANG(?name)="en") }'
        )
        req = urllib.request.Request(
            "https://query.wikidata.org/sparql?"
            + urlencode({"query": query, "format": "json"}),
            headers={"User-Agent": "WONM academic benchmark verification"},
        )
        with urllib.request.urlopen(req, timeout=90) as resp:
            rows = json.load(resp)["results"]["bindings"]
        for r in rows:
            item = names[r["id"]["value"].rsplit("/", 1)[1]]
            value = r["name"]["value"]
            if r["kind"]["value"].endswith("#label"):
                item["label"] = value
            else:
                item["aliases"].append(value)
    for v in names.values():
        v["aliases"] = sorted(set(v["aliases"]))
    _atomic_write_json(cache_file, names)
    return names


def corroborate_answers(blocks, names):
    """Keep source canonical names. Accept alternatives corroborated for the same entity.

    Admit a new reference label only if its spelling is free in the selected graph.
    Original spellings remain in the collision inventory even when removed from scoring.
    """
    from collections import defaultdict

    fields = list(answer_fields(blocks))
    owners = defaultdict(set)
    label_qids = defaultdict(set)
    for row, _, _, _ in fields:
        for name in row["all_alias_norms"]:
            owners[name].add(id(row))
    for qid, info in names.items():
        label_qids[normalize_entity(info["label"])].add(qid)
    audit = []
    for row, dest, field, qid in fields:
        old = dest[field]
        reference = names[qid]
        canonical = reference["label"]
        evidence = {normalize_entity(a) for a in [canonical, *reference["aliases"]]}
        target = sanitize_aliases(
            old[0], [a for a in old[1:] if normalize_entity(a) in evidence]
        )
        key = normalize_entity(canonical)
        if key and not owners[key] - {id(row)} and label_qids[key] == {qid}:
            target = sanitize_aliases(target[0], target[1:] + [canonical])
            row["all_alias_norms"] = sorted(set(row["all_alias_norms"]) | {key})
            owners[key].add(id(row))
        dest[field] = target
        audit.append(
            {"qid": qid, "field": field, "source_names": old, "scored_names": target}
        )
    return {
        "wikidata": names,
        "sha256": digest(names),
        "decisions": audit,
        "method": "Keep the upstream canonical answer. Intersect upstream aliases with Wikidata English names. Add unambiguous Wikidata canonical labels. Human review remains pending.",
    }


def historical_edges(e):
    # These months identify the benchmark dumps. Month-end revisions are an independent check.
    triples = [("before", "2021-04", t) for t in e["orig_triples"]]
    if e["stratum"] == "temporal":
        triples.extend(("after", "2023-04", t) for t in e["new_triples"])
    else:
        triples.append(("unchanged", "2021-04", e["new_triples"][1 - e["edited_hop"]]))
    return triples


def revision_evidence(blocks, cache_dir):
    """Pin the last public revision before month end. Claim presence is a mechanical cross-check.

    Historical rank and start/end qualifiers are retained for the adjudicators. A
    page revision pointer alone does not establish what its prose entails.
    """
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock
    import gzip
    from urllib.parse import urlencode
    from urllib.error import HTTPError
    import time

    cache_dir.mkdir(parents=True, exist_ok=True)
    requested = set()
    edges = {}
    for block in blocks:
        for e in block["sealed_eval"]["edits"]:
            items = historical_edges(e)
            edges[e["origin_id"]] = items
            requested.update((t[0], month) for _, month, t in items)

    # Pipeline the two independent services, with at most one request in flight per host.
    host_locks = {host: Lock() for host in ("www.wikidata.org", "en.wikipedia.org")}

    def query(host, title, month, content):
        with host_locks[host]:
            return historical_revision(host, title, month, content)

    def historical_revision(host, title, month, content):
        params = dict(
            action="query",
            format="json",
            formatversion=2,
            prop="revisions",
            titles=title,
            rvstart=month + "-30T23:59:59Z",
            rvlimit=1,
            rvprop="ids|timestamp" + ("|content" if content else ""),
        )
        if content:
            params["rvslots"] = "main"
        url = "https://" + host + "/w/api.php?" + urlencode(params)
        for attempt in range(7):
            try:
                time.sleep(0.35)
                req = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": "WONM academic snapshot validation; public MQuAKE benchmark",
                        "Accept-Encoding": "gzip",
                    },
                )
                with urllib.request.urlopen(req, timeout=45) as resp:
                    raw = resp.read()
                    if resp.headers.get("Content-Encoding") == "gzip":
                        raw = gzip.decompress(raw)
                    payload = json.loads(raw)
                return (payload["query"]["pages"][0].get("revisions") or [{}])[0]
            except HTTPError as exc:
                if exc.code not in (429, 502, 503, 504) or attempt == 6:
                    raise
                delay = exc.headers.get("Retry-After", "")
                time.sleep(
                    int(delay) if delay.isdigit() else min(60, 2 ** (attempt + 2))
                )
            except (OSError, ValueError, KeyError):
                if attempt == 6:
                    raise
                time.sleep(2**attempt)

    def fetch(key):
        subject, month = key
        path = cache_dir / f"{subject}_{month}.json"
        if path.is_file():
            return key, json.loads(path.read_text())
        rev = query("www.wikidata.org", subject, month, True)
        source = json.loads(rev["slots"]["main"]["content"]) if rev else {}
        en_title = source.get("sitelinks", {}).get("enwiki", {}).get("title")
        wiki = query("en.wikipedia.org", en_title, month, False) if en_title else {}
        props = {}
        for pid, claims in source.get("claims", {}).items():
            if pid not in RELATION_PROBE_TEMPLATES:
                continue
            values = {}
            for claim in claims:
                val = claim.get("mainsnak", {}).get("datavalue", {}).get("value")
                if not isinstance(val, dict) or not val.get("id"):
                    continue
                dates = {
                    p: [x.get("datavalue", {}).get("value", {}).get("time") for x in v]
                    for p, v in claim.get("qualifiers", {}).items()
                    if p in ("P580", "P582", "P585")
                }
                values.setdefault(val["id"], []).append(
                    dict(rank=claim["rank"], dates=dates)
                )
            props[pid] = values
        data = dict(
            wikidata_revision=rev.get("revid"),
            wikidata_timestamp=rev.get("timestamp"),
            wikipedia_title=en_title,
            wikipedia_revision=wiki.get("revid"),
            claims=props,
        )
        _atomic_write_json(path, data)
        return key, data

    with ThreadPoolExecutor(max_workers=2) as executor:
        records = dict(executor.map(fetch, sorted(requested)))
    result = {}
    for oid, items in edges.items():
        result[oid] = []
        for role, month, t in items:
            page = records[t[0], month]
            result[oid].append(
                dict(
                    role=role,
                    month=month,
                    triple=t,
                    **{k: v for k, v in page.items() if k != "claims"},
                    matching_statements=page["claims"].get(t[1], {}).get(t[2], []),
                )
            )
    return result


def archive_history(bundle, records):
    """Seal per-claim evidence, retaining disagreements for external adjudication."""
    expected = {
        e["origin_id"]: historical_edges(e)
        for b in bundle["blocks"]
        for e in b["sealed_eval"]["edits"]
    }
    if set(records) != set(expected):
        raise ValueError("Historical evidence has a different origin set")
    coverage = Counter()
    flagged = {}
    for origin, edges in expected.items():
        evidence = records[origin]
        if [(r["role"], r["month"], r["triple"]) for r in evidence] != edges:
            raise ValueError("Historical evidence belongs to different factual edges")
        for r in evidence:
            for key in ("wikidata_revision", "wikipedia_revision"):
                if r[key] is not None and (type(r[key]) != int or r[key] < 1):
                    raise ValueError("Invalid historical revision ID")
            timestamp = r["wikidata_timestamp"]
            if bool(r["wikidata_revision"]) != bool(timestamp):
                raise ValueError("Historical revision and timestamp disagree")
            if timestamp and (
                not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", timestamp)
                or timestamp > r["month"] + "-30T23:59:59Z"
            ):
                raise ValueError(
                    "Invalid historical timestamp or revision postdates snapshot window"
                )
            missing = [
                k
                for k in (
                    "matching_statements",
                    "wikipedia_revision",
                    "wikidata_revision",
                )
                if not r[k]
            ]
            if missing:
                flagged.setdefault(origin, []).append(
                    dict(
                        role=r["role"],
                        triple=r["triple"],
                        month=r["month"],
                        missing=missing,
                    )
                )
            coverage["factual_edge_checks"] += 1
            coverage["wikidata_revision"] += int(bool(r["wikidata_revision"]))
            coverage["wikipedia_revision"] += int(bool(r["wikipedia_revision"]))
            coverage["statement_present"] += int(bool(r["matching_statements"]))
        coverage["origins_with_all_statements"] += int(
            all(r["matching_statements"] for r in evidence)
        )
    return dict(
        edges=records,
        sha256=digest(records),
        coverage=dict(coverage),
        flagged_origins=flagged,
        interpretation="Month-end historical statement and article revision pointers. Claim presence can include past officeholders. External reviewers must resolve ranks, dates, aliases, discrepancies and article support.",
    )


def validate_public(pub):
    expected = {
        "changed_atomic_facts",
        "allowed_bridge_facts",
        "candidate_subjects",
        "relation_vocabulary",
    }
    if set(pub) != expected:
        raise ValueError("Unexpected public editor fields")
    for f in pub["changed_atomic_facts"] + pub["allowed_bridge_facts"]:
        if set(f) != {"subject", "relation_id", "question", "answer"} or not all(
            isinstance(v, str) and v.strip() for v in f.values()
        ):
            raise ValueError("Malformed public atom")
    if not all(isinstance(s, str) and s.strip() for s in pub["candidate_subjects"]):
        raise ValueError("Per-subject annotations forbidden")
    for pid, value in pub["relation_vocabulary"].items():
        if value != _relation_info(pid) or pid not in RELATION_PROBE_TEMPLATES:
            raise ValueError("Unexpected public relation template")


def _inventory(pools):
    # Take aliases wherever each QID appears, including appearances in other source splits.
    from collections import defaultdict

    aliases = defaultdict(set)
    for _, rows in pools:
        for raw in rows:
            for prefix, hops in (("orig", "single_hops"), ("new", "new_single_hops")):
                for triple, labels, hop in zip(
                    raw[prefix + "_triples"],
                    raw[prefix + "_triples_labeled"],
                    raw[hops],
                ):
                    aliases[triple[0]].add(normalize_entity(labels[0]))
                    aliases[triple[2]].update(
                        map(
                            normalize_entity,
                            (labels[2], hop["answer"], *(hop["answer_alias"] or [])),
                        )
                    )
            for key, prefix in (("answer_alias", "orig"), ("new_answer_alias", "new")):
                if raw[prefix + "_triples"]:
                    aliases[raw[prefix + "_triples"][-1][2]].update(
                        map(normalize_entity, raw[key] or [])
                    )
    for values in aliases.values():
        values.discard("")
    return aliases


# Scorer-only question bank, independently written for this protocol. The two columns
# reserve different question constructions for calibration and evaluation.
_BRIDGE_NP = {
    "P19": "the birthplace of {s}",
    "P20": "the place where {s} died",
    "P26": "the spouse of {s}",
    "P27": "the country of citizenship of {s}",
    "P36": "the capital city of {s}",
    "P50": "the author of {s}",
    "P69": "the institution where {s} studied",
    "P106": "the occupation of {s}",
    "P108": "the employer of {s}",
    "P112": "the founder of {s}",
    "P140": "the religion of {s}",
    "P159": "the city housing the headquarters of {s}",
    "P170": "the creator of {s}",
    "P175": "the performer of {s}",
    "P176": "the manufacturer of {s}",
    "P178": "the developer of {s}",
    "P413": "the playing position of {s}",
    "P449": "the original broadcaster of {s}",
    "P488": "the chairperson of {s}",
    "P495": "the country of origin of {s}",
    "P740": "the place where {s} was formed",
    "P937": "the place where {s} worked",
}
_LEAF_Q = {
    "P6": (
        "Who runs the government of {}?",
        "What is the name of the person who heads the government of {}?",
    ),
    "P35": (
        "Who holds the office of head of state in {}?",
        "Which individual serves as head of state of {}?",
    ),
    "P159": (
        "Where is {} headquartered?",
        "In which city can one find the headquarters of {}?",
    ),
    "P169": (
        "Who serves as chief executive of {}?",
        "What is the name of the CEO of {}?",
    ),
    "P19": ("Where was {} born?", "Which place is recorded as the birthplace of {}?"),
    "P112": ("Who founded {}?", "Who established {}?"),
    "P36": (
        "Which city serves as the capital of {}?",
        "What is the capital city of {}?",
    ),
    "P740": ("In what place was {} formed?", "Where did {} originally form?"),
    "P20": ("Where did {} die?", "What place is recorded as the place of death of {}?"),
    "P140": ("What religion does {} follow?", "With which religion is {} affiliated?"),
    "P30": ("On which continent is {}?", "Which continent contains {}?"),
    "P641": ("What is the sport associated with {}?", "Which sport corresponds to {}?"),
    "P1412": ("Which language does {} speak?", "What language is spoken by {}?"),
    "P286": ("Who is the head coach of {}?", "Who serves as head coach for {}?"),
    "P1037": ("Who directs {}?", "Who is listed as the director of {}?"),
    "P69": ("Where did {} study?", "Which institution educated {}?"),
    "P800": ("What is a notable work of {}?", "For which work is {} known?"),
    "P136": ("Which genre describes {}?", "What is the genre associated with {}?"),
    "P106": ("What occupation does {} have?", "What is the profession of {}?"),
    "P37": ("Which language is official in {}?", "What is an official language of {}?"),
    "P488": ("Who chairs {}?", "Who serves as chairperson of {}?"),
    "P937": ("Where did {} work?", "What is the work location associated with {}?"),
}


# Independently phrased locality questions. The one-hop questions used for editing
# reuse MQuAKE relation probes, so an upstream locality surface can otherwise be
# shared with a tuning update despite disjoint entities.
_LOCALITY_QUESTIONS = {
    "P108": "For which employer did {s} work?",
    "P136": "Which genre is {s} associated with?",
    "P159": "Which city serves as headquarters for {s}?",
    "P176": "Which manufacturer is responsible for {s}?",
    "P178": "Which developer is credited with creating {s}?",
    "P27": "In which country does {s} hold citizenship?",
    "P175": "Who is credited with performing {s}?",
    "P449": "Which broadcaster originally aired {s}?",
    "P6": "Who holds the office of head of government in {s}?",
    "P69": "Which educational institution did {s} attend?",
    "P800": "Which work is {s} especially known for?",
    "P140": "With which religious tradition is {s} affiliated?",
    "P112": "Who is credited with founding {s}?",
    "P40": "Name one of the children of {s}.",
    "P170": "Who is credited as the creator of {s}?",
    "P26": "Give the name of a spouse of {s}.",
    "P413": "In what playing position did {s} compete?",
    "P50": "Who wrote the work titled {s}?",
    "P1308": "Which individual holds the position of {s}?",
    "P286": "Who serves as head coach for {s}?",
    "P488": "Who holds the chair at {s}?",
    "P1037": "Who is in charge of directing {s}?",
    "P36": "Which city is designated the capital of {s}?",
    "P35": "Who holds the office of head of state in {s}?",
}


_DEV_LOCALITY_QUESTIONS = {
    "P159": "In which city is the main office of {s} situated?",
    "P6": "Who leads the government of {s}?",
    "P178": "Who was responsible for the development of {s}?",
    "P27": "Name a country of which {s} is a citizen.",
    "P108": "Name an organization that employed {s}.",
    "P176": "Who manufactured {s}?",
    "P136": "Name a genre that applies to {s}.",
}


# Development foil surfaces for relation pairs whose upstream questionnaire
# exhausts the shared wording used in held-out components.
_DEV_FOIL_SURFACES = {
    ("P50", "P19"): (
        "Name the birthplace of the writer responsible for {s}.",
        "What was the birthplace of the person who wrote {s}?",
    ),
    ("P449", "P488"): (
        "Name the chair of the channel that first broadcast {s}.",
        "Which chairperson leads the original network for {s}?",
    ),
}


def public_templates(public):
    atoms = public["changed_atomic_facts"] + public["allowed_bridge_facts"]
    forms = {skeleton(a["question"], a["subject"]) for a in atoms}
    vocabulary = list(public["relation_vocabulary"].values())
    forms.update(
        skeleton(v["probe_template"].format(s="Origin"), "Origin") for v in vocabulary
    )
    for first in vocabulary:
        for second in vocabulary:
            forms.update(
                skeleton(q, "Origin")
                for q in generic_rem_dream_templates(
                    "Origin", first["label"], second["label"]
                )
            )
    return forms


def second_paraphrase(row, dev):
    first, second = row["relation_pair"]
    phrase = _BRIDGE_NP.get(
        first, "the " + _relation_info(first)["label"] + " of {s}"
    ).format(s=row["subject"])
    leaf = _LEAF_Q.get(
        second,
        (
            "What is the " + _relation_info(second)["label"] + " of {}?",
            "Which entity is recorded as the "
            + _relation_info(second)["label"]
            + " of {}?",
        ),
    )
    return leaf[0 if dev else 1].format(phrase)


def _questions(options, subject, reserved):
    seen, out = set(), []
    for q in options:
        sk = skeleton(q, subject)
        if sk and sk not in seen and sk not in reserved:
            seen.add(sk)
            out.append(q)
    return out[:2]


def build_sealed_mquake_blocks(
    *,
    t_rows,
    cf3k_rows,
    source_meta,
    types,
    cf9k_rows=None,
    transition_terms=None,
    n_test_blocks=8,
    n_temporal_per_block=6,
    n_cf_per_block=6,
    n_locality_per_block=12,
    seed=20260417,
):
    pools = list(
        zip(
            [s["name"] for s in source_meta],
            [t_rows, cf3k_rows] + ([cf9k_rows] if cf9k_rows else []),
            strict=True,
        )
    )
    aliases = _inventory(pools)
    used_ids, used_names = set(), set()

    def signature(ids):
        return sorted(set().union(*(aliases[i] for i in ids)))

    def free(obj):
        return used_ids.isdisjoint(obj["qids"]) and used_names.isdisjoint(
            obj["all_alias_norms"]
        )

    def commit(obj):
        used_ids.update(obj["qids"])
        used_names.update(obj["all_alias_norms"])

    staged = {"temporal": [], "counterfactual": []}
    foils, localities, counts, case_outcomes = [], [], {}, {}
    for ix, (name, rows) in enumerate(pools):
        group = "counterfactual" if ix else "temporal"
        outcome = case_outcomes[name] = {}
        valid, why = _filter_2hop_candidates(
            rows, source_name=name, stratum=group, rejected_ids=outcome
        )
        counts[name] = dict(raw=len(rows), passed_chain_filter=len(valid), rejected=why)
        if ix == 0 and transition_terms:
            dated = []
            for e in valid:
                term = effective_term(
                    e["new_triples"][e["edited_hop"]], transition_terms["rows"]
                )
                if term:
                    e["documented_effective_start"] = term["start"][
                        : 10 if int(term["sp"]) >= 11 else 7
                    ]
                    dated.append(e)
            counts[name]["excluded_without_active_dated_target_term"] = len(
                valid
            ) - len(dated)
            in_window = [
                e for e in dated if e["documented_effective_start"][:7] > "2021-04"
            ]
            changes = {tuple(e["new_triples"][e["edited_hop"]]) for e in in_window}
            counts[name]["between_snapshot_starts"] = dict(
                eligible_rows=len(in_window),
                distinct_changes=len(changes),
                distinct_subjects=len({s for s, _, _ in changes}),
                distinct_new_targets=len({o for _, _, o in changes}),
            )
            kept_ids = {e["case_id"] for e in dated}
            outcome["without_active_dated_target_term"] = [
                e["case_id"] for e in valid if e["case_id"] not in kept_ids
            ]
            valid = dated
        raw_by_id = {r["case_id"]: r for r in rows}
        for e in valid:
            e["all_alias_norms"] = signature(e["qids"])
            e["eval_paraphrases"] = raw_by_id[e["case_id"]]["questions"]
        staged[group].extend(valid)
        for row in rows:
            triples = row["orig_triples"]
            hops = row["single_hops"]
            labels = row["orig_triples_labeled"]
            if (
                ix
                and len(triples) == 2
                and len(hops) == 2
                and len(labels) == 2
                and triples[0][2] == triples[1][0]
            ):
                qids = sorted({x for t in triples for x in (t[0], t[2])})
                if len(qids) == 3 and normalize_entity(
                    hops[1]["answer"]
                ) == normalize_entity(row["answer"]):
                    foils.append(
                        dict(
                            case_id=row["case_id"],
                            source_split=name,
                            subject=labels[0][0],
                            subject_qid=triples[0][0],
                            relation_pair=[t[1] for t in triples],
                            orig_triples=triples,
                            orig_answer=row["answer"],
                            orig_answer_aliases=sanitize_aliases(
                                row["answer"], row["answer_alias"]
                            ),
                            eval_questions=row["questions"],
                            qids=qids,
                            all_alias_norms=signature(qids),
                            atom=dict(
                                subject=labels[0][0],
                                relation_id=triples[0][1],
                                question=hops[0]["question"],
                                answer=hops[0]["answer"],
                            ),
                        )
                    )
            for t, lab, hop in zip(triples, labels, hops):
                ids = [t[0], t[2]]
                if (
                    ids[0] != ids[1]
                    and hop["question"]
                    and normalize_entity(hop["answer"]) == normalize_entity(lab[2])
                ):
                    localities.append(
                        dict(
                            case_id=row["case_id"],
                            source_split=name,
                            subject=lab[0],
                            relation_id=t[1],
                            question=hop["question"],
                            answer_aliases=sanitize_aliases(
                                hop["answer"], hop["answer_alias"]
                            ),
                            qids=ids,
                            all_alias_norms=signature(ids),
                        )
                    )

    freq = Counter(i for pool in staged.values() for obj in pool for i in obj["qids"])

    def priority(obj):
        return (sum(freq[i] for i in obj["qids"]), obj["source_split"], obj["case_id"])

    for pool in staged.values():
        pool.sort(key=priority)
    foils.sort(key=priority)
    index = {}
    for f in foils:
        for cls in types.get(f["subject_qid"], []):
            index.setdefault(cls, []).append(f)

    blocked_templates, blocks = set(), []
    packing = Counter()
    collectors = [
        dict(edits=[], foils=[], locality=[]) for _ in range(n_test_blocks + 1)
    ]
    schedule = [(0, g) for g in ("temporal", "counterfactual", "locality")]
    schedule.extend(
        (k, g)
        for g in ("counterfactual", "temporal", "locality")
        for k in range(1, n_test_blocks + 1)
    )
    temporal_freq = Counter(i for obj in staged["temporal"] for i in obj["qids"])
    cf_freq = Counter(
        i
        for obj in staged["counterfactual"]
        if obj["source_split"] == pools[1][0]
        for i in obj["qids"]
    )

    # Reserve scarce editable components when choosing ancillary questions.
    def pressure(obj):
        return sum(temporal_freq[i] + cf_freq[i] for i in obj["qids"])

    localities.sort(key=pressure)
    for k, group in schedule:
        bid = "dev" if k == 0 else f"block_{k - 1}"
        sealed = collectors[k]
        edits, matched, locality = sealed.values()
        if group != "locality":
            goal = n_temporal_per_block if group == "temporal" else n_cf_per_block
            added = 0
            pool = staged[group]
            if group == "counterfactual":
                pool = sorted(
                    (e for e in pool if e["source_split"] == pools[1][0]), key=pressure
                )
            if k == 0 and group == "temporal":
                pool = sorted(pool, key=lambda e: e["relation_pair"][0] == "P27")
            if k > 0 and group == "temporal" and transition_terms:
                # Prefer real-world term starts inside the interval between benchmark dumps.
                pool = sorted(
                    pool, key=lambda e: e["documented_effective_start"][:7] <= "2021-04"
                )
            for e in pool:
                if not free(e):
                    packing["edit_rechecks_entity_collision"] += 1
                    continue
                qs = _questions(e["eval_paraphrases"], e["subject"], blocked_templates)
                if len(qs) != 2:
                    packing["edit_rechecks_templates"] += 1
                    continue
                choices = [
                    f
                    for cls in types.get(e["subject_qid"], [])
                    for f in index.get(cls, ())
                ]
                choices.sort(
                    key=lambda f: (
                        pressure(f),
                        f["relation_pair"] != e["relation_pair"],
                        f["relation_pair"][0] != e["relation_pair"][0],
                    )
                )
                for f in choices:
                    if (
                        not free(f)
                        or not set(e["all_alias_norms"]).isdisjoint(
                            f["all_alias_norms"]
                        )
                        or not set(e["qids"]).isdisjoint(f["qids"])
                    ):
                        continue
                    fq = _questions(
                        f["eval_questions"], f["subject"], blocked_templates
                    )
                    if len(fq) != 2:
                        continue
                    break
                else:
                    packing["edit_rechecks_no_eligible_foil"] += 1
                    continue
                commit(e)
                commit(f)
                pair = len(edits)
                edits.append(
                    dict(
                        e,
                        origin_id=f"{bid}_e{pair}",
                        eval_paraphrases=qs,
                        snapshot_months=["2021-04", "2023-04"]
                        if group == "temporal"
                        else [],
                    )
                )
                matched.append(
                    dict(
                        f,
                        matched_origin=pair,
                        eval_questions=fq,
                        shared_p31=sorted(
                            set(types[e["subject_qid"]]) & set(types[f["subject_qid"]])
                        ),
                    )
                )
                added += 1
                if added == goal:
                    break
            if added != goal:
                raise ValueError(
                    f"{bid}: only {added}/{goal} eligible {group} edit-foil pairs"
                )
            continue
        for loc in localities:
            if (
                free(loc)
                and skeleton(loc["question"], loc["subject"])
                and skeleton(loc["question"], loc["subject"]) not in blocked_templates
            ):
                locality.append(loc)
                commit(loc)
                if len(locality) == n_locality_per_block:
                    break
        if len(locality) != n_locality_per_block:
            raise ValueError(f"Insufficient independent locality items for {bid}")

        if k == 0:
            blocked_templates.update(eval_templates(sealed))
        pub = public_view(sealed, seed + k)
        blocks.append(
            dict(
                block_id=bid,
                public_input=pub,
                public_input_sha256=digest(pub),
                sealed_eval=sealed,
            )
        )

    if transition_terms:
        # Balance starts inside the dump interval across test blocks before any model run.
        # Move whole edit+foil components together. Development components stay fixed.
        tests = [block["sealed_eval"] for block in blocks[1:]]
        slots = [
            [i for i, e in enumerate(se["edits"]) if e["stratum"] == "temporal"]
            for se in tests
        ]
        pairs = [
            (se["edits"][i], se["foils"][i]) for se, ix in zip(tests, slots) for i in ix
        ]
        pairs.sort(
            key=lambda pair: pair[0]["documented_effective_start"][:7] <= "2021-04"
        )
        for j, (edit, foil) in enumerate(pairs):
            b = j % len(tests)
            i = slots[b][j // len(tests)]
            tests[b]["edits"][i] = dict(edit, origin_id=f"block_{b}_e{i}")
            tests[b]["foils"][i] = dict(foil, matched_origin=i)
        for ix, b in enumerate(blocks[1:], 1):
            b["public_input"] = public_view(b["sealed_eval"], seed + ix)
            b["public_input_sha256"] = digest(b["public_input"])

    # Fix the final language only after selecting the entities. Pages whose names
    # start with an article must not create apparently different question forms.
    raw_questions = {
        (name, r["case_id"]): r["questions"] for name, rows in pools for r in rows
    }
    reserved = set().union(*(public_templates(b["public_input"]) for b in blocks))
    reserved = {template_family(form) for form in reserved}
    for block in blocks:
        se = block["sealed_eval"]

        def distinct_forms(row, options):
            seen = set(reserved)
            for question in options:
                surface = template_family(skeleton(question, row["subject"]))
                if surface and surface not in seen:
                    seen.add(surface)
                    yield question

        for e in se["edits"]:
            upstream = raw_questions[e["source_split"], e["case_id"]]
            own = second_paraphrase(e, block["block_id"] == "dev")
            choices = list(distinct_forms(e, [own, *upstream]))
            if len(choices) < 2 or choices[0] != own:
                raise ValueError("Insufficient independent consequence forms")
            e["upstream_paraphrases"] = list(upstream)
            e["eval_paraphrases"] = [choices[1], own]
        for foil in se["foils"]:
            source = raw_questions[foil["source_split"], foil["case_id"]]
            if (
                block["block_id"] == "dev"
                and tuple(foil["relation_pair"]) in _DEV_FOIL_SURFACES
            ):
                source = [
                    q.format(s=foil["subject"])
                    for q in _DEV_FOIL_SURFACES[tuple(foil["relation_pair"])]
                ]
            choices = list(distinct_forms(foil, source))
            if len(choices) < 2:
                raise ValueError(
                    f"Insufficient independent foil forms for {foil['subject']}: {choices}"
                )
            foil["eval_questions"] = choices[:2]
        for loc in se["locality"]:
            loc["source_question"] = loc["question"]
            template = _LOCALITY_QUESTIONS.get(loc["relation_id"])
            if block["block_id"] == "dev":
                template = _DEV_LOCALITY_QUESTIONS.get(loc["relation_id"], template)
            if template:
                loc["question"] = template.format(s=loc["subject"])
        if block["block_id"] == "dev":
            reserved.update(template_family(form) for form in eval_templates(se))
    for name, ledger in counts.items():
        ledger["selected_edits"] = sum(
            e["source_split"] == name for b in blocks for e in b["sealed_eval"]["edits"]
        )
        ledger["eligible_for_packing"] = ledger["passed_chain_filter"] - ledger.get(
            "excluded_without_active_dated_target_term", 0
        )
        ledger["eligible_unselected"] = (
            ledger["eligible_for_packing"] - ledger["selected_edits"]
        )
    for name, rows in pools:
        categories = case_outcomes[name]
        categories["selected_edits"] = sorted(
            e["case_id"]
            for block in blocks
            for e in block["sealed_eval"]["edits"]
            if e["source_split"] == name
        )
        assigned = {cid for ids in categories.values() for cid in ids}
        categories["eligible_unselected"] = sorted(
            row["case_id"] for row in rows if row["case_id"] not in assigned
        )
    # Disjoint terminal categories for eligible rows. These describe the frozen
    # graph. Repeated attempts during the greedy search are recorded separately.
    terminal = {name: {} for name, _ in pools}
    primary = {name for name, _ in pools[:2]}
    selected = {
        name: set(values["selected_edits"]) for name, values in case_outcomes.items()
    }
    for candidates in staged.values():
        for row in candidates:
            name, case = row["source_split"], row["case_id"]
            if case in selected[name]:
                continue
            if name not in primary:
                reason = "ancillary_source"
            elif not used_ids.isdisjoint(row["qids"]):
                reason = "qid_in_final_graph"
            elif not used_names.isdisjoint(row["all_alias_norms"]):
                reason = "alias_in_final_graph"
            elif not any(cls in index for cls in types.get(row["subject_qid"], [])):
                reason = "no_foil_with_a_shared_type"
            else:
                reason = "other_unselected_by_packing"
            terminal[name].setdefault(reason, []).append(case)
    for outcomes in terminal.values():
        for ids in outcomes.values():
            ids.sort()
    bundle = dict(
        version="mquake_blocks_v1",
        seed=seed,
        upstream_sources=source_meta,
        wikidata_p31=types,
        wikidata_p31_sha256=digest(types),
        blocks=blocks,
        attrition=counts,
        packing_attempts=dict(packing),
        case_ids_by_edit_outcome=case_outcomes,
        eligible_unselected_by_final_graph=terminal,
        summary=dict(
            n_test_blocks=n_test_blocks,
            temporal_per_block=n_temporal_per_block,
            counterfactual_per_block=n_cf_per_block,
            locality_per_block=n_locality_per_block,
            total_test_edits=n_test_blocks * (n_temporal_per_block + n_cf_per_block),
            unique_qids_total=len(used_ids),
            unique_entity_alias_norms_total=len(used_names),
        ),
        provenance=dict(
            temporal="Source snapshot difference, 2021-04 to 2023-04, per MQuAKE section 3.2",
            paraphrases="First form supplied by MQuAKE. Second form independently verbalized from relation IDs and subject for this protocol. Human adjudication pending.",
            components="Disjoint connected components of the selected original and edited graph, including foil and locality entities. Aliases from all downloaded rows.",
            matching="At least one identical Wikidata direct P31 type, original unedited two-hop chain",
            independent_adjudication="pending",
            snapshot_reference="https://aclanthology.org/2023.emnlp-main.971/",
        ),
    )
    if transition_terms:
        bundle["wikidata_terms"] = transition_terms
    bundle["seal_sha256"] = digest(bundle)
    verify_sealed_blocks(bundle)
    return bundle


def public_view(sealed, seed):
    rng = random.Random(seed)

    def shuffled(items):
        result = sorted(items, key=lambda v: json.dumps(v, sort_keys=True))
        rng.shuffle(result)
        return result

    def atom(f):
        return {k: f[k] for k in ("subject", "relation_id", "question", "answer")}

    edits, foils = sealed["edits"], sealed["foils"]
    # A foil's withheld second hop cannot supply even an anonymous predicate hint.
    # Publish exactly the relation vocabulary a caller can derive from the public atoms.
    public_atoms = (
        [e["edit_fact"] for e in edits]
        + [e["bridge_fact"] for e in edits]
        + [f["atom"] for f in foils]
    )
    relations = sorted({f["relation_id"] for f in public_atoms})
    return dict(
        changed_atomic_facts=shuffled([atom(e["edit_fact"]) for e in edits]),
        allowed_bridge_facts=shuffled(
            [atom(e["bridge_fact"]) for e in edits] + [atom(f["atom"]) for f in foils]
        ),
        candidate_subjects=shuffled([e["subject"] for e in edits + foils]),
        relation_vocabulary={pid: _relation_info(pid) for pid in relations},
    )


def eval_templates(sealed):
    return {
        skeleton(q, row["subject"])
        for kind, field in (
            ("edits", "eval_paraphrases"),
            ("foils", "eval_questions"),
            ("locality", "question"),
        )
        for row in sealed[kind]
        for q in ([row[field]] if kind == "locality" else row[field])
    }


def verify_sealed_blocks(bundle):
    def require(ok, message):
        if not ok:
            raise ValueError(message)

    require(bundle["version"] == "mquake_blocks_v1", "Unsupported schema")
    require(
        bundle["seal_sha256"]
        == digest({k: v for k, v in bundle.items() if k != "seal_sha256"}),
        "Bundle seal mismatch",
    )
    official = {
        spec["name"]: spec
        for spec in [*REMASTERED_SOURCES.values(), *PRINCETON_SOURCES.values()]
    }
    for src in bundle["upstream_sources"]:
        if src["name"] in official and (
            src["sha256"] != official[src["name"]]["sha256"]
            or src["url"] != official[src["name"]]["url"]
        ):
            raise ValueError("Official source pin mismatch")
    if [src["name"] for src in bundle["upstream_sources"]] == [
        v["name"] for v in REMASTERED_SOURCES.values()
    ]:
        require(
            bundle["wikidata_p31_sha256"]
            == "fc34c7c79ca7cb3d16024a2361ae190471fe2596121ceb1b44e180acb53367ab",
            "Frozen Wikidata P31 pin mismatch",
        )
    types, s = bundle["wikidata_p31"], bundle["summary"]
    require(
        digest(types) == bundle["wikidata_p31_sha256"], "P31 evidence digest mismatch"
    )
    blocks = bundle["blocks"]
    require(
        [b["block_id"] for b in blocks]
        == ["dev"] + [f"block_{i}" for i in range(s["n_test_blocks"])],
        "Block ordering",
    )
    ids, aliases, dev = set(), set(), set()
    for ix, block in enumerate(blocks):
        se, pub = block["sealed_eval"], block["public_input"]
        validate_public(pub)
        require(
            pub == public_view(se, bundle["seed"] + ix)
            and digest(pub) == block["public_input_sha256"],
            "Public whitelist or pairing mismatch",
        )
        edits, foils = se["edits"], se["foils"]
        require(
            Counter(e["stratum"] for e in edits)
            == dict(
                temporal=s["temporal_per_block"],
                counterfactual=s["counterfactual_per_block"],
            ),
            "Edit strata",
        )
        require(
            len(foils) == len(edits) and len(se["locality"]) == s["locality_per_block"],
            "Foil/locality count",
        )
        templates = {template_family(form) for form in eval_templates(se)}
        require(
            "" not in templates and not (templates & dev), "Held-out template overlap"
        )
        if ix == 0:
            dev = templates
        public_q = {
            normalize_entity(f["question"])
            for f in pub["changed_atomic_facts"] + pub["allowed_bridge_facts"]
        }
        for row in edits + foils + se["locality"]:
            require(
                ids.isdisjoint(row["qids"])
                and aliases.isdisjoint(row["all_alias_norms"]),
                "Entity or alias overlap",
            )
            ids.update(row["qids"])
            aliases.update(row["all_alias_norms"])
            qs = row.get(
                "eval_paraphrases", row.get("eval_questions", [row.get("question")])
            )
            require(
                not public_q.intersection(map(normalize_entity, qs)),
                "Held-out question in public atoms",
            )
        for e in edits:
            orig, new = e["orig_triples"], e["new_triples"]
            for edges in (orig, new):
                require(
                    len(edges) == 2 and edges[0][2] == edges[1][0],
                    "Disconnected consequence",
                )
            require(
                e["qids"] == sorted({q for t in orig + new for q in (t[0], t[2])}),
                "Incorrect graph footprint",
            )
            require(
                e["subject_qid"] == orig[0][0] == new[0][0]
                and e["old_answer_qid"] == orig[1][2]
                and e["new_answer_qid"] == new[1][2]
                and e["old_answer_qid"] != e["new_answer_qid"],
                "Endpoint mismatch",
            )
            dreams = generic_rem_dream_templates(
                e["subject"],
                _relation_info(e["relation_pair"][0])["label"],
                _relation_info(e["relation_pair"][1])["label"],
            )
            require(
                set(map(normalize_entity, dreams)).isdisjoint(
                    map(normalize_entity, e["eval_paraphrases"])
                ),
                "Held-out form equals a training template",
            )
            if "wikidata_terms" in bundle and e["stratum"] == "temporal":
                term = effective_term(
                    new[e["edited_hop"]], bundle["wikidata_terms"]["rows"]
                )
                date = (
                    term["start"][: 10 if int(term["sp"]) >= 11 else 7]
                    if term
                    else None
                )
                require(
                    date and date == e.get("documented_effective_start"),
                    "Unverified temporal start date",
                )
            require(
                e["snapshot_months"]
                == (["2021-04", "2023-04"] if e["stratum"] == "temporal" else []),
                "Snapshot months",
            )
        for i, (e, f) in enumerate(zip(edits, foils, strict=True)):
            common = sorted(set(types[e["subject_qid"]]) & set(types[f["subject_qid"]]))
            require(
                f["matched_origin"] == i and common and common == f["shared_p31"],
                "Foil type mismatch",
            )
            require(
                len(e["eval_paraphrases"])
                == len(set(map(normalize_entity, e["eval_paraphrases"])))
                == 2,
                "Paraphrase count",
            )
            require(
                len(f["eval_questions"])
                == len(set(map(normalize_entity, f["eval_questions"])))
                == 2,
                "Foil questions",
            )
            require(
                not set(map(normalize_entity, e["new_answer_aliases"]))
                & set(map(normalize_entity, e["old_answer_aliases"])),
                "Answer collision",
            )
    require(
        s["unique_qids_total"] == len(ids)
        and s["unique_entity_alias_norms_total"] == len(aliases)
        and s["total_test_edits"]
        == sum(len(b["sealed_eval"]["edits"]) for b in blocks[1:]),
        "Incorrect component or item totals",
    )
    public_forms = {
        template_family(form)
        for b in blocks
        for form in public_templates(b["public_input"])
    }
    require(
        all(
            template_family(form) not in public_forms
            for b in blocks
            for form in eval_templates(b["sealed_eval"])
        ),
        "Scorer surface template shared with public atoms or router probes",
    )
    if "wikidata_terms" in bundle:
        terms = bundle["wikidata_terms"]
        require(
            terms["rows_sha256"] == digest(terms["rows"]),
            "Temporal qualifier digest mismatch",
        )
    if "scoring_names" in bundle:
        from copy import deepcopy

        audit = bundle["scoring_names"]
        names = audit["wikidata"]
        require(audit["sha256"] == digest(names), "Reference names hash mismatch")
        replay = deepcopy(blocks)
        fields = list(answer_fields(replay))
        require(len(audit["decisions"]) == len(fields), "Incomplete alias decisions")
        for (_, dest, field, qid), record in zip(
            fields, audit["decisions"], strict=True
        ):
            require(
                record["qid"] == qid
                and record["field"] == field
                and dest[field] == record["scored_names"]
                and record["source_names"]
                and record["source_names"][0] == dest[field][0],
                "Scored alias field mismatch",
            )
            dest[field] = record["source_names"]
        require(
            corroborate_answers(replay, names) == audit,
            "Alias decision replay mismatch",
        )
    if "snapshot_audit" in bundle:
        records = bundle["snapshot_audit"]["edges"]
        require(
            bundle["snapshot_audit"] == archive_history(bundle, records),
            "Historical evidence or coverage mismatch",
        )
    for name, outcomes in bundle["case_ids_by_edit_outcome"].items():
        terminal = [
            case
            for group in bundle["eligible_unselected_by_final_graph"][name].values()
            for case in group
        ]
        require(
            sorted(terminal) == outcomes["eligible_unselected"],
            "Unselected case dispositions disagree",
        )
        ledger = bundle["attrition"][name]
        cases = [cid for values in outcomes.values() for cid in values]
        require(
            len(cases) == len(set(cases)) == ledger["raw"],
            "Overlapping or missing case decisions",
        )
        expected = {
            **ledger["rejected"],
            "eligible_unselected": ledger["eligible_unselected"],
            "selected_edits": ledger["selected_edits"],
        }
        if "excluded_without_active_dated_target_term" in ledger:
            expected["without_active_dated_target_term"] = ledger[
                "excluded_without_active_dated_target_term"
            ]
        require(
            {key: len(v) for key, v in outcomes.items()} == expected,
            "Case-level attrition mismatch",
        )
    for info in bundle["attrition"].values():
        require(
            info["eligible_unselected"] + info["selected_edits"]
            == info["eligible_for_packing"]
            and info["eligible_for_packing"]
            + info.get("excluded_without_active_dated_target_term", 0)
            == info["passed_chain_filter"],
            "Packing attrition conservation",
        )
        require(
            info["raw"] == sum(info["rejected"].values()) + info["passed_chain_filter"],
            "Attrition conservation",
        )


def verify_production(bundle):
    verify_sealed_blocks(bundle)
    sources = [s["name"] for s in bundle["upstream_sources"]]
    official_sets = (
        [s["name"] for s in REMASTERED_SOURCES.values()],
        [s["name"] for s in PRINCETON_SOURCES.values()]
        + [REMASTERED_SOURCES["CF9k"]["name"]],
    )
    if sources not in official_sets:
        raise ValueError("Unrecognized production source combination")
    s = bundle["summary"]
    if (
        s["n_test_blocks"],
        s["temporal_per_block"],
        s["counterfactual_per_block"],
        s["locality_per_block"],
    ) != (8, 6, 6, 12):
        raise ValueError("Unexpected production block dimensions")
    if "wikidata_terms" not in bundle:
        raise ValueError("Missing dated temporal statements")
    if (
        sources == official_sets[0]
        and bundle["wikidata_terms"]["rows_sha256"]
        != "6e45a539db78e4458d28a5b33e98c162d667b3a400324a087edcaea0f94e4267"
    ):
        raise ValueError("Frozen effective-date evidence pin mismatch")
    if "snapshot_audit" not in bundle or "scoring_names" not in bundle:
        raise ValueError("Missing historical revision evidence or scoring-name audit")
    if (
        sources == official_sets[0]
        and bundle["seed"] == 20260417
        and bundle["scoring_names"]["sha256"]
        != "9dca2dcc580a5c2f12d615839ab66e1fe43748af6fb41abeb56ce67cfa668e93"
    ):
        raise ValueError("Frozen scoring-name evidence pin mismatch")
    for block in bundle["blocks"]:
        for e in block["sealed_eval"]["edits"]:
            if e["source_split"] != sources[int(e["stratum"] == "counterfactual")]:
                raise ValueError("Non-primary source supplied an edit")
    if (
        sources == official_sets[0]
        and bundle["seed"] == 20260417
        and bundle["seal_sha256"]
        != "3d5d2bfb3be00281425ab5254348f658cb226842aae752089cae3372cae7be05"
    ):
        raise ValueError("Frozen official experiment seal mismatch")


def _make_synthetic_raw_row(
    idx: int, *, stratum: str, edited_hop: int = 1
) -> dict[str, Any]:
    """Synthetic MQuAKE-Remastered-schema row strictly for fast offline `--self-test`."""
    tag = f"{stratum[:3]}{idx:03d}"
    a = f"OrgAlpha {tag}"
    b_old = f"CityBeta {tag}"
    b_new = f"CityGamma {tag}" if edited_hop == 0 else b_old
    c_old = f"LeaderOld {tag}"
    c_new = f"LeaderNew {tag}"
    qa_id = f"Q1{idx:05d}{0 if stratum == 'temporal' else 5}"
    qb_old_id = f"Q2{idx:05d}{0 if stratum == 'temporal' else 5}"
    qb_new_id = (
        f"Q3{idx:05d}{0 if stratum == 'temporal' else 5}"
        if edited_hop == 0
        else qb_old_id
    )
    qc_old_id = f"Q4{idx:05d}{0 if stratum == 'temporal' else 5}"
    qc_new_id = f"Q5{idx:05d}{0 if stratum == 'temporal' else 5}"

    if edited_hop == 0:
        rw = {
            "prompt": "The headquarters of {} is located in",
            "question": f"Which city is the headquarters of {a} located in?",
            "relation_id": "P159",
            "subject": a,
            "target_true_id": qb_old_id,
            "target_true_str": b_old,
            "target_new_id": qb_new_id,
            "target_new_str": b_new,
        }
    else:
        rw = {
            "prompt": "The name of the current head of the {} government is",
            "question": f"What is the name of the current head of the {b_new} government?",
            "relation_id": "P6",
            "subject": b_new,
            "target_true_id": qc_old_id,
            "target_true_str": c_old,
            "target_new_id": qc_new_id,
            "target_new_str": c_new,
        }
    return {
        "case_id": idx + (10000 if stratum == "counterfactual" else 1),
        "questions": [
            f"Who leads the municipal government of the city housing {a}?",
            f"Which mayor governs the headquarters city of {a}?",
        ],
        "answer": c_old,
        "answer_alias": [f"Mayor {c_old}"],
        "new_answer": c_new,
        "new_answer_alias": [f"Mayor {c_new}"],
        "single_hops": [
            {
                "question": f"Which city is the headquarters of {a} located in?",
                "cloze": f"{a} is in",
                "answer": b_old,
                "answer_alias": [],
            },
            {
                "question": f"What is the name of the current head of the {b_old} government?",
                "cloze": f"Head of {b_old}",
                "answer": c_old,
                "answer_alias": [],
            },
        ],
        "new_single_hops": [
            {
                "question": f"Which city is the headquarters of {a} located in?",
                "cloze": f"{a} is in",
                "answer": b_new,
                "answer_alias": [],
            },
            {
                "question": f"What is the name of the current head of the {b_new} government?",
                "cloze": f"Head of {b_new}",
                "answer": c_new,
                "answer_alias": [],
            },
        ],
        "requested_rewrite": [rw],
        "orig_triples": [[qa_id, "P159", qb_old_id], [qb_old_id, "P6", qc_old_id]],
        "orig_triples_labeled": [
            [a, "headquarters location", b_old],
            [b_old, "head of government", c_old],
        ],
        "new_triples": [[qa_id, "P159", qb_new_id], [qb_new_id, "P6", qc_new_id]],
        "new_triples_labeled": [
            [a, "headquarters location", b_new],
            [b_new, "head of government", c_new],
        ],
        "edit_triples": [
            [qa_id, "P159", qb_new_id]
            if edited_hop == 0
            else [qb_new_id, "P6", qc_new_id]
        ],
    }


def self_test() -> int:
    print(
        "=== WONM v2 Self-Test: Sealed MQuAKE Block Builder (`prepare_mquake_blocks.py`) ==="
    )

    # [1/4] Alias sanitization & entity normalization
    al = sanitize_aliases(
        "United Kingdom", ["UK", "🇬🇧", "X", "The U.K.", "uk", "Great Britain"]
    )
    assert al[0] == "United Kingdom" and "UK" in al and "Great Britain" in al
    assert all(normalize_entity(x) != "" and len(normalize_entity(x)) >= 2 for x in al)
    print("  [PASS 1/4] Alias sanitization and entity normalization verified")

    # [2/4] Filtering & attrition logging (broken chain, unchanged answer, multi-edit)
    bad_broken = _make_synthetic_raw_row(900, stratum="temporal")
    bad_broken["new_triples"][1][0] = "Q9999999"
    bad_unchanged = _make_synthetic_raw_row(901, stratum="temporal")
    bad_unchanged["new_answer"] = bad_unchanged["answer"]
    bad_unchanged["new_answer_alias"] = list(bad_unchanged["answer_alias"])
    bad_multi = _make_synthetic_raw_row(902, stratum="counterfactual")
    bad_multi["requested_rewrite"] = [
        bad_multi["requested_rewrite"][0],
        bad_multi["requested_rewrite"][0],
    ]
    good_one = _make_synthetic_raw_row(903, stratum="temporal")
    kept, attr = _filter_2hop_candidates(
        [bad_broken, bad_unchanged, bad_multi, good_one],
        source_name="synthetic",
        stratum="temporal",
    )
    assert len(kept) == 1
    assert attr["broken_chain_continuity"] == 1
    assert attr["unchanged_or_alias_overlap_answer"] == 1
    assert attr["multi_edit_gt1"] == 1
    print("  [PASS 2/4] Strict chain filtering and attrition logging verified")

    # [3/4] Synthetic multi-block sealing, disjointness, and leak detection
    syn_t = [
        _make_synthetic_raw_row(i, stratum="temporal", edited_hop=1) for i in range(40)
    ]
    syn_cf = [
        _make_synthetic_raw_row(i, stratum="counterfactual", edited_hop=(i % 2))
        for i in range(120)
    ]
    synthetic = syn_t + syn_cf
    for j, row in enumerate(synthetic):
        row["questions"] = [f"Case {j} {q}" for q in row["questions"]]
        for hop in row["single_hops"]:
            hop["question"] += f" (fixture {j})"
    bundle = build_sealed_mquake_blocks(
        t_rows=syn_t,
        cf3k_rows=syn_cf,
        types={r["orig_triples"][0][0]: ["Q43229"] for r in synthetic},
        source_meta=[{"name": "fixture-T"}, {"name": "fixture-CF"}],
        n_test_blocks=2,
        n_temporal_per_block=4,
        n_cf_per_block=4,
        n_locality_per_block=6,
        seed=42,
    )
    assert len(bundle["blocks"]) == 3
    assert bundle["summary"]["total_test_edits"] == 16
    # Verify tamper detection catches leaked eval paraphrase
    tampered = json.loads(json.dumps(bundle))
    tampered["blocks"][1]["public_input"]["changed_atomic_facts"][0]["question"] = (
        tampered["blocks"][1]["sealed_eval"]["edits"][0]["eval_paraphrases"][0]
    )
    tampered["seal_sha256"] = digest(
        {k: v for k, v in tampered.items() if k != "seal_sha256"}
    )
    try:
        verify_sealed_blocks(tampered)
        raise RuntimeError(
            "verify_sealed_blocks failed to reject eval paraphrase leakage"
        )
    except ValueError:
        pass
    print(
        "  [PASS 3/4] Connected-component disjointness, sealing, and leak-trap verified"
    )

    # [4/4] Verify the same pinned artifact consumed by the real runner.
    if not DEFAULT_OUT_PATH.is_file():
        raise FileNotFoundError(
            "Build the official sealed artifact before running the full self-test"
        )
    live = json.loads(DEFAULT_OUT_PATH.read_text(encoding="utf-8"))
    verify_production(live)
    print(
        f"  [PASS 4/4] Official archive verified (96 test edits, {live['summary']['unique_qids_total']} disjoint QIDs)"
    )
    print("=== SELF-TEST PASS (4/4) ===")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build sealed disjoint real-world MQuAKE blocks for WONM v2 Wave 6B"
    )
    ap.add_argument(
        "--self-test", action="store_true", help="Run fast offline 4/4 self-test."
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="Verify existing sealed JSON on disk without downloading.",
    )
    ap.add_argument(
        "--refresh-revisions",
        action="store_true",
        help="Resolve historical evidence using the revision cache",
    )
    ap.add_argument(
        "--source", choices=("remastered", "princeton"), default="remastered"
    )
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--seed", type=int, default=20260417)
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    if args.check:
        if not args.out.is_file():
            print(f"[MISSING] Sealed MQuAKE blocks not found at {args.out}")
            return 2
        bundle = json.loads(args.out.read_text(encoding="utf-8"))
        verify_production(bundle)
        print(
            "Verified seal, official block dimensions, type matches and dev/test isolation",
            bundle["seal_sha256"],
        )
        return 0

    if args.source == "remastered":
        t_rows, t_meta = _load_remastered_split("T", args.cache_dir)
        cf3_rows, cf3_meta = _load_remastered_split("CF3k", args.cache_dir)
        cf9_rows, cf9_meta = _load_remastered_split("CF9k", args.cache_dir)
        source_meta = [t_meta, cf3_meta, cf9_meta]
    else:
        t_rows, t_meta = _load_princeton_split("T", args.cache_dir)
        cf3_rows, cf3_meta = _load_princeton_split("CF3k", args.cache_dir)
        # Only the primary CF3k and T files supply edited origins. The wider
        # ancillary pool makes P31-matched foils feasible across all nine blocks.
        cf9_rows, cf9_meta = _load_remastered_split("CF9k", args.cache_dir)
        source_meta = [t_meta, cf3_meta, cf9_meta]

    evidence_source = args.out if args.out.is_file() else DEFAULT_OUT_PATH
    bundle = build_sealed_mquake_blocks(
        t_rows=t_rows,
        cf3k_rows=cf3_rows,
        cf9k_rows=cf9_rows,
        source_meta=source_meta,
        transition_terms=load_transition_terms(t_rows, args.cache_dir, evidence_source),
        types=load_types(
            t_rows + cf3_rows + (cf9_rows or []), args.cache_dir, evidence_source
        ),
        seed=args.seed,
    )
    names = load_entity_names(bundle["blocks"], args.cache_dir, evidence_source)
    bundle["scoring_names"] = corroborate_answers(bundle["blocks"], names)
    bundle["summary"]["unique_entity_alias_norms_total"] = len(
        {
            value
            for b in bundle["blocks"]
            for rows in b["sealed_eval"].values()
            for row in rows
            for value in row["all_alias_norms"]
        }
    )
    existing = (
        json.loads(evidence_source.read_text()) if evidence_source.is_file() else {}
    )
    prior = existing.get("snapshot_audit", {}).get("edges")
    if (
        prior is None
        or args.refresh_revisions
        or existing.get("blocks") != bundle["blocks"]
    ):
        prior = revision_evidence(bundle["blocks"], args.cache_dir / "revisions")
    bundle["snapshot_audit"] = archive_history(bundle, prior)
    bundle["seal_sha256"] = digest(
        {k: v for k, v in bundle.items() if k != "seal_sha256"}
    )
    verify_production(bundle)
    _atomic_write_json(args.out, bundle)
    args.out.chmod(0o644)
    print(
        "Wrote",
        args.out.name,
        bundle["seal_sha256"],
        bundle["summary"],
        bundle["attrition"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
