#!/usr/bin/env python3
"""
Zero-Mutation NeurIPS / arXiv / Zenodo v2 Submission Bundle Gate for WONM v2.

Programmatically verifies every release-readiness gate across `wonm-v2/` without
creating or modifying any file on disk (Python standard library only):
  (a) Every `\\includegraphics` target in `paper/main.tex` exists as both `.pdf`
      and `.png` inside `wonm-v2/figures/`.
  (b) Every `\\cite*` key in `paper/main.tex` resolves in `paper/refs.bib` with
      zero missing/undefined citations.
  (c) Zero broken relative links across `README.md`, `REPRODUCIBILITY.md`,
      `EXECUTIVE_SUMMARY.md`, and `docs/index.html` (plus live project-page parity).
  (d) Exact line-numbered inventory of any remaining `\\pending{...}` macros in
      `paper/main.tex` (informational by default; pass `--require-zero-pending`
      for final camera-ready freeze).
  (e) Frozen v1.0.0 release isolation (`releases/wonm/` git-clean and untouched).
  (f) `ARTIFACT_MANIFEST.json` 100% SHA-256 parity across all `results/*.json`.
  (g) `16/16` programmatic NeurIPS Paper Checklist PASS.
  (h) `0` sanitizer violations across the entire public file set + `docs/index.html`.

Usage:
  python3 wonm-v2/verify_submission_bundle.py
  python3 wonm-v2/verify_submission_bundle.py --json
  python3 wonm-v2/verify_submission_bundle.py --require-zero-pending
  python3 wonm-v2/verify_submission_bundle.py --verify-anon-pdfs
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_project_page as bpp  # noqa: E402
import check_neurips_checklist as cnc  # noqa: E402
import export_camera_ready as ecr  # noqa: E402


def _strip_tex_comments(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in tex.splitlines())


def check_paper_figures(wonm_dir: Path) -> dict[str, Any]:
    tex_path = wonm_dir / "paper" / "main.tex"
    figures_dir = (wonm_dir / "figures").resolve()
    if not tex_path.exists():
        return {"passed": False, "error": "paper/main.tex missing", "total_referenced": 0}

    clean = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    refs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean)
    unique_refs = list(dict.fromkeys(r.strip() for r in refs if r.strip()))

    missing_pdf: list[str] = []
    missing_png: list[str] = []
    outside_figures: list[str] = []
    for ref in unique_refs:
        resolved = (tex_path.parent / ref).resolve()
        stem = resolved.with_suffix("")
        pdf_p = stem.with_suffix(".pdf")
        png_p = stem.with_suffix(".png")
        if figures_dir not in pdf_p.parents:
            outside_figures.append(ref)
        if not pdf_p.exists():
            missing_pdf.append(ref)
        if not png_p.exists():
            missing_png.append(ref)

    passed = (
        len(unique_refs) > 0
        and not missing_pdf
        and not missing_png
        and not outside_figures
    )
    return {
        "passed": passed,
        "total_referenced": len(unique_refs),
        "figures": unique_refs,
        "missing_pdf": missing_pdf,
        "missing_png": missing_png,
        "outside_figures_dir": outside_figures,
    }


def check_paper_citations(wonm_dir: Path) -> dict[str, Any]:
    tex_path = wonm_dir / "paper" / "main.tex"
    bib_path = wonm_dir / "paper" / "refs.bib"
    if not tex_path.exists() or not bib_path.exists():
        return {"passed": False, "error": "paper/main.tex or paper/refs.bib missing"}

    clean = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    bib_text = bib_path.read_text(encoding="utf-8")

    bib_keys: set[str] = set()
    for etype, key in re.findall(r"@([A-Za-z]+)\s*\{\s*([^,\s]+)\s*,", bib_text):
        if etype.lower() not in {"comment", "preamble", "string"}:
            bib_keys.add(key.strip())

    cite_keys: set[str] = set()
    for grp in re.findall(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", clean):
        for k in grp.split(","):
            ks = k.strip()
            if ks:
                cite_keys.add(ks)

    missing = sorted(cite_keys - bib_keys)
    unused = sorted(bib_keys - cite_keys)
    return {
        "passed": (len(cite_keys) > 0) and (len(missing) == 0),
        "cited_count": len(cite_keys),
        "bib_entry_count": len(bib_keys),
        "missing_citations": missing,
        "unused_bib_entries": unused,
    }


def check_public_links(wonm_dir: Path) -> dict[str, Any]:
    targets = ("README.md", "REPRODUCIBILITY.md", "EXECUTIVE_SUMMARY.md", "docs/index.html")
    per_file: dict[str, Any] = {}
    all_broken: list[dict[str, str]] = []
    total_checked = 0

    for rel in targets:
        path = wonm_dir / rel
        if not path.exists():
            per_file[rel] = {"exists": False, "checked": 0, "broken": [rel]}
            all_broken.append({"source": rel, "target": rel, "reason": "missing_source_file"})
            continue

        text = path.read_text(encoding="utf-8")
        if rel.endswith(".md"):
            lines: list[str] = []
            in_fence = False
            for ln in text.splitlines():
                if ln.strip().startswith("```"):
                    in_fence = not in_fence
                    continue
                if not in_fence:
                    lines.append(ln)
            links = re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", "\n".join(lines))
        else:
            links = re.findall(r'(?:href|src)="([^"]+)"', text)

        checked = 0
        broken: list[str] = []
        for raw_lk in links:
            lk = raw_lk.strip()
            if not lk or lk.startswith(("http://", "https://", "mailto:", "#")):
                continue
            file_part = lk.split("#", 1)[0].split("?", 1)[0]
            if not file_part:
                continue
            checked += 1
            resolved = (path.parent / file_part).resolve()
            if not resolved.exists():
                broken.append(lk)
                all_broken.append({"source": rel, "target": lk, "reason": "target_not_found"})

        total_checked += checked
        per_file[rel] = {"exists": True, "checked": checked, "broken": broken}

    # Verify docs/index.html matches live programmatic build (zero mutation)
    buf = io.StringIO()
    with redirect_stdout(buf):
        page_parity_rc = bpp.build_project_page(
            wonm_dir=wonm_dir, out_path=wonm_dir / "docs" / "index.html", check=True
        )
    page_up_to_date = page_parity_rc == 0

    return {
        "passed": (len(all_broken) == 0) and page_up_to_date,
        "total_links_checked": total_checked,
        "broken_count": len(all_broken),
        "broken_links": all_broken,
        "docs_index_matches_live_build": page_up_to_date,
        "per_file": per_file,
    }


def audit_pending_macros(wonm_dir: Path, require_zero: bool = False) -> dict[str, Any]:
    tex_path = wonm_dir / "paper" / "main.tex"
    if not tex_path.exists():
        return {"passed": False, "error": "paper/main.tex missing", "count": 0}

    occurrences: list[dict[str, Any]] = []
    all_labels: list[str] = []
    macro_re = re.compile(r"(?<!\\newcommand\{)\\pending\{([^}]*)\}")

    for lineno, raw_line in enumerate(tex_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = re.sub(r"(?<!\\)%.*$", "", raw_line)
        if r"\newcommand{\pending}" in line:
            continue
        found = macro_re.findall(line)
        if found:
            occurrences.append({"line": lineno, "count": len(found), "labels": found})
            all_labels.extend(found)

    unique_labels = sorted(set(all_labels))
    return {
        "passed": (len(all_labels) == 0) if require_zero else True,
        "require_zero": require_zero,
        "count": len(all_labels),
        "lines_with_pending": len(occurrences),
        "unique_label_count": len(unique_labels),
        "unique_labels": unique_labels,
        "by_line": occurrences,
    }


_PAPER_SOURCE_SUFFIXES: frozenset[str] = frozenset({".tex", ".bib", ".sty", ".cls", ".bst", ".cfg", ".def"})
_HOST_TOKEN_STOPWORDS: frozenset[str] = frozenset(
    {
        "localhost",
        "runner",
        "builder",
        "build",
        "local",
        "latex",
        "tectonic",
        "xdvipdfmx",
        "hyperref",
        "anonymous",
        "admin",
        "root",
        "user",
        "users",
        "home",
        "macbook",
        "ubuntu",
        "linux",
        "macos",
        "darwin",
    }
)
_REFERENCES_HEADING_RE = re.compile(r"^(?:\d+\s*)?References(?:\s*\d+)?$")
_PREPRINT_RE = re.compile(r"\bpreprint\b", re.IGNORECASE)
_NEURIPS_2026_FOOTER_RE = re.compile(
    r"Submitted to\s+40th Conference on Neural Information Processing Systems\s*\(NeurIPS 2026\)",
    re.IGNORECASE,
)
_ANON_AUTHORS_RE = re.compile(r"Anonymous\s+Author\(s\)")
_TODO_RE = re.compile(r"\[TODO\]", re.IGNORECASE)
OFFICIAL_NEURIPS_2026_STY_SHA256 = "c3fc2894e83d2517ca18b66741d6c595986d97957dc08ec08bb2125a7ec4555a"
_CHECKLIST_ITEM_PREFIXES: tuple[tuple[int, str], ...] = (
    (1, "Claims"),
    (2, "Limitations"),
    (3, "Theory"),
    (4, "Experimental"),
    (5, "Open access"),
    (6, "Experimental"),
    (7, "Experiment"),
    (8, "Experiments"),
    (9, "Code"),
    (10, "Broader"),
    (11, "Safeguards"),
    (12, "Licenses"),
    (13, "New"),
    (14, "Crowdsourcing"),
    (15, "Institutional"),
    (16, "Declaration"),
)
_RAW_PDF_META_TAG_RE = re.compile(
    r"/(Author|Title|Subject|Keywords|Creator|Producer)\s*\(([^)]{0,400})\)",
    re.DOTALL,
)
_RAW_XMP_TAG_RE = re.compile(
    r"<(?:dc:creator|dc:title|pdf:Producer|xmp:CreatorTool)[^>]*>(.*?)</(?:dc:creator|dc:title|pdf:Producer|xmp:CreatorTool)>",
    re.DOTALL | re.IGNORECASE,
)
_RAW_PDF_URI_RE = re.compile(r"/URI\s*\(([^)]{1,500})\)")


def _extract_pdf_pages_and_metadata(pdf_path: Path) -> dict[str, Any]:
    """
    Inspect a compiled PDF binary directly using lazy pypdf (when installed),
    plus pdftotext/pdfinfo fallback and raw PDF Info/XMP/URI stream scanning.
    """
    pages: list[str] = []
    extractor = "none"
    metadata_entries: dict[str, str] = {}
    link_uris: list[str] = []

    # 1. Preferred binary reader: lazy pypdf (keeps module import pure-stdlib)
    try:
        import logging

        import pypdf  # type: ignore[import-not-found]

        logging.getLogger("pypdf").setLevel(logging.ERROR)
        reader = pypdf.PdfReader(str(pdf_path))
        pages = [(p.extract_text() or "") for p in reader.pages]
        extractor = "pypdf"
        raw_meta = reader.metadata
        if raw_meta:
            for k, v in raw_meta.items():
                metadata_entries[f"pypdf:{k}"] = str(v)
        xmp = getattr(reader, "xmp_metadata", None)
        if xmp is not None:
            for attr in ("dc_creator", "dc_title", "pdf_producer", "xmp_creator_tool"):
                val = getattr(xmp, attr, None)
                if val:
                    metadata_entries[f"xmp:{attr}"] = str(val)
        for pg in reader.pages:
            annots = pg.get("/Annots")
            if not annots:
                continue
            try:
                annot_list = annots.get_object() if hasattr(annots, "get_object") else annots
            except Exception:
                continue
            for annot_ref in annot_list:
                try:
                    annot = annot_ref.get_object() if hasattr(annot_ref, "get_object") else annot_ref
                    act = annot.get("/A")
                    if act is None:
                        continue
                    act_obj = act.get_object() if hasattr(act, "get_object") else act
                    uri = act_obj.get("/URI")
                    if uri:
                        u_str = str(uri).strip()
                        if u_str and u_str not in link_uris:
                            link_uris.append(u_str)
                except Exception:
                    continue
    except Exception:
        pass

    # 2. Fallback page text extraction via pdftotext if pypdf unavailable
    pdftotext_bin = shutil.which("pdftotext")
    if not pages and pdftotext_bin:
        proc = subprocess.run(
            [pdftotext_bin, str(pdf_path), "-"],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        if proc.returncode == 0:
            raw_pages = proc.stdout.split("\x0c")
            if raw_pages and not raw_pages[-1].strip():
                raw_pages = raw_pages[:-1]
            pages = raw_pages
            extractor = "pdftotext"

    # 3. Supplementary metadata check via pdfinfo when installed
    pdfinfo_bin = shutil.which("pdfinfo")
    if pdfinfo_bin:
        proc_info = subprocess.run(
            [pdfinfo_bin, str(pdf_path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if proc_info.returncode == 0:
            for ln in proc_info.stdout.splitlines():
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    metadata_entries[f"pdfinfo:{k.strip()}"] = v.strip()

    # 4. Direct raw PDF binary Info/XMP/URI scan (always active, pure stdlib)
    raw_bytes = pdf_path.read_bytes()
    raw_latin = raw_bytes.decode("latin-1", errors="ignore")
    for idx, (tag, val) in enumerate(_RAW_PDF_META_TAG_RE.findall(raw_latin)):
        metadata_entries[f"raw_info:{tag}_{idx}"] = val
    for idx, val in enumerate(_RAW_XMP_TAG_RE.findall(raw_latin)):
        metadata_entries[f"raw_xmp:{idx}"] = val
    for raw_uri in _RAW_PDF_URI_RE.findall(raw_latin):
        u_clean = raw_uri.replace("\\(", "(").replace("\\)", ")").strip()
        if u_clean and u_clean not in link_uris:
            link_uris.append(u_clean)

    return {
        "extractor": extractor,
        "page_count": len(pages),
        "pages": pages,
        "metadata": metadata_entries,
        "links": link_uris,
    }


def _find_references_page(pages: Sequence[str]) -> int | None:
    """Return 1-indexed page number where standalone References heading begins."""
    for p_idx, page_text in enumerate(pages, start=1):
        for raw_ln in page_text.splitlines():
            if _REFERENCES_HEADING_RE.match(raw_ln.strip()):
                return p_idx
    return None


def _first_content_line(page_text: str) -> str:
    """Return the first non-empty non-line-number content line on a page."""
    for raw_ln in page_text.splitlines():
        s = raw_ln.strip()
        if not s or re.fullmatch(r"\d+", s):
            continue
        return s
    return ""


def _check_page1_review_line_numbers(page1_text: str) -> bool:
    """Detect NeurIPS review line numbers (lineno margin indices) on Page 1."""
    found_nums: set[int] = set()
    for raw_ln in page1_text.splitlines():
        s = raw_ln.strip()
        if not s:
            continue
        if re.fullmatch(r"\d{1,2}", s):
            n = int(s)
            if 1 <= n <= 50:
                found_nums.add(n)
            continue
        m_end = re.search(r"(?<=\D)(\d{1,2})$", s)
        if m_end:
            n = int(m_end.group(1))
            if 1 <= n <= 50:
                found_nums.add(n)
        m_start = re.match(r"^(\d{1,2})\s+\D", s)
        if m_start:
            n = int(m_start.group(1))
            if 1 <= n <= 50:
                found_nums.add(n)
    return len(found_nums) >= 10 and {1, 2, 3, 4, 5}.issubset(found_nums)


def _check_official_neurips_checklist(pages: Sequence[str]) -> dict[str, Any]:
    """Verify official 16-question NeurIPS Paper Checklist presence and 0 TODOs."""
    start_idx: int | None = None
    for idx, pg in enumerate(pages):
        if "NeurIPS Paper Checklist" in pg:
            start_idx = idx
            break
    if start_idx is None:
        return {
            "present": False,
            "start_page": None,
            "questions_found": 0,
            "missing_questions": [k for k, _ in _CHECKLIST_ITEM_PREFIXES],
            "todo_count": 0,
            "passed": False,
        }
    blob = "\n".join(pages[start_idx:])
    missing: list[int] = []
    pos = 0
    for q_num, prefix in _CHECKLIST_ITEM_PREFIXES:
        m = re.search(rf"\b{q_num}\.\s+{re.escape(prefix)}", blob[pos:], re.IGNORECASE)
        if m is None:
            missing.append(q_num)
        else:
            pos += m.end()
    todos = _TODO_RE.findall(blob)
    passed = (len(missing) == 0) and (len(todos) == 0)
    return {
        "present": True,
        "start_page": start_idx + 1,
        "questions_found": 16 - len(missing),
        "missing_questions": missing,
        "todo_count": len(todos),
        "passed": passed,
    }


def _extract_pdf_extra_leak_terms(wonm_dir: Path) -> tuple[list[str], list[str]]:
    """
    Dynamically discover identifying predecessor titles (from paper/refs.bib)
    and repository URLs (from pyproject.toml / README.md) without embedding
    personal literals in source code.
    """
    forbidden_titles: list[str] = []
    forbidden_urls: list[str] = []

    bib_path = wonm_dir / "paper" / "refs.bib"
    if bib_path.is_file():
        bib_text = bib_path.read_text(encoding="utf-8", errors="ignore")
        m_entry = re.search(r"@misc\{wonmv1\s*,(.*?)\n\}", bib_text, re.DOTALL)
        if m_entry:
            m_title = re.search(r"title\s*=\s*\{(.+?)\}\s*,", m_entry.group(1), re.DOTALL)
            if m_title:
                cleaned = re.sub(r"[{}]", "", m_title.group(1))
                cleaned = re.sub(r"\s+", " ", cleaned).strip()
                if len(cleaned) >= 12 and cleaned not in forbidden_titles:
                    forbidden_titles.append(cleaned)
                if ":" in cleaned:
                    sub = cleaned.split(":", 1)[1].strip()
                    if len(sub) >= 12 and sub not in forbidden_titles:
                        forbidden_titles.append(sub)

    for rel in ("pyproject.toml", "README.md"):
        fp = wonm_dir / rel
        if not fp.is_file():
            continue
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        for m_url in re.finditer(r"https?://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", txt, re.IGNORECASE):
            repo_slug = m_url.group(1).rstrip("/.)],\"'")
            if repo_slug.lower().startswith(("anonymous", "example")):
                continue
            cand = f"github.com/{repo_slug}"
            if cand not in forbidden_urls:
                forbidden_urls.append(cand)
            owner = repo_slug.split("/", 1)[0]
            if len(owner) >= 4 and owner.lower() not in _HOST_TOKEN_STOPWORDS:
                owner_url = f"github.com/{owner}"
                if owner_url not in forbidden_urls:
                    forbidden_urls.append(owner_url)
    return forbidden_titles, forbidden_urls


def _audit_compiled_pdf_binary(
    pdf_path: Path,
    identities: dict[str, list[str]],
    *,
    path_markers: Sequence[str],
    host_tokens: Sequence[str],
    forbidden_titles: Sequence[str] = (),
    forbidden_urls: Sequence[str] = (),
    required_ref_page: int | None,
    enforce_neurips_submission: bool = False,
) -> dict[str, Any]:
    """Audit a compiled PDF binary across all pages, metadata, link annotations, boundary, and NeurIPS format."""
    pdf_sha256 = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    parsed = _extract_pdf_pages_and_metadata(pdf_path)
    pages = parsed["pages"]
    if not pages:
        return {
            "passed": False,
            "compiled": True,
            "pdf_sha256": pdf_sha256,
            "error": "unable to extract PDF text (neither pypdf nor pdftotext available)",
        }

    page1 = pages[0]
    has_anonymous = bool(re.search(r"\banonymous\b", page1, re.IGNORECASE))
    has_anon_authors = bool(_ANON_AUTHORS_RE.search(page1))
    page1_leaks = _scan_text_for_identity_leaks(
        page1,
        identities,
        check_preprint=True,
        path_markers=path_markers,
        host_tokens=host_tokens,
        forbidden_titles=forbidden_titles,
        forbidden_urls=forbidden_urls,
    )
    page1_line_numbers = _check_page1_review_line_numbers(page1)
    page1_neurips_footer = bool(_NEURIPS_2026_FOOTER_RE.search(page1))
    if enforce_neurips_submission:
        page1_passed = (
            has_anonymous
            and has_anon_authors
            and page1_line_numbers
            and page1_neurips_footer
            and (len(page1_leaks) == 0)
        )
    else:
        page1_passed = has_anonymous and (len(page1_leaks) == 0)

    # Whole-document anonymity scan across EVERY compiled page (1..N)
    all_pages_leaks: dict[str, list[str]] = {}
    for p_idx, pg_text in enumerate(pages, start=1):
        leaks = (
            page1_leaks
            if p_idx == 1
            else _scan_text_for_identity_leaks(
                pg_text,
                identities,
                check_preprint=False,
                path_markers=path_markers,
                host_tokens=host_tokens,
                forbidden_titles=forbidden_titles,
                forbidden_urls=forbidden_urls,
            )
        )
        if leaks:
            all_pages_leaks[str(p_idx)] = leaks
    all_pages_passed = len(all_pages_leaks) == 0

    # External link annotation URI scan across the entire PDF
    links = parsed.get("links") or []
    link_leaks: dict[str, list[str]] = {}
    for uri in links:
        leaks = _scan_text_for_identity_leaks(
            uri,
            identities,
            check_preprint=False,
            path_markers=path_markers,
            host_tokens=host_tokens,
            forbidden_titles=forbidden_titles,
            forbidden_urls=forbidden_urls,
        )
        if leaks:
            link_leaks[uri] = leaks
    links_passed = len(link_leaks) == 0

    meta_leaks: dict[str, list[str]] = {}
    for m_key, m_val in parsed["metadata"].items():
        leaks = _scan_text_for_identity_leaks(
            m_val,
            identities,
            check_preprint=False,
            path_markers=path_markers,
            host_tokens=host_tokens,
            forbidden_titles=forbidden_titles,
            forbidden_urls=forbidden_urls,
        )
        if leaks:
            meta_leaks[m_key] = leaks
    # Fail closed if zero metadata entries were extracted
    metadata_passed = (len(parsed["metadata"]) > 0) and (len(meta_leaks) == 0)

    ref_page = _find_references_page(pages)
    ref_first_line: str | None = None
    ref_is_first_line = False
    if required_ref_page is not None and 1 <= required_ref_page <= len(pages):
        ref_first_line = _first_content_line(pages[required_ref_page - 1])
        ref_is_first_line = bool(_REFERENCES_HEADING_RE.match(ref_first_line))
        ref_page_passed = (ref_page == required_ref_page) and ref_is_first_line
    elif required_ref_page is None:
        ref_page_passed = True
    else:
        ref_page_passed = False

    checklist_info = _check_official_neurips_checklist(pages) if enforce_neurips_submission else None
    checklist_passed = True if checklist_info is None else bool(checklist_info["passed"])

    target_passed = (
        page1_passed
        and all_pages_passed
        and links_passed
        and metadata_passed
        and ref_page_passed
        and checklist_passed
    )
    out: dict[str, Any] = {
        "passed": target_passed,
        "compiled": True,
        "pdf_sha256": pdf_sha256,
        "extractor": parsed["extractor"],
        "page_count": parsed["page_count"],
        "pdf_bytes": pdf_path.stat().st_size,
        "page1_contains_anonymous": has_anonymous,
        "page1_has_anonymous_authors": has_anon_authors,
        "page1_has_review_line_numbers": page1_line_numbers,
        "page1_has_neurips2026_footer": page1_neurips_footer,
        "page1_leaks": page1_leaks,
        "page1_passed": page1_passed,
        "all_pages_leaks": all_pages_leaks,
        "all_pages_passed": all_pages_passed,
        "link_uris_checked": len(links),
        "link_leaks": link_leaks,
        "links_passed": links_passed,
        "metadata_fields_checked": len(parsed["metadata"]),
        "metadata_leaks": meta_leaks,
        "metadata_passed": metadata_passed,
        "references_page": ref_page,
        "references_first_content_line": ref_first_line,
        "references_is_first_line_of_required_page": ref_is_first_line if required_ref_page is not None else None,
        "required_references_page": required_ref_page,
        "references_page_passed": ref_page_passed,
    }
    if checklist_info is not None:
        out["neurips_checklist"] = checklist_info
    return out


def _collect_runtime_host_tokens(wonm_dir: Path, tmp_root: Path) -> tuple[list[str], list[str]]:
    """
    Collect dynamic machine/path strings to forbid in PDF metadata without
    embedding personal or host literals in source code.
    """
    path_markers: list[str] = []
    for cand in (str(wonm_dir.resolve()), str(Path.home().resolve()), str(tmp_root.resolve())):
        if cand and len(cand) >= 4 and cand not in path_markers:
            path_markers.append(cand)

    host_tokens: list[str] = []
    raw_candidates: list[str] = []
    try:
        hn = socket.gethostname()
        raw_candidates.append(hn)
        if "." in hn:
            raw_candidates.append(hn.split(".", 1)[0])
    except Exception:
        pass
    try:
        raw_candidates.append(getpass.getuser())
    except Exception:
        pass
    try:
        raw_candidates.append(Path.home().name)
    except Exception:
        pass
    env_extra = os.environ.get("WONM_EXTRA_REDACT_TERMS", "")
    if env_extra.strip():
        raw_candidates.extend(x.strip() for x in re.split(r"[,|]", env_extra) if x.strip())

    for tok in raw_candidates:
        cleaned = tok.strip()
        if len(cleaned) >= 4 and cleaned.lower() not in _HOST_TOKEN_STOPWORDS and cleaned not in host_tokens:
            host_tokens.append(cleaned)
    return path_markers, host_tokens


def _scan_text_for_identity_leaks(
    text: str,
    identities: dict[str, list[str]],
    *,
    check_preprint: bool = False,
    path_markers: Sequence[str] = (),
    host_tokens: Sequence[str] = (),
    forbidden_titles: Sequence[str] = (),
    forbidden_urls: Sequence[str] = (),
) -> list[str]:
    """Scan extracted page, link URI, or metadata text for anonymity/path/hostname leaks."""
    leaks: list[str] = []
    flat_text = re.sub(r"\s+", " ", text)
    for full in identities.get("full_names", []):
        if full and re.search(re.escape(full), flat_text, re.IGNORECASE):
            leaks.append(f"author_full_name:{full}")
    for bib_n in identities.get("bibtex_names", []):
        if bib_n and re.search(re.escape(bib_n), flat_text, re.IGNORECASE):
            leaks.append(f"author_bibtex_name:{bib_n}")
    for tok in identities.get("name_tokens", []):
        if tok and re.search(rf"\b{re.escape(tok)}\b", text, re.IGNORECASE):
            leaks.append(f"author_token:{tok}")
    for stem in identities.get("cite_stems", []):
        if stem and re.search(rf"\b{re.escape(stem)}\b", text, re.IGNORECASE):
            leaks.append(f"cite_stem:{stem}")
    for extra in identities.get("extra_terms", []):
        if extra and re.search(rf"\b{re.escape(extra)}\b", text, re.IGNORECASE):
            leaks.append(f"extra_term:{extra}")
    for ftitle in forbidden_titles:
        if ftitle and ftitle.lower() in flat_text.lower():
            leaks.append(f"predecessor_title:{ftitle[:48]}")
    for furl in forbidden_urls:
        if furl and furl.lower() in flat_text.lower():
            leaks.append(f"identifying_repo_url:{furl}")
    if ecr._ORCID_URL_RE.search(text) or ecr._ORCID_ID_RE.search(text):
        leaks.append("orcid_id")
    if ecr._ZENODO_DOI_RE.search(text):
        leaks.append("zenodo_doi")
    if check_preprint and _PREPRINT_RE.search(text):
        leaks.append("preprint_label")
    for p_re_name, p_re in (
        ("mac_home_path", ecr._MAC_HOME_RE),
        ("linux_home_path", ecr._LINUX_HOME_RE),
        ("win_user_path", ecr._WIN_USER_FULL_RE),
        ("win_drive_path", ecr._WIN_DRIVE_ANY_RE),
    ):
        if p_re.search(text):
            leaks.append(p_re_name)
    for pm in path_markers:
        if pm and pm.lower() in text.lower():
            leaks.append("local_workspace_or_home_path")
            break
    for ht in host_tokens:
        if ht and re.search(rf"(?<![A-Za-z0-9]){re.escape(ht)}(?![A-Za-z0-9])", text, re.IGNORECASE):
            leaks.append(f"host_or_user_token:{ht}")
    return list(dict.fromkeys(leaks))


def verify_anonymous_pdfs(
    wonm_dir: Path | None = None,
    *,
    targets: Sequence[tuple[str, int | None]] = (
        ("main_neurips9.tex", 10),
        ("main.tex", None),
    ),
    tectonic_bin: str | None = None,
    check_on_disk_submission_pdf: bool = True,
) -> dict[str, Any]:
    """
    Zero-mutation live anonymous PDF submission verifier.

    Compiles temporary `\\anonymoustrue` copies of `paper/main_neurips9.tex`
    and `paper/main.tex` inside a temporary directory (never touching `paper/`),
    and inspects the distinct on-disk `paper/main_neurips9_anon.pdf` binary
    (when present) directly to verify:
      (a) Page 1 contains ZERO author name, ZERO ORCID, ZERO "preprint", and
          contains "Anonymous" (plus review line numbers, NeurIPS 2026 footer,
          and "Anonymous Author(s)" when `neurips_2026.sty` is present),
      (b) PDF metadata (Info dict, XMP, pdfinfo, raw binary tags) is non-empty
          and contains ZERO identity, ORCID, local path, or hostname strings,
      (c) Live anonymous `main_neurips9.pdf` and on-disk `main_neurips9_anon.pdf`
          have `References` strictly as the FIRST content line of Page 10,
      (d) Unmodified `paper/neurips_2026.sty` SHA-256 matches the official
          NeurIPS 2026 style digest and is loaded in the TeX log,
      (e) Official 16-question NeurIPS Paper Checklist is present with 0 TODOs,
      (f) Exact SHA-256 digest of every verified submission PDF binary is logged.
    """
    root = (wonm_dir or SCRIPT_DIR).resolve()
    paper_dir = root / "paper"
    figures_dir = root / "figures"
    tectonic = tectonic_bin or shutil.which("tectonic")
    if not tectonic:
        return {
            "schema_version": "wonm_v2_anon_pdf_verifier_v1",
            "passed": False,
            "tectonic_available": False,
            "error": "tectonic binary not found in PATH",
            "targets": {},
        }
    if not paper_dir.is_dir():
        return {
            "schema_version": "wonm_v2_anon_pdf_verifier_v1",
            "passed": False,
            "tectonic_available": True,
            "error": f"paper directory missing: {paper_dir}",
            "targets": {},
        }

    identities = ecr.extract_workspace_identities(root)
    forbidden_titles, forbidden_urls = _extract_pdf_extra_leak_terms(root)
    toggle_re = re.compile(r"(?m)^([ \t]*)\\anonymousfalse\b")
    already_anon_re = re.compile(r"(?m)^[ \t]*\\anonymoustrue\b")

    sty_path = paper_dir / "neurips_2026.sty"
    has_official_sty_file = sty_path.is_file()
    sty_sha256 = hashlib.sha256(sty_path.read_bytes()).hexdigest() if has_official_sty_file else None
    sty_sha_matches = (sty_sha256 == OFFICIAL_NEURIPS_2026_STY_SHA256) if has_official_sty_file else None

    target_reports: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="wonm_anon_pdf_") as tmp_str:
        tmp_root = Path(tmp_str)
        tmp_paper = tmp_root / "paper"
        tmp_paper.mkdir(parents=True, exist_ok=True)

        # Copy ONLY TeX/bib/style sources (never stale PDFs/aux/log)
        for src in paper_dir.rglob("*"):
            if src.is_file() and src.suffix.lower() in _PAPER_SOURCE_SUFFIXES:
                rel = src.relative_to(paper_dir)
                dst = tmp_paper / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)

        if figures_dir.is_dir():
            tmp_figs = tmp_root / "figures"
            try:
                tmp_figs.symlink_to(figures_dir, target_is_directory=True)
            except OSError:
                shutil.copytree(figures_dir, tmp_figs)

        path_markers, host_tokens = _collect_runtime_host_tokens(root, tmp_root)

        for tex_name, required_ref_page in targets:
            src_tex = tmp_paper / tex_name
            if not src_tex.is_file():
                target_reports[tex_name] = {
                    "passed": False,
                    "error": f"missing source file paper/{tex_name}",
                }
                continue

            original_tex = src_tex.read_text(encoding="utf-8")
            patched_tex, n_sub = toggle_re.subn(r"\1\\anonymoustrue", original_tex)
            if n_sub == 0 and not already_anon_re.search(original_tex):
                target_reports[tex_name] = {
                    "passed": False,
                    "error": f"could not locate \\anonymousfalse or \\anonymoustrue toggle in paper/{tex_name}",
                }
                continue
            src_tex.write_text(patched_tex, encoding="utf-8")

            proc = subprocess.run(
                [tectonic, "--keep-logs", "--outdir", str(tmp_paper), str(src_tex)],
                cwd=str(tmp_paper),
                capture_output=True,
                text=True,
                check=False,
                timeout=300,
            )
            pdf_path = tmp_paper / f"{src_tex.stem}.pdf"
            if proc.returncode != 0 or not pdf_path.is_file():
                target_reports[tex_name] = {
                    "passed": False,
                    "compiled": False,
                    "returncode": proc.returncode,
                    "stderr_tail": (proc.stderr or proc.stdout)[-800:],
                }
                continue

            is_neurips_target = (tex_name == "main_neurips9.tex") and has_official_sty_file
            audit = _audit_compiled_pdf_binary(
                pdf_path,
                identities,
                path_markers=path_markers,
                host_tokens=host_tokens,
                forbidden_titles=forbidden_titles,
                forbidden_urls=forbidden_urls,
                required_ref_page=required_ref_page,
                enforce_neurips_submission=is_neurips_target,
            )
            if is_neurips_target:
                log_path = tmp_paper / f"{src_tex.stem}.log"
                log_text = log_path.read_text(encoding="utf-8", errors="ignore") if log_path.is_file() else ""
                sty_loaded = "neurips_2026.sty" in log_text
                audit["neurips_2026_sty_sha256"] = sty_sha256
                audit["neurips_2026_sty_sha256_matches_official"] = sty_sha_matches
                audit["neurips_2026_sty_loaded_in_log"] = sty_loaded
                audit["passed"] = bool(audit["passed"]) and bool(sty_sha_matches) and sty_loaded
            target_reports[tex_name] = audit

        # Distinct on-disk submission binary check (`paper/main_neurips9_anon.pdf`)
        on_disk_anon_pdf = paper_dir / "main_neurips9_anon.pdf"
        if check_on_disk_submission_pdf and on_disk_anon_pdf.is_file():
            disk_audit = _audit_compiled_pdf_binary(
                on_disk_anon_pdf,
                identities,
                path_markers=path_markers,
                host_tokens=host_tokens,
                forbidden_titles=forbidden_titles,
                forbidden_urls=forbidden_urls,
                required_ref_page=10,
                enforce_neurips_submission=has_official_sty_file,
            )
            if has_official_sty_file:
                disk_audit["neurips_2026_sty_sha256"] = sty_sha256
                disk_audit["neurips_2026_sty_sha256_matches_official"] = sty_sha_matches
                disk_audit["passed"] = bool(disk_audit["passed"]) and bool(sty_sha_matches)
            target_reports["main_neurips9_anon.pdf (on-disk)"] = disk_audit

    overall = bool(target_reports) and all(bool(r.get("passed")) for r in target_reports.values())
    return {
        "schema_version": "wonm_v2_anon_pdf_verifier_v1",
        "passed": overall,
        "tectonic_available": True,
        "tectonic_bin": tectonic,
        "neurips_2026_sty_sha256": sty_sha256,
        "neurips_2026_sty_sha256_matches_official": sty_sha_matches,
        "targets_passed": sum(1 for r in target_reports.values() if r.get("passed")),
        "targets_total": len(target_reports),
        "targets": target_reports,
    }


def _print_anon_pdf_report(report: dict[str, Any]) -> None:
    print("======================================================================")
    print(" WONM v2 Live Anonymous PDF Submission Verifier (Zero-Mutation)")
    print("======================================================================")
    if not report.get("tectonic_available"):
        print(f"  [FAIL] tectonic unavailable: {report.get('error')}")
        print("======================================================================")
        return
    if report.get("neurips_2026_sty_sha256"):
        print(
            f"  neurips_2026.sty SHA-256: {report['neurips_2026_sty_sha256']} "
            f"(official_match={report.get('neurips_2026_sty_sha256_matches_official')})"
        )
    for tex_name, info in report.get("targets", {}).items():
        st = "PASS" if info.get("passed") else "FAIL"
        if not info.get("compiled"):
            print(f"  [{st}] paper/{tex_name:<32s} | compile error: {info.get('error') or info.get('returncode')}")
            continue
        req = info.get("required_references_page")
        first_s = (
            f" first_line={info.get('references_is_first_line_of_required_page')}"
            if req is not None
            else ""
        )
        ref_str = f"refs_p={info.get('references_page')}" + (f" (req p{req}{first_s})" if req is not None else "")
        chk = info.get("neurips_checklist")
        chk_str = (
            f" | checklist={chk['questions_found']}/16 todos={chk['todo_count']}"
            if isinstance(chk, dict)
            else ""
        )
        print(
            f"  [{st}] paper/{tex_name:<32s} | {info.get('page_count')} pp ({info.get('extractor')}) | "
            f"p1_anon={info.get('page1_contains_anonymous')} lineno={info.get('page1_has_review_line_numbers')} "
            f"footer={info.get('page1_has_neurips2026_footer')} all_pg_leaks={len(info.get('all_pages_leaks') or {})} "
            f"link_leaks={len(info.get('link_leaks') or {})}/{info.get('link_uris_checked', 0)} | "
            f"meta_leaks={len(info.get('metadata_leaks') or {})} ({info.get('metadata_fields_checked')} fields) | "
            f"{ref_str}{chk_str}"
        )
        if info.get("pdf_sha256"):
            print(f"         pdf_sha256={info['pdf_sha256']}")
        if info.get("all_pages_leaks"):
            print(f"         all_pages_leaks={info['all_pages_leaks']}")
        if info.get("link_leaks"):
            print(f"         link_leaks={info['link_leaks']}")
        if info.get("metadata_leaks"):
            print(f"         metadata_leaks={info['metadata_leaks']}")
    verdict = "ANON PDF VERIFIER PASS" if report["passed"] else "ANON PDF VERIFIER FAIL"
    print("======================================================================")
    print(f" {verdict}: {report.get('targets_passed', 0)}/{report.get('targets_total', 0)} PDFs verified.")
    print("======================================================================")


def verify_submission_bundle(
    wonm_dir: Path | None = None,
    require_zero_pending: bool = False,
    include_anon_pdfs: bool = False,
) -> dict[str, Any]:
    root = (wonm_dir or SCRIPT_DIR).resolve()

    paper_figs = check_paper_figures(root)
    paper_cites = check_paper_citations(root)
    public_links = check_public_links(root)
    pending_info = audit_pending_macros(root, require_zero=require_zero_pending)
    isolation_info = cnc._check_releases_isolation(root)
    manifest_info = cnc._check_manifest_integrity(root)
    checklist_report = cnc.run_neurips_checklist(wonm_dir=root, run_sanitizer=True)

    san = checklist_report["sanitizer"]
    html_hygiene = next(
        (it["evidence"]["project_page_hygiene"] for it in checklist_report["items"] if it["number"] == 9),
        {"exists": False, "violation_count": 1},
    )
    filtered_pred_fps = san.get("filtered_prediction_false_positives", [])
    sanitizer_gate = {
        "passed": (san["violation_count"] == 0) and html_hygiene.get("exists", False) and (html_hygiene.get("violation_count", 1) == 0),
        "public_files_scanned": san["files_scanned"],
        "public_violations": san["violation_count"],
        "html_violations": html_hygiene.get("violation_count", 0),
        "filtered_prediction_false_positives": len(filtered_pred_fps),
    }

    gates = {
        "paper_figures_pdf_and_png": paper_figs,
        "paper_citations_resolved": paper_cites,
        "public_relative_links": public_links,
        "paper_pending_macros": pending_info,
        "releases_v1_isolation": {"passed": isolation_info["ok"], **isolation_info},
        "artifact_manifest_sha256": {"passed": manifest_info["ok"], **manifest_info},
        "neurips_checklist_16": {
            "passed": checklist_report["passed"],
            "items_passed": checklist_report["items_passed"],
            "items_total": checklist_report["items_total"],
        },
        "public_sanitizer_zero_violations": sanitizer_gate,
    }
    if include_anon_pdfs:
        gates["live_anonymous_pdfs"] = verify_anonymous_pdfs(wonm_dir=root)

    overall_passed = all(g["passed"] for g in gates.values())
    return {
        "schema_version": "wonm_v2_submission_bundle_gate_v1",
        "passed": overall_passed,
        "gates_passed": sum(1 for g in gates.values() if g["passed"]),
        "gates_total": len(gates),
        "gates": gates,
    }


def _print_report(report: dict[str, Any]) -> None:
    g = report["gates"]
    print("======================================================================")
    print(" WONM v2 NeurIPS / arXiv / Zenodo Submission Bundle Gate (Zero-Mutation)")
    print("======================================================================")
    rows = [
        (
            "a",
            "Paper Figures (.pdf + .png)",
            g["paper_figures_pdf_and_png"]["passed"],
            f"{g['paper_figures_pdf_and_png']['total_referenced']} referenced, "
            f"missing_pdf={len(g['paper_figures_pdf_and_png']['missing_pdf'])}, "
            f"missing_png={len(g['paper_figures_pdf_and_png']['missing_png'])}",
        ),
        (
            "b",
            "Paper Citations (refs.bib)",
            g["paper_citations_resolved"]["passed"],
            f"{g['paper_citations_resolved']['cited_count']}/{g['paper_citations_resolved']['bib_entry_count']} resolved, "
            f"missing={len(g['paper_citations_resolved']['missing_citations'])}",
        ),
        (
            "c",
            "Public Doc & HTML Links",
            g["public_relative_links"]["passed"],
            f"{g['public_relative_links']['total_links_checked']} checked across 4 docs, "
            f"broken={g['public_relative_links']['broken_count']}, "
            f"html_parity={g['public_relative_links']['docs_index_matches_live_build']}",
        ),
        (
            "d",
            "In-Flight \\pending Macros",
            g["paper_pending_macros"]["passed"],
            f"{g['paper_pending_macros']['count']} remaining across {g['paper_pending_macros']['lines_with_pending']} line(s) "
            f"(require_zero={g['paper_pending_macros']['require_zero']})",
        ),
        (
            "e",
            "Frozen v1.0.0 Isolation",
            g["releases_v1_isolation"]["passed"],
            f"mode={g['releases_v1_isolation']['mode']}, git_clean={g['releases_v1_isolation']['git_clean']}, "
            f"license_ok={g['releases_v1_isolation']['license_ok']}",
        ),
        (
            "f",
            "ARTIFACT_MANIFEST SHA-256",
            g["artifact_manifest_sha256"]["passed"],
            f"{g['artifact_manifest_sha256']['live_count']} JSON artifacts, 100% SHA-256 match="
            f"{g['artifact_manifest_sha256']['ok']}",
        ),
        (
            "g",
            "NeurIPS Checklist Gate",
            g["neurips_checklist_16"]["passed"],
            f"{g['neurips_checklist_16']['items_passed']}/{g['neurips_checklist_16']['items_total']} items PASS",
        ),
        (
            "h",
            "Public File Sanitizer",
            g["public_sanitizer_zero_violations"]["passed"],
            f"{g['public_sanitizer_zero_violations']['public_files_scanned']} public files + docs/index.html, "
            f"{g['public_sanitizer_zero_violations']['public_violations']} + "
            f"{g['public_sanitizer_zero_violations']['html_violations']} violation(s)"
            + (
                f" ({g['public_sanitizer_zero_violations']['filtered_prediction_false_positives']} raw-pred FP filtered)"
                if g["public_sanitizer_zero_violations"].get("filtered_prediction_false_positives", 0) > 0
                else ""
            ),
        ),
    ]
    if "live_anonymous_pdfs" in g:
        apdf = g["live_anonymous_pdfs"]
        rows.append(
            (
                "i",
                "Live Anonymous PDFs",
                apdf["passed"],
                f"{apdf.get('targets_passed', 0)}/{apdf.get('targets_total', 0)} compiled PDFs passed "
                f"(page-1 anon, metadata, 9-page boundary)",
            )
        )
    for tag, label, ok, detail in rows:
        st = "PASS" if ok else "FAIL"
        print(f"  [{st}] ({tag}) {label:<28s} | {detail}")
    verdict = "BUNDLE GATE PASS" if report["passed"] else "BUNDLE GATE FAIL"
    print("======================================================================")
    print(f" {verdict}: {report['gates_passed']}/{report['gates_total']} gates verified.")
    print("======================================================================")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-Mutation NeurIPS/arXiv/Zenodo Submission Bundle Gate for WONM v2.")
    ap.add_argument("--workdir", type=Path, default=SCRIPT_DIR, help="Path to wonm-v2 workspace.")
    ap.add_argument("--json", action="store_true", help="Print machine-readable JSON report to stdout.")
    ap.add_argument(
        "--require-zero-pending",
        action="store_true",
        help="Fail if any \\pending{...} macro remains in paper/main.tex.",
    )
    ap.add_argument(
        "--verify-anon-pdfs",
        action="store_true",
        help="Compile live \\anonymoustrue copies of paper/main_neurips9.tex and paper/main.tex in a temp dir and audit page 1, PDF metadata, and Page 10 References boundary.",
    )
    ap.add_argument(
        "--include-anon-pdfs",
        action="store_true",
        help="Include the live anonymous PDF verification as gate (i) inside the full bundle gate.",
    )
    args = ap.parse_args(argv)

    if args.verify_anon_pdfs:
        pdf_report = verify_anonymous_pdfs(wonm_dir=args.workdir)
        if args.json:
            print(json.dumps(pdf_report, indent=2))
        else:
            _print_anon_pdf_report(pdf_report)
        return 0 if pdf_report["passed"] else 1

    report = verify_submission_bundle(
        wonm_dir=args.workdir,
        require_zero_pending=args.require_zero_pending,
        include_anon_pdfs=args.include_anon_pdfs,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_report(report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
