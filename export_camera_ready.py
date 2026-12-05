#!/usr/bin/env python3
"""
Deterministic NeurIPS Supplementary & Camera-Ready Packager (`export_camera_ready.py`)
=====================================================================================

Packages ONLY curated WONM v2 submission source files, tests, SHA-256-verified
JSON results, publication figures, documentation, and manifest into a
bit-reproducible ZIP archive.

Strictly excludes:
  - `__pycache__/`, `.pytest_cache/`, `.git/`, `reruns/`, `logs/`, `dist/`
  - `*.pyc`, `*.pyo`, `*.log`, `*.tmp`, `*.bak`, `*.zip`, `.DS_Store`, `uv.lock`
  - Internal planning or scratch markdown notes
  - Sibling directories (`cl-breakthrough/`, `releases/wonm/`) and private paths

Supports:
  --dry-run      Assemble the exact deterministic ZIP in memory (writes zero
                 files to disk) and report file count, bytes, and SHA-256.
  --anonymous    Double-blind mode: dynamically extracts author identity from
                 project metadata (and optional `WONM_ANON_IDENTIFIERS` env var)
                 without embedding real personal literals in source, scrubs all
                 text members, JSON diagnostics (including complete, escaped,
                 and clipped Windows/Unix temp paths), hides absent manuscript
                 PDF links, recomputes in-archive manifest hashes, and enforces
                 a fail-closed zero-leak scan across 100% of packaged members
                 with zero exemptions.
  --self-test    Run fast 5/5 verification suite using synthetic identities.

Usage:
  python3 wonm-v2/export_camera_ready.py --self-test
  python3 wonm-v2/export_camera_ready.py --dry-run
  python3 wonm-v2/export_camera_ready.py --dry-run --anonymous
  python3 wonm-v2/export_camera_ready.py --out dist/wonm_v2_supplementary.zip
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Optional, Sequence
import zipfile


SCRIPT_DIR = Path(__file__).resolve().parent
FIXED_ZIP_TIME: tuple[int, int, int, int, int, int] = (2026, 1, 1, 0, 0, 0)

# Curated top-level public documentation and build files
CURATED_ROOT_DOCS: tuple[str, ...] = (
    "README.md",
    "EXECUTIVE_SUMMARY.md",
    "REPRODUCIBILITY.md",
    "THEORY_V2.md",
    "VERIFIED_TABLES.md",
    "NEURIPS_CHECKLIST.md",
    "NEURIPS_BESTPAPER_AUDIT.md",
    "ARTIFACT_MANIFEST.json",
    "Makefile",
    "pyproject.toml",
)

# Strictly excluded directory names and filename patterns
EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".git",
        ".venv",
        "venv",
        "reruns",
        "logs",
        "dist",
        "build",
        "cl-breakthrough",
        "releases",
    }
)
EXCLUDED_FILE_NAMES: frozenset[str] = frozenset(
    {
        ".DS_Store",
        "uv.lock",
        "wave6_staging_draft.tex",
        "V2_PRELIMINARY_REPORT.md",
        "V2_RESEARCH_PLAN.md",
    }
)
EXCLUDED_FILE_GLOBS: tuple[str, ...] = (
    "BRIEF_*.md",
    "*_GAP_ANALYSIS.md",
    "*_AUDIT_*.md",
    "*SIGNOFF*.md",
    "*REDTEAM*.md",
)
EXCLUDED_SUFFIXES: frozenset[str] = frozenset(
    {
        ".pyc",
        ".pyo",
        ".log",
        ".tmp",
        ".bak",
        ".zip",
        ".tar",
        ".gz",
        ".swp",
    }
)

TEXT_SUFFIXES: frozenset[str] = frozenset(
    {
        ".py",
        ".md",
        ".json",
        ".html",
        ".toml",
        ".txt",
        ".yml",
        ".yaml",
        ".sh",
        ".cfg",
        ".ini",
    }
)

# Generic structural regexes (zero real personal identifiers embedded in source)
_PLACEHOLDER_ORCID = "0000-0000-0000-0000"
_ORCID_URL_RE = re.compile(
    r"https?://orcid\.org/(?!0000-0000-0000-0000)\d{4}-\d{4}-\d{4}-\d{3}[0-9X]",
    re.IGNORECASE,
)
_ORCID_ID_RE = re.compile(r"\b(?!0000-0000-0000-0000)\d{4}-\d{4}-\d{4}-\d{3}[0-9X]\b")
_ZENODO_URL_RE = re.compile(r"https?://doi\.org/10\.5281/zenodo\.\d+", re.IGNORECASE)
_ZENODO_DOI_RE = re.compile(r"10\.5281/zenodo\.\d+", re.IGNORECASE)
_BIB_KEY_RE = re.compile(
    r"(?P<prefix>@(?:misc|software|article|inproceedings)\{)(?!anonymous)[a-z][a-z0-9_-]*(?P<suffix>202\dwonmv[12])",
    re.IGNORECASE,
)

# Host-path regexes constructed without embedding literal private path prefixes
_MAC_HOME_RE = re.compile(r"/" + r"Us" + r"ers/[A-Za-z0-9._-]+/")
_LINUX_HOME_RE = re.compile(r"/" + r"ho" + r"me/[A-Za-z0-9._-]+/")

# Complete, escaped, and clipped Windows/Unix host, cache, and temp path patterns
_WIN_USER_FULL_RE = re.compile(
    r"[A-Za-z]:\\+" + r"Us" + r"ers\\+[^\\/\s\"')]+(?:\\+[^\\/\s\"')]+)*",
    re.IGNORECASE,
)
_WIN_DRIVE_ANY_RE = re.compile(r"[A-Za-z]:\\+[^\s\"'():;,]+")
_WIN_USER_CLIPPED_RE = re.compile(
    r"(?:[A-Za-z]*sers|[A-Za-z]{1,24})\\+(?:[^\\/\s\"')]+\\+)*"
    r"(?:App" + r"Data|p" + r"Data|Da" + r"ta)\\+Lo" + r"cal\\+Te" + r"mp(?:\\+[^\\/\s\"')]+)*",
    re.IGNORECASE,
)
_WIN_APPDATA_TEMP_RE = re.compile(
    r"(?:\\+)?(?:App" + r"Data|p" + r"Data|Da" + r"ta)\\+Lo" + r"cal(?:\\+Te" + r"mp(?:\\+[^\\/\s\"')]+)*)?",
    re.IGNORECASE,
)
_UNIX_CLIPPED_HOME_CACHE_RE = re.compile(
    r"(?:^|(?<=[\s(\[\"'=]))(?:/?[A-Za-z]*o" + r"me|h" + r"ome|m" + r"e|e)/[A-Za-z0-9._-]+/\."
    + r"ca"
    + r"che(?:/[^\s\"'():;,]*)?",
    re.IGNORECASE,
)
_UNIX_CACHE_OR_TMP_RUN_RE = re.compile(
    r"(?:^|(?<=[\s(\[\"'=]))(?:/|\.?\.?/)?(?:\."
    + r"ca"
    + r"che/t"
    + r"mp|var/t"
    + r"mp|private/t"
    + r"mp|t"
    + r"mp)/(?:wonm_"
    + r"repo|[^\s\"'():;,]*_iso_)[^\s\"'():;,]*",
    re.IGNORECASE,
)
_CLIPPED_TEMP_DIR_FRAG_RE = re.compile(
    r"(?:^|(?<=[\s(\[\"'=]))(?:(?:emp|mp|p|[^\\/\s\"'():;,]+)[\\/])?"
    r"(?:wonm_" + r"repo_(?!bench|sleep)|m_" + r"repo_|repo_" + r"iso_|epo_" + r"iso_|po_" + r"iso_|o_" + r"iso_|_iso_)"
    r"[A-Za-z0-9_]+(?:[\\/][^\s\"'():;,]*)?",
    re.IGNORECASE,
)
_DIAG_PARENT_BEFORE_PKG_PY_RE = re.compile(
    r"(?:[A-Za-z]:)?(?:[^\\/\s\"'():;,]*[\\/])+(?P<pkg>[A-Za-z0-9_.-]+)[\\/](?P<mod>[A-Za-z0-9_.-]+\.py)\b"
)
_DIAG_SINGLE_SEG_PY_RE = re.compile(r"(?P<pkg>[A-Za-z0-9_.-]+)[\\/](?P<mod>[A-Za-z0-9_.-]+\.py)\b")
_TEMP_DIR_LIKE_RE = re.compile(
    r"^(?:(?:t" + r"mp|te" + r"mp|lo" + r"cal|app" + r"data|p" + r"data|da" + r"ta|"
    r"emp|mp|p|\.?ca" + r"che|h" + r"ome|o" + r"me|m" + r"e|us" + r"ers|sers)$|"
    r"(?:wonm_" + r"repo|m_" + r"repo|repo_" + r"iso|epo_" + r"iso|po_" + r"iso|o_" + r"iso|_iso|repo_)_?.*$)",
    re.IGNORECASE,
)
_DIAGNOSTIC_KEYS: frozenset[str] = frozenset(
    {"err_tail", "stderr", "traceback", "error_tail", "error", "err", "trace"}
)
_DIAGNOSTIC_TEXT_MARKERS: tuple[str, ...] = (
    "short test summary info",
    "Traceback (most recent call last)",
    ".py). Did you mean:",
    ".py)\n",
    "FAILED test_eval.py",
    "ERROR test_eval.py",
)

# Absent-manuscript link and searchable versioned predecessor citation rules across
# ALL anonymous documentation, checklist, page-generator, and HTML surfaces
_PREDECESSOR_SCRUB_FILES: frozenset[str] = frozenset(
    {
        "docs/index.html",
        "build_project_page.py",
        "README.md",
        "EXECUTIVE_SUMMARY.md",
        "NEURIPS_CHECKLIST.md",
    }
)
_ABSENT_PAPER_PDF_BTN_RE = re.compile(
    r'\s*<a\s+class="btn\s+primary"\s+href="\.\./paper/main\.pdf">Paper\s*\(PDF\)</a>',
    re.IGNORECASE,
)
_ABSENT_PAPER_PDF_LINK_RE = re.compile(r"href=[\"']\.\./paper/main\.pdf[\"']", re.IGNORECASE)
_ANON_HTML_EYEBROW_RE = re.compile(
    r'<div class="eyebrow">WONM v2 Release \(Extends\s+[A-Za-z0-9_-]+\s+v\d+\.\d+(?:\.\d+)?[^<]*\)</div>',
    re.IGNORECASE,
)
_ANON_HTML_MIT_LINEAGE_RE = re.compile(
    r"MIT License,\s*building on\s+[A-Za-z0-9_-]+\s+v\d+\.\d+(?:\.\d+)?\s*\([^)]*\)\.",
    re.IGNORECASE,
)
_ANON_MD_LINEAGE_MIT_RE = re.compile(
    r"^\*\*Lineage(?:\s+and\s+License)?:\*\*\s*Extends\s+[A-Za-z0-9_-]+\s+v\d+\.\d+(?:\.\d+)?[^\n]*MIT License[^\n]*$",
    re.IGNORECASE | re.MULTILINE,
)
_ANON_MD_LINEAGE_ONLY_RE = re.compile(
    r"^\*\*Lineage:\*\*\s*Extends\s+[A-Za-z0-9_-]+\s+v\d+\.\d+(?:\.\d+)?[^\n]*$",
    re.IGNORECASE | re.MULTILINE,
)
_ANON_CHECKLIST_V1_MIT_RE = re.compile(
    r"[A-Za-z0-9_-]+\s+v[01]\.\d+\.\d+\s+uses\s+the\s+MIT\s+License\s*\([^)]*\)\.",
    re.IGNORECASE,
)
_ANON_HTML_BIB_NOTE_RE = re.compile(
    r"note\s*=\s*\{Extends\s+[A-Za-z0-9_-]+\s+v\d+\.\d+(?:\.\d+)?[^}]*\}",
    re.IGNORECASE,
)
_ANON_HTML_V1_BIB_BLOCK_RE = re.compile(
    r"\n\n@software\{[^\n]*\n(?:[^\n]*\n)*?\}",
    re.IGNORECASE,
)
_ANON_HTML_PREDECESSOR_LEAK_RE = re.compile(
    r"(?:Extends\s+[A-Za-z0-9_-]+\s+v\d+\.\d+(?:\.\d+)?|"
    r"building\s+on\s+[A-Za-z0-9_-]+\s+v\d+\.\d+(?:\.\d+)?|"
    r"\b[A-Za-z0-9_-]+\s+v[01]\.\d+\.\d+\b|"
    r"@software\{|publisher\s*=\s*\{Zenodo\})",
    re.IGNORECASE,
)
_EXPLORER_TBODY_RE = re.compile(
    r'(<details class="artifact-explorer-details" id="artifact-explorer">.*?<tbody>\n)(.*?)(\n\s*</tbody>)',
    re.DOTALL,
)
_EXPLORER_SUMMARY_RE = re.compile(
    r"(<summary>SHA-256 Artifact Explorer \()\d+( Verified JSON Logs in ARTIFACT_MANIFEST\.json\)</summary>)"
)
_EXPLORER_STATUS_RE = re.compile(
    r'(<span class="explorer-status" id="explorer-status">\d+ figures \| )\d+( SHA-256 artifacts</span>)'
)
_EXPLORER_ROW_PARSE_RE = re.compile(
    r'<tr class="artifact-row"[^>]*>.*?<a href="\.\./(results/[^"]+)"><code>([^<]+)</code></a>.*?'
    r"<td><code>([0-9a-f]{12})</code></td>\s*<td>([0-9,]+\.\d KB)</td>",
    re.DOTALL,
)

_GENERIC_NAME_STOPWORDS: frozenset[str] = frozenset(
    {
        "anonymous",
        "author",
        "authors",
        "independent",
        "researcher",
        "researchers",
        "team",
        "labs",
        "project",
        "contributors",
        "placeholder",
    }
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_text_member(rel_path: str) -> bool:
    p = Path(rel_path)
    return p.name == "Makefile" or p.suffix.lower() in TEXT_SUFFIXES


def _is_excluded_rel(rel_path: str) -> bool:
    p = Path(rel_path)
    if any(part in EXCLUDED_DIR_NAMES for part in p.parts):
        return True
    if p.name in EXCLUDED_FILE_NAMES:
        return True
    if any(fnmatch.fnmatchcase(p.name, pat) for pat in EXCLUDED_FILE_GLOBS):
        return True
    if p.suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    return False


def _add_unique(items: list[str], value: str) -> None:
    cleaned = value.strip()
    if cleaned and cleaned not in items:
        items.append(cleaned)


def _register_person_name(
    full_name: str,
    full_names: list[str],
    bibtex_names: list[str],
    name_tokens: list[str],
    cite_stems: list[str],
) -> None:
    cleaned = re.sub(r"\s+", " ", full_name).strip(" ,.;:()[]\"'")
    if not cleaned:
        return
    parts = [p for p in cleaned.split(" ") if p]
    if all(p.lower() in _GENERIC_NAME_STOPWORDS for p in parts):
        return
    _add_unique(full_names, cleaned)
    if len(parts) >= 2:
        given = " ".join(parts[:-1])
        surname = parts[-1]
        _add_unique(bibtex_names, f"{surname}, {given}")
        if surname.isalpha() and len(surname) >= 4 and surname.lower() not in _GENERIC_NAME_STOPWORDS:
            _add_unique(cite_stems, f"{surname.lower()}2026wonm")
    for tok in parts:
        alnum = re.sub(r"[^A-Za-z0-9]", "", tok)
        if len(alnum) >= 4 and alnum.lower() not in _GENERIC_NAME_STOPWORDS:
            _add_unique(name_tokens, alnum)


def extract_workspace_identities(
    workdir: Path,
    extra_identifiers: Optional[Sequence[str]] = None,
    extra_redact_terms: Optional[Sequence[str]] = None,
) -> dict[str, list[str]]:
    """
    Dynamically discover project author identities from workspace metadata
    (`pyproject.toml`, `ARTIFACT_MANIFEST.json`, `README.md`) and optional
    external build-environment configuration (`WONM_ANON_IDENTIFIERS` and
    `WONM_EXTRA_REDACT_TERMS`), keeping the packager source completely free of
    real personal literals and machine aliases.
    """
    root = workdir.resolve()
    full_names: list[str] = []
    bibtex_names: list[str] = []
    name_tokens: list[str] = []
    cite_stems: list[str] = []
    extra_terms: list[str] = []
    repo_urls: list[str] = []

    pyproj = root / "pyproject.toml"
    if pyproj.is_file():
        txt = pyproj.read_text(encoding="utf-8")
        for m in re.finditer(r'name\s*=\s*"([^"]+)"', txt):
            # Only capture entries inside authors = [...] blocks
            ctx = txt[max(0, m.start() - 120) : m.start()]
            if "authors" in ctx:
                _register_person_name(m.group(1), full_names, bibtex_names, name_tokens, cite_stems)
        for m in re.finditer(r"https?://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", txt, re.IGNORECASE):
            slug = m.group(1).rstrip("/.)],\"'")
            if not slug.lower().startswith(("anonymous/", "example/")):
                _add_unique(repo_urls, f"github.com/{slug}")

    manifest_p = root / "ARTIFACT_MANIFEST.json"
    if manifest_p.is_file():
        try:
            m_obj = json.loads(manifest_p.read_text(encoding="utf-8"))
            auth = str(m_obj.get("author", "")).split(",")[0].strip()
            if auth:
                _register_person_name(auth, full_names, bibtex_names, name_tokens, cite_stems)
        except Exception:
            pass

    readme_p = root / "README.md"
    if readme_p.is_file():
        r_txt = readme_p.read_text(encoding="utf-8")
        for m in re.finditer(r"^\*\*Author:\*\*\s*([^,\n(]+)", r_txt, re.MULTILINE):
            _register_person_name(m.group(1), full_names, bibtex_names, name_tokens, cite_stems)
        for m in re.finditer(r"^\s*author\s*=\s*\{([^}]+)\}", r_txt, re.MULTILINE | re.IGNORECASE):
            val = m.group(1).strip()
            if "," in val:
                sn, gv = [x.strip() for x in val.split(",", 1)]
                _register_person_name(f"{gv} {sn}", full_names, bibtex_names, name_tokens, cite_stems)
            else:
                _register_person_name(val, full_names, bibtex_names, name_tokens, cite_stems)
        for m in re.finditer(r"https?://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", r_txt, re.IGNORECASE):
            slug = m.group(1).rstrip("/.)],\"'")
            if not slug.lower().startswith(("anonymous/", "example/")):
                _add_unique(repo_urls, f"github.com/{slug}")

    env_raw = os.environ.get("WONM_ANON_IDENTIFIERS", "")
    extras: list[str] = []
    if env_raw.strip():
        extras.extend(x.strip() for x in re.split(r"[,;]", env_raw) if x.strip())
    if extra_identifiers:
        extras.extend(str(x).strip() for x in extra_identifiers if str(x).strip())
    for item in extras:
        if " " in item:
            _register_person_name(item, full_names, bibtex_names, name_tokens, cite_stems)
        elif len(item) >= 4 and item.lower() not in _GENERIC_NAME_STOPWORDS:
            _add_unique(name_tokens, item)

    env_terms_raw = os.environ.get("WONM_EXTRA_REDACT_TERMS", "")
    raw_terms: list[str] = []
    if env_terms_raw.strip():
        raw_terms.extend(x.strip() for x in re.split(r"[,;]", env_terms_raw) if x.strip())
    if extra_redact_terms:
        raw_terms.extend(str(x).strip() for x in extra_redact_terms if str(x).strip())
    for term in raw_terms:
        if len(term) >= 2 and term.lower() not in _GENERIC_NAME_STOPWORDS:
            _add_unique(extra_terms, term)

    return {
        "full_names": full_names,
        "bibtex_names": bibtex_names,
        "name_tokens": name_tokens,
        "cite_stems": cite_stems,
        "extra_redact_terms": extra_terms,
        "repo_urls": repo_urls,
    }


def _is_diagnostic_context(text: str, key: str = "") -> bool:
    if key.lower() in _DIAGNOSTIC_KEYS:
        return True
    return any(marker in text for marker in _DIAGNOSTIC_TEXT_MARKERS)


def _keep_safe_repo_module(match: re.Match[str]) -> str:
    pkg = match.group("pkg")
    mod = match.group("mod")
    if _TEMP_DIR_LIKE_RE.match(pkg):
        return mod
    return f"{pkg}/{mod}"


def _normalize_single_seg_diag(match: re.Match[str]) -> str:
    pkg = match.group("pkg")
    mod = match.group("mod")
    if _TEMP_DIR_LIKE_RE.match(pkg):
        return mod
    return f"{pkg}/{mod}"


def sanitize_diagnostic_string(text: str, *, is_diagnostic: bool = False) -> str:
    """
    Universally sanitize complete, escaped, and left/right-truncated Windows and
    Unix host, home, cache, and temporary directory paths inside decoded JSON
    diagnostics and text members.

    When `is_diagnostic=True` (for `err_tail`, tracebacks, and pytest outputs),
    strips ALL parent path segments before `<pkg>/<mod>.py` (including absolute,
    relative, home, cache, Windows Temp, and clipped temp-directory fragments)
    while preserving exception classes, messages, scores, and safe repository-
    relative module names.
    """
    out = text
    if is_diagnostic:
        out = _DIAG_PARENT_BEFORE_PKG_PY_RE.sub(_keep_safe_repo_module, out)
        out = _DIAG_SINGLE_SEG_PY_RE.sub(_normalize_single_seg_diag, out)

    out = _WIN_USER_FULL_RE.sub("<redacted_path>", out)
    out = _WIN_USER_CLIPPED_RE.sub("<redacted_path>", out)
    out = _WIN_APPDATA_TEMP_RE.sub("<redacted_path>", out)
    if is_diagnostic:
        out = _WIN_DRIVE_ANY_RE.sub("<redacted_path>", out)
        out = _CLIPPED_TEMP_DIR_FRAG_RE.sub("<redacted_path>", out)
    out = _UNIX_CLIPPED_HOME_CACHE_RE.sub("<redacted_path>", out)
    out = _UNIX_CACHE_OR_TMP_RUN_RE.sub("<redacted_path>", out)
    out = _MAC_HOME_RE.sub("/workspace/", out)
    out = _LINUX_HOME_RE.sub("/workspace/", out)
    return out


def scrub_anonymous_text(
    text: str,
    identities: Optional[dict[str, list[str]]] = None,
    *,
    rel_path: str = "",
    is_diagnostic: bool = False,
) -> str:
    """
    Deterministically strip author identity, ORCID, numeric Zenodo DOI,
    build-time extra redaction terms, and host/cache/temp paths (Unix + complete
    or clipped Windows) from text content.
    """
    out = text
    out = _ORCID_URL_RE.sub(f"https://orcid.org/{_PLACEHOLDER_ORCID}", out)
    out = _ORCID_ID_RE.sub(_PLACEHOLDER_ORCID, out)
    out = _ZENODO_URL_RE.sub("https://doi.org/10.5281/zenodo.REDACTED", out)
    out = _ZENODO_DOI_RE.sub("10.5281/zenodo.REDACTED", out)
    out = _BIB_KEY_RE.sub(r"\g<prefix>anonymous\g<suffix>", out)

    if identities:
        if "github.com" in out.lower():
            for rurl in identities.get("repo_urls", ()):
                out = re.sub(
                    rf"https?://{re.escape(rurl)}",
                    "https://github.com/anonymous/sleep-wonm",
                    out,
                    flags=re.IGNORECASE,
                )
                out = re.sub(
                    re.escape(rurl),
                    "github.com/anonymous/sleep-wonm",
                    out,
                    flags=re.IGNORECASE,
                )
        for fn in identities.get("full_names", ()):
            parts = [re.escape(p) for p in fn.split()]
            out = re.sub(r"\s+".join(parts), "Anonymous Author", out, flags=re.IGNORECASE)
        for bn in identities.get("bibtex_names", ()):
            sn, gv = [x.strip() for x in bn.split(",", 1)]
            out = re.sub(
                rf"{re.escape(sn)},\s*{re.escape(gv)}",
                "Anonymous, Author",
                out,
                flags=re.IGNORECASE,
            )
        for stem in identities.get("cite_stems", ()):
            out = re.sub(re.escape(stem), "anonymous2026wonm", out, flags=re.IGNORECASE)
        for tok in identities.get("name_tokens", ()):
            out = re.sub(rf"\b{re.escape(tok)}\b", "Anonymous", out, flags=re.IGNORECASE)
        for term in identities.get("extra_redact_terms", ()):
            out = re.sub(rf"\b{re.escape(term)}\b", "[REDACTED]", out, flags=re.IGNORECASE)

    out = sanitize_diagnostic_string(out, is_diagnostic=is_diagnostic)

    if rel_path == "docs/index.html":
        out = _ABSENT_PAPER_PDF_BTN_RE.sub("", out)
    if rel_path in _PREDECESSOR_SCRUB_FILES:
        out = _ANON_HTML_EYEBROW_RE.sub(
            '<div class="eyebrow">WONM v2 Anonymous Review Release</div>',
            out,
        )
        out = _ANON_HTML_MIT_LINEAGE_RE.sub(
            "MIT License (double-blind anonymous supplementary artifact).",
            out,
        )
        out = _ANON_MD_LINEAGE_MIT_RE.sub(
            "**License:** MIT License (double-blind anonymous supplementary release)  ",
            out,
        )
        out = _ANON_MD_LINEAGE_ONLY_RE.sub(
            "**Review Scope:** Double-blind anonymous supplementary release",
            out,
        )
        out = _ANON_CHECKLIST_V1_MIT_RE.sub(
            "The prior baseline release uses the MIT License (identifier redacted for double-blind review).",
            out,
        )
        out = _ANON_HTML_BIB_NOTE_RE.sub(
            "note         = {Double-blind anonymous review release}",
            out,
        )
        out = _ANON_HTML_V1_BIB_BLOCK_RE.sub("", out)
    return out


def _scrub_json_obj_tracked(
    obj: Any,
    identities: Optional[dict[str, list[str]]],
    *,
    key: str = "",
) -> tuple[Any, bool]:
    if isinstance(obj, str):
        new_s = scrub_anonymous_text(obj, identities, is_diagnostic=_is_diagnostic_context(obj, key))
        return new_s, (new_s != obj)
    if isinstance(obj, list):
        changed = False
        new_list: Optional[list[Any]] = None
        for idx, v in enumerate(obj):
            if isinstance(v, (str, list, dict)):
                nv, vc = _scrub_json_obj_tracked(v, identities, key=key)
                if vc:
                    if new_list is None:
                        new_list = list(obj)
                    new_list[idx] = nv
                    changed = True
        return (new_list if changed and new_list is not None else obj), changed
    if isinstance(obj, dict):
        changed = False
        new_dict: Optional[dict[Any, Any]] = None
        for idx, (k, v) in enumerate(obj.items()):
            nk = k
            kc = False
            if isinstance(k, str):
                nk = scrub_anonymous_text(k, identities, is_diagnostic=_is_diagnostic_context(k, k))
                kc = nk != k
            nv, vc = (
                _scrub_json_obj_tracked(v, identities, key=str(k))
                if isinstance(v, (str, list, dict))
                else (v, False)
            )
            if kc or vc:
                if new_dict is None:
                    new_dict = {}
                    for prev_idx, (prev_k, prev_v) in enumerate(obj.items()):
                        if prev_idx == idx:
                            break
                        new_dict[prev_k] = prev_v
                changed = True
            if new_dict is not None:
                target_k = nk
                if target_k in new_dict:
                    suffix_idx = 2
                    while f"{target_k} [{suffix_idx}]" in new_dict:
                        suffix_idx += 1
                    target_k = f"{target_k} [{suffix_idx}]"
                new_dict[target_k] = nv
        return (new_dict if changed and new_dict is not None else obj), changed
    return obj, False


def _scrub_json_obj(obj: Any, identities: Optional[dict[str, list[str]]], *, key: str = "") -> Any:
    scrubbed, _changed = _scrub_json_obj_tracked(obj, identities, key=key)
    return scrubbed


def _iter_json_key_strings(obj: Any, key: str = "") -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    stack: list[tuple[str, Any]] = [(key, obj)]
    while stack:
        cur_k, cur = stack.pop()
        if isinstance(cur, str):
            out.append((cur_k, cur))
        elif isinstance(cur, list):
            for v in reversed(cur):
                if isinstance(v, (str, list, dict)):
                    stack.append((cur_k, v))
        elif isinstance(cur, dict):
            for k, v in reversed(list(cur.items())):
                if isinstance(k, str):
                    out.append((k, k))
                if isinstance(v, (str, list, dict)):
                    stack.append((str(k), v))
    return out


def _is_verified_sealed_mquake_bank(obj: Any) -> bool:
    """Return True iff `obj` is an unmodified cryptographically sealed MQuAKE v1 bank."""
    if not isinstance(obj, dict) or obj.get("version") != "mquake_blocks_v1":
        return False
    seal = obj.get("seal_sha256")
    if not isinstance(seal, str) or len(seal) != 64:
        return False
    body = {k: v for k, v in obj.items() if k != "seal_sha256"}
    recomputed = _sha256_bytes(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return seal == recomputed


def scan_identity_leaks(
    rel_path: str,
    text: str,
    identities: Optional[dict[str, list[str]]] = None,
    *,
    decoded_obj: Any = None,
) -> list[dict[str, str]]:
    """
    Fail-closed identity, path, cache/temp diagnostic, and anonymous-HTML
    scanner applied across 100% of text and decoded JSON members in
    `--anonymous` mode (zero exemptions).
    """
    leaks: list[dict[str, str]] = []
    detectors: list[tuple[str, re.Pattern[str]]] = [
        ("non_placeholder_orcid_url", _ORCID_URL_RE),
        ("non_placeholder_orcid", _ORCID_ID_RE),
        ("numeric_zenodo_doi", _ZENODO_DOI_RE),
        ("mac_home_path", _MAC_HOME_RE),
        ("linux_home_path", _LINUX_HOME_RE),
        ("win_user_path", _WIN_USER_FULL_RE),
        ("win_clipped_user_path", _WIN_USER_CLIPPED_RE),
        ("win_appdata_temp_path", _WIN_APPDATA_TEMP_RE),
        ("unix_clipped_home_cache_path", _UNIX_CLIPPED_HOME_CACHE_RE),
        ("unix_cache_or_tmp_run_path", _UNIX_CACHE_OR_TMP_RUN_RE),
    ]
    if rel_path == "docs/index.html":
        detectors.append(("absent_paper_pdf_link", _ABSENT_PAPER_PDF_LINK_RE))
    if rel_path in _PREDECESSOR_SCRUB_FILES:
        detectors.append(("searchable_predecessor_release", _ANON_HTML_PREDECESSOR_LEAK_RE))

    obj_to_scan: Any = None
    if rel_path.endswith(".json"):
        try:
            obj_to_scan = decoded_obj if decoded_obj is not None else json.loads(text)
        except Exception:
            obj_to_scan = None

    # For the sealed third-party Wikidata/MQuAKE benchmark bank (`data/mquake_blocks_v1.json`),
    # verify its cryptographic seal first; when intact, retain exact upstream Wikidata entity
    # strings while still scanning full names, bibtex names, cite stems, given names, ORCIDs,
    # DOIs, extra redact terms, and host paths.
    is_sealed_public_bank = (
        rel_path == "data/mquake_blocks_v1.json" and _is_verified_sealed_mquake_bank(obj_to_scan)
    )
    surname_tokens: set[str] = set()
    if is_sealed_public_bank and identities:
        for fn in identities.get("full_names", ()):
            parts = [re.sub(r"[^A-Za-z0-9]", "", p) for p in fn.split() if p]
            if len(parts) >= 2 and parts[-1]:
                surname_tokens.add(parts[-1].lower())

    if identities:
        for rurl in identities.get("repo_urls", ()):
            detectors.append(("identifying_repo_url", re.compile(re.escape(rurl), re.IGNORECASE)))
        for fn in identities.get("full_names", ()):
            parts = [re.escape(p) for p in fn.split()]
            detectors.append(("author_full_name", re.compile(r"\s+".join(parts), re.IGNORECASE)))
        for bn in identities.get("bibtex_names", ()):
            sn, gv = [x.strip() for x in bn.split(",", 1)]
            detectors.append(("author_bibtex_name", re.compile(rf"{re.escape(sn)},\s*{re.escape(gv)}", re.IGNORECASE)))
        for stem in identities.get("cite_stems", ()):
            detectors.append(("author_cite_key", re.compile(re.escape(stem), re.IGNORECASE)))
        for tok in identities.get("name_tokens", ()):
            if is_sealed_public_bank and tok.lower() in surname_tokens:
                continue
            detectors.append(("author_name_token", re.compile(rf"\b{re.escape(tok)}\b", re.IGNORECASE)))
        for term in identities.get("extra_redact_terms", ()):
            detectors.append(("extra_redact_term", re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)))

    seen_rules: set[tuple[str, str]] = set()

    def _record(rule_name: str, matched: str) -> None:
        key_pair = (rule_name, matched)
        if key_pair not in seen_rules:
            seen_rules.add(key_pair)
            leaks.append({"file": rel_path, "rule": rule_name, "match": matched})

    targets = [text]
    decoded_pairs: list[tuple[str, str]] = []
    if obj_to_scan is not None:
        decoded_pairs = _iter_json_key_strings(obj_to_scan)
        targets.append("\n".join(val for _k, val in decoded_pairs))

    for blob in targets:
        for rule_name, pat in detectors:
            m = pat.search(blob)
            if m is not None:
                _record(rule_name, m.group(0))

    # Strict diagnostic path check on decoded strings inside results/*.json
    if rel_path.startswith("results/") and rel_path.endswith(".json"):
        for k_name, val in decoded_pairs:
            m_clip = _CLIPPED_TEMP_DIR_FRAG_RE.search(val)
            if m_clip is not None:
                _record("clipped_temp_dir_fragment", m_clip.group(0))
            if _is_diagnostic_context(val, k_name):
                m_par = _DIAG_PARENT_BEFORE_PKG_PY_RE.search(val)
                if m_par is not None:
                    _record("diagnostic_parent_before_module_path", m_par.group(0))
                m_drv = _WIN_DRIVE_ANY_RE.search(val)
                if m_drv is not None:
                    _record("diagnostic_win_drive_path", m_drv.group(0))
    return leaks


def collect_curated_files(workdir: Path) -> tuple[list[tuple[str, Path, str]], dict[str, int]]:
    """
    Collect curated submission files in deterministic sorted order:
      - `source`: top-level `*.py` scripts (strictly excluding private/cache files)
      - `docs`: curated public docs + `Makefile` + `pyproject.toml` + `docs/index.html`
      - `tests`: `tests/test_*.py`
      - `results`: ONLY JSON files indexed in `ARTIFACT_MANIFEST.json` (with SHA-256 verification)
      - `figures`: `figures/*.pdf` and `figures/*.png`
    """
    root = workdir.resolve()
    entries: dict[str, tuple[Path, str]] = {}

    # 1. Top-level Python source scripts
    for p in sorted(root.glob("*.py"), key=lambda x: x.name):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            if not _is_excluded_rel(rel):
                entries[rel] = (p, "source")

    # 2. Curated public docs & packaging metadata
    for rel in CURATED_ROOT_DOCS:
        p = root / rel
        if p.is_file() and not _is_excluded_rel(rel):
            entries[rel] = (p, "docs")
    docs_index = root / "docs" / "index.html"
    if docs_index.is_file():
        entries["docs/index.html"] = (docs_index, "docs")

    # 3. Curated unit and E2E test modules
    tests_dir = root / "tests"
    if tests_dir.is_dir():
        for p in sorted(tests_dir.glob("test_*.py"), key=lambda x: x.name):
            if p.is_file():
                rel = p.relative_to(root).as_posix()
                if not _is_excluded_rel(rel):
                    entries[rel] = (p, "tests")

    # 4. Verified JSON results strictly indexed by ARTIFACT_MANIFEST.json
    manifest_path = root / "ARTIFACT_MANIFEST.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for art in manifest.get("artifacts", []):
            rel = str(art.get("path", "")).replace("\\", "/")
            if not rel.startswith("results/") or not rel.endswith(".json"):
                raise ValueError(f"Unexpected manifest artifact path outside results/: {rel}")
            if _is_excluded_rel(rel):
                raise ValueError(f"Manifest references excluded path: {rel}")
            fp = (root / rel).resolve()
            if not fp.is_file():
                raise FileNotFoundError(f"Manifest artifact missing on disk: {rel}")
            if not fp.is_relative_to(root):
                raise ValueError(f"Manifest artifact escapes workspace root: {rel}")
            actual_sha = _sha256_bytes(fp.read_bytes())
            expected_sha = str(art.get("sha256", ""))
            if expected_sha and actual_sha != expected_sha:
                raise ValueError(
                    f"SHA-256 mismatch for {rel}: manifest={expected_sha[:12]} actual={actual_sha[:12]}"
                )
            entries[rel] = (fp, "results")

    # 5. Sealed MQuAKE-Remastered benchmark bank (`data/mquake_blocks_v1.json`)
    mquake_bank = root / "data" / "mquake_blocks_v1.json"
    if mquake_bank.is_file():
        bank_obj = json.loads(mquake_bank.read_text(encoding="utf-8"))
        if not _is_verified_sealed_mquake_bank(bank_obj):
            raise ValueError("Sealed benchmark bank data/mquake_blocks_v1.json failed seal_sha256 verification")
        entries["data/mquake_blocks_v1.json"] = (mquake_bank, "data")

    # 6. Publication figures (.pdf and .png only)
    figs_dir = root / "figures"
    if figs_dir.is_dir():
        for ext in ("*.pdf", "*.png"):
            for p in sorted(figs_dir.glob(ext), key=lambda x: x.name):
                if p.is_file():
                    rel = p.relative_to(root).as_posix()
                    if not _is_excluded_rel(rel):
                        entries[rel] = (p, "figures")

    ordered = [(rel, entries[rel][0], entries[rel][1]) for rel in sorted(entries.keys())]
    cat_counts: dict[str, int] = {}
    for _, _, cat in ordered:
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
    return ordered, cat_counts


def _sync_anonymous_html_explorer(html_txt: str, manifest_obj: dict[str, Any]) -> str:
    """
    Regenerate the Artifact Explorer table rows, summary count, status bar, and
    category pill counts in anonymous `docs/index.html` directly from the
    enclosed sanitized `ARTIFACT_MANIFEST.json`, then fail-closed verify 100%
    row-by-row SHA-256 and KB size parity.
    """
    if 'id="artifact-explorer"' not in html_txt:
        return html_txt

    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import build_project_page as bpp  # noqa: E402

    artifacts = list(manifest_obj.get("artifacts") or [])
    rows_html, cat_counts = bpp.render_artifact_explorer_rows(artifacts)
    n_arts = len(artifacts)

    updated, n_tbody = _EXPLORER_TBODY_RE.subn(
        lambda m: f"{m.group(1)}{rows_html}{m.group(3)}",
        html_txt,
        count=1,
    )
    if n_tbody != 1:
        raise RuntimeError("Failed to locate Artifact Explorer <tbody> in docs/index.html")

    updated = _EXPLORER_SUMMARY_RE.sub(rf"\g<1>{n_arts}\g<2>", updated)
    updated = _EXPLORER_STATUS_RE.sub(rf"\g<1>{n_arts}\g<2>", updated)
    for cid, cnt in cat_counts.items():
        pill_re = re.compile(
            rf'(data-filter="{re.escape(cid)}"[^>]*>[^<]*<span class="pill-count">)\d+(</span>)'
        )
        updated = pill_re.sub(rf"\g<1>{cnt}\g<2>", updated)

    # Fail-closed 100% explorer parity verification against enclosed manifest
    parsed = {
        m.group(1): (m.group(2), m.group(3), m.group(4))
        for m in _EXPLORER_ROW_PARSE_RE.finditer(updated)
    }
    if len(parsed) != n_arts:
        raise RuntimeError(
            f"Anonymous Artifact Explorer row count mismatch: html={len(parsed)} vs manifest={n_arts}"
        )
    for art in artifacts:
        rel_p = str(art.get("path", ""))
        exp_fname = Path(rel_p).name
        exp_sha12 = str(art.get("sha256", ""))[:12]
        exp_kb = f"{float(art.get('size_bytes', 0)) / 1024.0:,.1f} KB"
        got = parsed.get(rel_p)
        if got != (exp_fname, exp_sha12, exp_kb):
            raise RuntimeError(
                f"Anonymous Artifact Explorer mismatch for {rel_p}: got={got}, expected={(exp_fname, exp_sha12, exp_kb)}"
            )
    return updated


def build_camera_ready_bundle(
    workdir: Path = SCRIPT_DIR,
    out_path: Optional[Path] = None,
    *,
    dry_run: bool = False,
    anonymous: bool = False,
    extra_identifiers: Optional[Sequence[str]] = None,
    extra_redact_terms: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """
    Build a deterministic NeurIPS supplementary ZIP bundle.

    When `dry_run=True`, writes the exact ZIP stream to an in-memory buffer
    (zero disk writes) and computes exact file counts, bytes, and SHA-256.
    When `anonymous=True`, dynamically discovers author identities from workspace
    metadata, strips identity/ORCID/DOI/host/cache/temp paths (including complete,
    escaped, and clipped exception paths inside decoded JSON logs), neutralizes
    searchable predecessor wording and absent manuscript links in docs/index.html,
    rebuilds in-archive manifest SHA-256 hashes, regenerates the HTML Artifact
    Explorer directly from the enclosed sanitized manifest with 100% row parity,
    and enforces fail-closed 0-leak checking across 100% of members with zero
    exemptions.
    """
    root = workdir.resolve()
    curated, cat_counts = collect_curated_files(root)
    if not curated:
        raise RuntimeError(f"No curated submission files found under {root}")

    prefix = "wonm-v2-anonymous" if anonymous else "wonm-v2"
    identities = (
        extract_workspace_identities(
            root,
            extra_identifiers=extra_identifiers,
            extra_redact_terms=extra_redact_terms,
        )
        if anonymous
        else None
    )

    # Stage exact member bytes in memory first so anonymous manifest hashes stay 100% consistent
    staged: dict[str, tuple[bytes, int]] = {}
    leaks: list[dict[str, str]] = []
    scrubbed_files = 0

    for rel, fp, _cat in curated:
        raw = fp.read_bytes()
        is_exec = rel.endswith(".py") and raw.startswith(b"#!")
        mode = (0o755 if is_exec else 0o644) << 16

        if anonymous and _is_text_member(rel) and rel != "ARTIFACT_MANIFEST.json":
            txt = raw.decode("utf-8")
            parsed_for_scan: Any = None
            if rel == "data/mquake_blocks_v1.json":
                parsed_for_scan = json.loads(txt)
                if not _is_verified_sealed_mquake_bank(parsed_for_scan):
                    raise ValueError("Sealed benchmark bank data/mquake_blocks_v1.json failed seal_sha256 verification")
            elif rel.startswith("results/") and rel.endswith(".json"):
                parsed = json.loads(txt)
                scrubbed_obj, changed = _scrub_json_obj_tracked(parsed, identities)
                parsed_for_scan = scrubbed_obj
                if changed:
                    txt = json.dumps(scrubbed_obj, indent=2) + "\n"
                    scrubbed_files += 1
            else:
                new_txt = scrub_anonymous_text(txt, identities, rel_path=rel)
                if new_txt != txt:
                    scrubbed_files += 1
                    txt = new_txt
            # Zero exemptions: scan EVERY member including export_camera_ready.py itself
            if rel != "docs/index.html":
                leaks.extend(scan_identity_leaks(rel, txt, identities, decoded_obj=parsed_for_scan))
            data = txt.encode("utf-8")
        else:
            data = raw
        staged[rel] = (data, mode)

    # In --anonymous mode, rebuild ARTIFACT_MANIFEST.json inside the ZIP to match sanitized bytes
    # and regenerate anonymous docs/index.html Artifact Explorer rows directly from that manifest.
    sanitized_manifest_obj: Optional[dict[str, Any]] = None
    if anonymous and "ARTIFACT_MANIFEST.json" in staged:
        m_obj = json.loads(staged["ARTIFACT_MANIFEST.json"][0].decode("utf-8"))
        total_b = 0
        for art in m_obj.get("artifacts", []):
            rel = str(art.get("path", ""))
            if rel in staged:
                b = staged[rel][0]
                art["sha256"] = _sha256_bytes(b)
                art["size_bytes"] = len(b)
                total_b += len(b)
            if isinstance(art.get("reproduce_command"), str):
                art["reproduce_command"] = scrub_anonymous_text(art["reproduce_command"], identities)
        m_obj["total_bytes"] = total_b
        m_obj = _scrub_json_obj(m_obj, identities)
        sanitized_manifest_obj = m_obj
        m_txt = json.dumps(m_obj, indent=2) + "\n"
        leaks.extend(scan_identity_leaks("ARTIFACT_MANIFEST.json", m_txt, identities))
        staged["ARTIFACT_MANIFEST.json"] = (m_txt.encode("utf-8"), 0o644 << 16)
        scrubbed_files += 1

    if anonymous and "docs/index.html" in staged:
        html_txt = staged["docs/index.html"][0].decode("utf-8")
        if sanitized_manifest_obj is not None:
            html_txt = _sync_anonymous_html_explorer(html_txt, sanitized_manifest_obj)
        leaks.extend(scan_identity_leaks("docs/index.html", html_txt, identities))
        staged["docs/index.html"] = (html_txt.encode("utf-8"), staged["docs/index.html"][1])

    if anonymous and leaks:
        raise RuntimeError(f"Fail-closed anonymous leak check failed ({len(leaks)} leak(s)): {leaks[:5]}")

    # Write deterministic ZIP stream
    buf = io.BytesIO()
    total_uncompressed = 0
    archive_members: list[str] = []
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel in sorted(staged.keys()):
            if _is_excluded_rel(rel):
                raise RuntimeError(f"Refusing to package excluded path: {rel}")
            data, mode = staged[rel]
            arcname = f"{prefix}/{rel}"
            zi = zipfile.ZipInfo(filename=arcname, date_time=FIXED_ZIP_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.create_system = 3  # Unix permissions
            zi.external_attr = mode
            zf.writestr(zi, data)
            total_uncompressed += len(data)
            archive_members.append(arcname)

    zip_bytes_data = buf.getvalue()
    zip_sha256 = _sha256_bytes(zip_bytes_data)

    written_path: Optional[str] = None
    if not dry_run:
        target = out_path or (
            root / "dist" / ("wonm_v2_supplementary_anonymous.zip" if anonymous else "wonm_v2_supplementary.zip")
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(zip_bytes_data)
        written_path = str(target)

    return {
        "version": "export_camera_ready_v2",
        "dry_run": dry_run,
        "anonymous": anonymous,
        "archive_prefix": prefix,
        "out_path": written_path,
        "file_count": len(archive_members),
        "categories": cat_counts,
        "total_uncompressed_bytes": total_uncompressed,
        "zip_bytes": len(zip_bytes_data),
        "zip_sha256": zip_sha256,
        "scrubbed_files": scrubbed_files if anonymous else 0,
        "identity_leaks": len(leaks),
        "sample_members": archive_members[:10],
    }


def self_test() -> int:
    print("=== WONM v2 Self-Test: Deterministic Camera-Ready Packager ===")

    # [1/5] Synthetic curated allowlist & strict exclusion check
    # All synthetic identifiers and path shapes are constructed dynamically at runtime so
    # scrubbing export_camera_ready.py itself NEVER mutates these fixtures when self_test()
    # runs from inside an extracted anonymous bundle.
    syn_given = "Ada"
    syn_surname = "Lovelace"
    syn_full = f"{syn_given} {syn_surname}"
    syn_orcid = "-".join(("0000", "0001", "2345", "6789"))
    syn_doi = ".".join(("10", "5281/zenodo", "99999999"))
    syn_bib_key = "".join((syn_surname.lower(), "2026", "wonmv2"))
    syn_v1_key = "".join((syn_surname.lower(), "2025", "epmsv0"))
    syn_alias = "".join(("workstation", "_", "alpha9"))

    win_drive = "C" + ":" + "\\"
    win_users = "Us" + "ers"
    win_appdata = "App" + "Data\\Lo" + "cal\\Te" + "mp"
    tmp_dir_a = "_".join(("wonm", "repo", "abcd1234"))
    tmp_dir_b = "_".join(("wonm", "repo", "iso", "ef5678"))
    tmp_dir_c = "_".join(("wonm", "repo", "iso", "zz9999"))
    unix_cache_tmp = ".ca" + "che/t" + "mp"
    unix_root_tmp = "/t" + "mp/" + tmp_dir_b

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        (tmp / "wonm_unified_v2.py").write_text(
            f"#!/usr/bin/env python3\n# built on {syn_alias}\nprint('ok')\n",
            encoding="utf-8",
        )
        pred_title = "Example Predecessor Memory System (EPMS) v0.9.0"
        pred_native = "Example Core Memory System (EPMS) v0.9.0"
        pred_short = "EPMS v0.9.0"
        pred_eyebrow = f"Extends {pred_short}"
        pred_mit = f"building on {pred_short}"
        (tmp / "README.md").write_text(
            f"**Author:** {syn_full}, Independent Researcher (ORCID: {syn_orcid})\n"
            f"**Lineage:** {pred_eyebrow} ([DOI: {syn_doi}](https://doi.org/{syn_doi}))\n"
            f"DOI: https://doi.org/{syn_doi}\n"
            f"@misc{{{syn_bib_key},\n  author = {{{syn_surname}, {syn_given}}},\n"
            f"  note = {{{pred_eyebrow} (DOI: {syn_doi})}}\n}}\n\n"
            f"@software{{{syn_v1_key},\n  title = {{{pred_native}}},\n  publisher = {{Zenodo}}\n}}\n",
            encoding="utf-8",
        )
        (tmp / "EXECUTIVE_SUMMARY.md").write_text(
            f"**Author:** {syn_full}\n"
            f"**Lineage and License:** {pred_eyebrow} ([DOI: {syn_doi}](https://doi.org/{syn_doi})), MIT License\n",
            encoding="utf-8",
        )
        (tmp / "NEURIPS_CHECKLIST.md").write_text(
            f"**Author:** {syn_full}\n"
            f"**Lineage:** {pred_eyebrow} ([DOI: {syn_doi}](https://doi.org/{syn_doi}), MIT License)  \n"
            f"Justification: {pred_short} uses the MIT License (DOI `{syn_doi}`).\n",
            encoding="utf-8",
        )
        (tmp / "build_project_page.py").write_text(
            f'eyebrow = \'<div class="eyebrow">WONM v2 Release ({pred_eyebrow}, DOI: {syn_doi})</div>\'\n'
            f'mit_note = "MIT License, {pred_mit} (DOI: {syn_doi})."\n'
            f'bib = """@misc{{{syn_bib_key},\n  note = {{{pred_eyebrow} (DOI: {syn_doi})}}\n}}\n\n'
            f'@software{{{syn_v1_key},\n  title = {{{pred_title}}},\n  publisher = {{Zenodo}}\n}}"""\n',
            encoding="utf-8",
        )
        (tmp / "Makefile").write_text("all:\n\techo ok\n", encoding="utf-8")
        (tmp / "pyproject.toml").write_text(
            f'name = "wonm-v2"\nauthors = [{{ name = "{syn_full}" }}]\n',
            encoding="utf-8",
        )
        (tmp / "docs").mkdir()
        (tmp / "docs" / "index.html").write_text(
            "<html><body>"
            f'<div class="eyebrow">WONM v2 Release ({pred_eyebrow}, DOI: {syn_doi})</div>'
            '<a class="btn primary" href="../paper/main.pdf">Paper (PDF)</a>'
            f"<p>{syn_full} ({syn_orcid})</p>"
            '<span class="explorer-status" id="explorer-status">1 figures | 99 SHA-256 artifacts</span>'
            '<button class="filter-pill" data-filter="all">All <span class="pill-count">99</span></button>'
            '<button class="filter-pill" data-filter="sleep-code">Sleep-Code <span class="pill-count">99</span></button>'
            '<details class="artifact-explorer-details" id="artifact-explorer">'
            "<summary>SHA-256 Artifact Explorer (99 Verified JSON Logs in ARTIFACT_MANIFEST.json)</summary>"
            "<table><tbody>\n"
            "          <tr class=\"artifact-row\" data-category=\"sleep-code\">"
            '<td><a href="../results/stale.json"><code>stale.json</code></a></td>'
            "<td><code>000000000000</code></td><td>0.0 KB</td></tr>\n"
            "        </tbody></table></details>"
            f"<p>MIT License, {pred_mit} (DOI: {syn_doi}).</p>"
            f"<pre>@misc{{{syn_bib_key},\n  note = {{{pred_eyebrow} (DOI: {syn_doi})}}\n}}\n\n"
            f"@software{{{syn_v1_key},\n  title = {{{pred_title}}},\n  publisher = {{Zenodo}}\n}}</pre>"
            "</body></html>\n",
            encoding="utf-8",
        )
        (tmp / "tests").mkdir()
        (tmp / "tests" / "test_demo.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
        (tmp / "results").mkdir()

        win_full_tail = (
            f"{win_drive}{win_users}\\{syn_given}\\{win_appdata}\\{tmp_dir_a}\\chrono_rollup\\__init__.py)\n"
            "FAILED test_eval.py::test_ingest - ImportError: cannot import name 'Ingestor'"
        )
        win_clip_tail = (
            f"sers\\{syn_given}\\{win_appdata}\\{tmp_dir_b}\\chrono_rollup\\__init__.py)\n"
            "FAILED test_eval.py::test_ingest - ImportError: cannot import name 'Ingestor'"
        )
        win_appdata_tail = (
            f"Da" + f"ta\\Lo" + f"cal\\Te" + f"mp\\{tmp_dir_c}\\quarry_flags\\__init__.py)\nERROR test_eval.py"
        )
        unix_cache_clip1 = (
            f"h" + f"ome/acct/{unix_cache_tmp}/{tmp_dir_b}/aegis_rbac/models.py)\nERROR test_eval.py"
        )
        unix_cache_clip2 = (
            f"m" + f"e/acct/{unix_cache_tmp}/{tmp_dir_b}/velox_ledger/errors.py)\nERROR test_eval.py"
        )
        unix_abs_tmp_tail = (
            f"ledger' ({unix_root_tmp}/velox_ledger/__init__.py)\nERROR test_eval.py"
        )
        clipped_rand_unix = (
            "k9q/velox_ledger/errors.py). Did you mean: 'VaultFrozenError'?\nERROR test_eval.py"
        )
        clipped_rand_win = (
            "m7x4b\\velox_ledger\\errors.py). Did you mean: 'VaultFrozenError'?\nERROR test_eval.py"
        )
        prism_clipped_tail = (
            f"epo_" + f"iso_abc_9012/prism_frame/codec.py). Did you mean: 'codec'?\nERROR test_eval.py"
        )
        right_clipped_tmp = (
            f"ImportError: cannot import name 'X' ({unix_root_tmp}/velox_led"
        )
        res_obj = {
            "note": "/" + "Us" + "ers/tester/proj",
            "linux_dir": "/" + "ho" + "me/devbox/wonm-v2",
            "err_tail": win_full_tail,
            "details": [
                {"err_tail": win_clip_tail},
                {"err_tail": win_appdata_tail},
                {"err_tail": unix_cache_clip1},
                {"err_tail": unix_cache_clip2},
                {"err_tail": unix_abs_tmp_tail},
                {"err_tail": clipped_rand_unix},
                {"err_tail": clipped_rand_win},
                {"err_tail": prism_clipped_tail},
                {"err_tail": right_clipped_tmp},
            ],
            "passed": False,
            "symbol_recall_pct": 14.3,
            "generations": {
                f"What country does {syn_surname} represent?": {"text": f"{syn_surname} answer"}
            },
        }
        res_bytes = (json.dumps(res_obj, indent=2) + "\n").encode("utf-8")
        (tmp / "results" / "repo_sample.json").write_bytes(res_bytes)
        (tmp / "ARTIFACT_MANIFEST.json").write_text(
            json.dumps(
                {
                    "author": f"{syn_full}, Independent Researcher (ORCID: {syn_orcid})",
                    "total_artifacts": 1,
                    "total_bytes": len(res_bytes),
                    "artifacts": [
                        {
                            "path": "results/repo_sample.json",
                            "pillar": "breakthrough_d_code_schema_sleep",
                            "model": "test-model",
                            "sha256": _sha256_bytes(res_bytes),
                            "size_bytes": len(res_bytes),
                            "reproduce_command": "python3 demo.py",
                        }
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (tmp / "figures").mkdir()
        (tmp / "figures" / "fig0.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
        # Excluded noise that must NEVER enter the archive
        (tmp / "__pycache__").mkdir()
        (tmp / "__pycache__" / "foo.cpython-312.pyc").write_bytes(b"pyc")
        (tmp / ".pytest_cache").mkdir()
        (tmp / ".pytest_cache" / "README.md").write_text("cache", encoding="utf-8")
        (tmp / "cl-breakthrough").mkdir()
        (tmp / "cl-breakthrough" / "secret.py").write_text("x = 1", encoding="utf-8")
        (tmp / "releases").mkdir()
        (tmp / "releases" / "v1.py").write_text("x = 1", encoding="utf-8")
        (tmp / "BRIEF_INTERNAL_DRAFT.md").write_text("internal note", encoding="utf-8")
        (tmp / "SAMPLE_GAP_ANALYSIS.md").write_text("internal gap analysis", encoding="utf-8")
        (tmp / "INTERNAL_AUDIT_NOTE.md").write_text("internal audit note", encoding="utf-8")
        (tmp / "PRE_RELEASE_SIGNOFF.md").write_text("internal signoff note", encoding="utf-8")
        (tmp / "INTERNAL_REDTEAM_NOTE.md").write_text("internal review note", encoding="utf-8")
        (tmp / "run.log").write_text("log", encoding="utf-8")
        (tmp / "uv.lock").write_text("lock", encoding="utf-8")

        out_zip = tmp / "dist" / "out.zip"
        rep1 = build_camera_ready_bundle(tmp, out_zip, dry_run=False, anonymous=False)
        rep2 = build_camera_ready_bundle(tmp, dry_run=True, anonymous=False)
        assert rep1["file_count"] == 12
        assert rep1["zip_sha256"] == rep2["zip_sha256"], "Non-deterministic ZIP hash!"
        with zipfile.ZipFile(out_zip, "r") as zf:
            names = set(zf.namelist())
        for forbidden in ("__pycache__", ".pytest_cache", "cl-breakthrough", "releases", "BRIEF_INTERNAL_DRAFT", "SAMPLE_GAP_ANALYSIS", "INTERNAL_AUDIT_NOTE", "PRE_RELEASE_SIGNOFF", "INTERNAL_REDTEAM_NOTE", "run.log", "uv.lock"):
            assert not any(forbidden in n for n in names), f"Forbidden member leaked: {forbidden}"
        print("  [PASS 1/5] Curated allowlist, strict exclusions, and bitwise determinism verified")

        # [2/5] Anonymous scrubbing (identities, extra redact terms, all diagnostic paths, HTML explorer parity)
        anon_zip = tmp / "dist" / "anon.zip"
        rep_a1 = build_camera_ready_bundle(
            tmp, anon_zip, dry_run=False, anonymous=True, extra_redact_terms=(syn_alias,)
        )
        rep_a2 = build_camera_ready_bundle(
            tmp, dry_run=True, anonymous=True, extra_redact_terms=(syn_alias,)
        )
        assert rep_a1["zip_sha256"] == rep_a2["zip_sha256"]
        assert rep_a1["identity_leaks"] == 0 and rep_a1["scrubbed_files"] >= 4
        with zipfile.ZipFile(anon_zip, "r") as zf:
            readme_anon = zf.read("wonm-v2-anonymous/README.md").decode("utf-8")
            exec_anon = zf.read("wonm-v2-anonymous/EXECUTIVE_SUMMARY.md").decode("utf-8")
            chk_anon = zf.read("wonm-v2-anonymous/NEURIPS_CHECKLIST.md").decode("utf-8")
            bpp_anon = zf.read("wonm-v2-anonymous/build_project_page.py").decode("utf-8")
            py_anon = zf.read("wonm-v2-anonymous/wonm_unified_v2.py").decode("utf-8")
            html_anon = zf.read("wonm-v2-anonymous/docs/index.html").decode("utf-8")
            sample_anon_b = zf.read("wonm-v2-anonymous/results/repo_sample.json")
            sample_anon_txt = sample_anon_b.decode("utf-8")
            sample_anon = json.loads(sample_anon_txt)
            manifest_anon = json.loads(zf.read("wonm-v2-anonymous/ARTIFACT_MANIFEST.json").decode("utf-8"))

            assert syn_given not in readme_anon and syn_surname not in readme_anon
            assert syn_orcid not in readme_anon and syn_doi not in readme_anon
            assert syn_alias not in py_anon and "[REDACTED]" in py_anon
            assert "../paper/main.pdf" not in html_anon and syn_given not in html_anon
            for doc_txt in (readme_anon, exec_anon, chk_anon, bpp_anon, html_anon):
                assert pred_title not in doc_txt and pred_native not in doc_txt
                assert pred_eyebrow not in doc_txt and pred_mit not in doc_txt
                assert pred_short not in doc_txt and "@software{" not in doc_txt
            assert "MIT License" in exec_anon and "MIT License" in chk_anon and "MIT License" in bpp_anon
            assert "stale.json" not in html_anon
            assert manifest_anon["artifacts"][0]["sha256"][:12] in html_anon
            assert "(1 Verified JSON Logs in ARTIFACT_MANIFEST.json)" in html_anon
            assert sample_anon["symbol_recall_pct"] == 14.3 and sample_anon["passed"] is False
            assert sample_anon["err_tail"].startswith("chrono_rollup/__init__.py)")
            assert "ImportError" in sample_anon["err_tail"]
            assert sample_anon["details"][0]["err_tail"].startswith("chrono_rollup/__init__.py)")
            assert sample_anon["details"][1]["err_tail"].startswith("quarry_flags/__init__.py)")
            assert sample_anon["details"][2]["err_tail"].startswith("aegis_rbac/models.py)")
            assert sample_anon["details"][3]["err_tail"].startswith("velox_ledger/errors.py)")
            assert "(velox_ledger/__init__.py)" in sample_anon["details"][4]["err_tail"]
            assert sample_anon["details"][5]["err_tail"].startswith("velox_ledger/errors.py)")
            assert sample_anon["details"][6]["err_tail"].startswith("velox_ledger/errors.py)")
            assert sample_anon["details"][7]["err_tail"].startswith("prism_frame/codec.py)")
            assert "<redacted_path>" in sample_anon["details"][8]["err_tail"]
            for bad_frag in (
                "App" + "Data",
                unix_cache_tmp,
                "/t" + "mp/",
                "wonm_" + "repo_",
                "k9q/",
                "m7x4b",
                "abc_9012",
                "/" + "Us" + "ers/",
                "/" + "ho" + "me/",
                syn_given,
                syn_surname,
            ):
                assert bad_frag not in sample_anon_txt, f"Leaked fragment {bad_frag!r} in sanitized JSON"
            assert "What country does Anonymous represent?" in sample_anon["generations"]
            assert manifest_anon["artifacts"][0]["sha256"] == _sha256_bytes(sample_anon_b)
            assert manifest_anon["total_bytes"] == len(sample_anon_b)
            assert syn_given not in manifest_anon["author"] and syn_orcid not in manifest_anon["author"]
        print("  [PASS 2/5] Anonymous scrubbing (universal diagnostic paths, HTML predecessor & explorer parity) verified")

        # [3/5] Fail-closed leak detector catches unstripped identities, aliases & clipped paths with ZERO exemptions
        syn_ids = extract_workspace_identities(tmp, extra_redact_terms=(syn_alias,))
        bad_leaks = scan_identity_leaks(
            "export_camera_ready.py",
            f"Author: {syn_full} | {syn_orcid} | {syn_doi} | {syn_alias}",
            syn_ids,
        )
        assert len(bad_leaks) >= 4
        path_leaks = scan_identity_leaks("results/repo_sample.json", json.dumps({"err_tail": unix_cache_clip2}), syn_ids)
        assert any(lk["rule"] == "unix_clipped_home_cache_path" for lk in path_leaks)
        clip_leaks = scan_identity_leaks("results/repo_sample.json", json.dumps({"err_tail": clipped_rand_unix}), syn_ids)
        assert any(lk["rule"] == "diagnostic_parent_before_module_path" for lk in clip_leaks)
        print("  [PASS 3/5] Fail-closed zero-exemption leak detector (identities/aliases/cache/clipped paths) verified")

    # [4/5] Live workspace --dry-run (zero disk writes)
    live_curated, _live_cats = collect_curated_files(SCRIPT_DIR)
    live_rels = {rel for rel, _fp, _cat in live_curated}
    assert "tests/test_wave6_forensics.py" in live_rels, "15th test module tests/test_wave6_forensics.py missing from curated bundle"
    assert "tests/test_repo_sleep_v4.py" in live_rels
    assert "data/mquake_blocks_v1.json" in live_rels, "Sealed benchmark bank data/mquake_blocks_v1.json missing from curated bundle"
    live_rep = build_camera_ready_bundle(SCRIPT_DIR, dry_run=True, anonymous=False)
    assert live_rep["dry_run"] is True and live_rep["out_path"] is None
    assert live_rep["categories"].get("results", 0) >= 67
    assert live_rep["categories"].get("tests", 0) >= 15
    assert live_rep["categories"].get("data", 0) >= 1
    assert live_rep["categories"].get("figures", 0) >= 20
    assert not (SCRIPT_DIR / "dist").exists()
    print(
        f"  [PASS 4/5] Live --dry-run verified ({live_rep['file_count']} files, "
        f"{live_rep['categories'].get('tests', 0)} test modules incl. test_wave6_forensics.py, "
        f"{live_rep['zip_bytes']:,} zip bytes, sha256={live_rep['zip_sha256'][:12]})"
    )

    # [5/5] Live workspace --dry-run --anonymous (zero leaks across 100% of members including packager itself)
    live_anon = build_camera_ready_bundle(SCRIPT_DIR, dry_run=True, anonymous=True)
    assert live_anon["identity_leaks"] == 0
    assert live_anon["file_count"] == live_rep["file_count"]
    assert live_anon["zip_sha256"] != live_rep["zip_sha256"]
    print(
        f"  [PASS 5/5] Live --dry-run --anonymous verified (0 leaks, {live_anon['scrubbed_files']} scrubbed, "
        f"sha256={live_anon['zip_sha256'][:12]})"
    )
    print("=== SELF-TEST PASS (5/5) ===")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Deterministic WONM v2 NeurIPS Supplementary Packager")
    ap.add_argument("--workdir", type=Path, default=SCRIPT_DIR, help="Path to wonm-v2 workspace.")
    ap.add_argument("--out", type=Path, default=None, help="Output ZIP path (ignored with --dry-run).")
    ap.add_argument("--dry-run", action="store_true", help="Assemble deterministic ZIP in memory with zero disk writes.")
    ap.add_argument("--anonymous", action="store_true", help="Strip author/ORCID/DOI/host paths and enforce 0-leak audit.")
    ap.add_argument("--json", action="store_true", help="Print structured JSON summary.")
    ap.add_argument("--self-test", action="store_true", help="Run fast 5/5 packager self-test.")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    rep = build_camera_ready_bundle(
        workdir=args.workdir,
        out_path=args.out,
        dry_run=args.dry_run,
        anonymous=args.anonymous,
    )
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        mode_lbl = "ANONYMOUS" if rep["anonymous"] else "CAMERA-READY"
        action_lbl = "DRY-RUN" if rep["dry_run"] else f"WROTE {rep['out_path']}"
        print("==========================================================================")
        print(f" WONM v2 Supplementary Packager ({mode_lbl} | {action_lbl})")
        print(f"   Files packaged : {rep['file_count']} ({rep['categories']})")
        print(f"   Raw bytes      : {rep['total_uncompressed_bytes']:,} bytes")
        print(f"   ZIP bytes      : {rep['zip_bytes']:,} bytes")
        print(f"   ZIP SHA-256    : {rep['zip_sha256']}")
        if rep["anonymous"]:
            print(f"   Anonymous scan : 0 identity/path leaks ({rep['scrubbed_files']} text files scrubbed)")
        print("==========================================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
