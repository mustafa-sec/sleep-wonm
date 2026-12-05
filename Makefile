SHELL := /bin/bash
UV_CACHE_DIR ?= /tmp/uv-cache
SANITIZE := scripts/sanitize_check.py

.PHONY: all test manifest manifest-update stats demo figs pdf audit sanitize camera-ready-dryrun verify-anon-pdfs verify-all fold-wave6a help

help:
	@echo "WONM v2 top-level reproducibility targets:"
	@echo "  make demo                Run <5s self-contained WONMSleepEngine quickstart"
	@echo "  make test                Run full CPU pytest regression and invariant suite (all 15 test modules)"
	@echo "  make manifest            Verify SHA-256 hashes in ARTIFACT_MANIFEST.json"
	@echo "  make stats               Recompute ROC/PR plateau and hypothesis-test audits"
	@echo "  make figs                Generate figures via paper/Makefile"
	@echo "  make fold-wave6a         One-command Wave 6A/6B/6D/Code-v4 re-fold (figs + analysis + stats + manifest + docs + claims)"
	@echo "  make pdf                 Build paper/main.pdf via paper/Makefile"
	@echo "  make audit               Run claim verification and paper-number audit"
	@echo "  make sanitize            Verify 0 sanitizer violations across release targets"
	@echo "  make camera-ready-dryrun Dry-run deterministic supplementary packager (standard + anonymous)"
	@echo "  make verify-anon-pdfs    Compile live anonymous PDFs in temp dir and audit page 1, metadata, and 9-page boundary"
	@echo "  make verify-all          Run one-command self-tests, full pytest (15 modules), dry-run export, anon PDFs, manifest, checklist, and bundle gates"
	@echo "  make all                 Run demo, test, manifest, stats, figs, pdf, audit, sanitize"

demo:
	@if python3 -c "import torch, numpy" >/dev/null 2>&1; then \
		python3 quickstart_demo.py; \
	else \
		UV_CACHE_DIR=$(UV_CACHE_DIR) uv run --no-project --python 3.12 --with torch --with numpy python quickstart_demo.py; \
	fi

test:
	@if python3 -c "import torch, numpy, pytest" >/dev/null 2>&1; then \
		python3 -m pytest -q tests/; \
	else \
		UV_CACHE_DIR=$(UV_CACHE_DIR) uv run --no-project --python 3.12 --with torch --with numpy --with pytest python -m pytest -q tests/; \
	fi

manifest:
	python3 build_artifact_manifest.py --check

manifest-update:
	python3 build_artifact_manifest.py

stats:
	python3 analyze_sensitivity_roc.py
	python3 statistical_significance.py

figs:
	$(MAKE) -C paper figs

pdf:
	$(MAKE) -C paper pdf

audit:
	$(MAKE) -C paper audit

sanitize:
	python3 $(SANITIZE) README.md EXECUTIVE_SUMMARY.md REPRODUCIBILITY.md NEURIPS_CHECKLIST.md Makefile pyproject.toml quickstart_demo.py wonm_unified_v2.py export_camera_ready.py statistical_significance.py build_artifact_manifest.py build_project_page.py analyze_baselines_cl.py analyze_n10k_horizon.py analyze_gemma4_ortho.py analyze_theorem5_depth3.py analyze_natural_5schema.py analyze_wave6.py plot_architecture_figure.py plot_wave6_figures.py prepare_mquake_blocks.py mquake_real_rem.py cross_epoch_donor_rem.py zerobuf_factorial_ablation.py wonm_repo_sleep_v4.py check_neurips_checklist.py verify_submission_bundle.py docs/index.html paper/main_neurips9.tex tests/test_breakthroughs_v2_invariants.py tests/test_moonshots_v2_invariants.py tests/test_unified_v2_api.py tests/test_wave5_qwen3_guards.py tests/test_wave6_forensics.py tests/test_analyze_wave6.py tests/test_cross_epoch_donor_rem.py tests/test_mquake_real_rem.py tests/test_zerobuf_factorial.py tests/test_repo_sleep_v4.py tests/test_release_gate_e2e.py
	$(MAKE) -C paper sanitize

camera-ready-dryrun:
	python3 export_camera_ready.py --dry-run
	python3 export_camera_ready.py --dry-run --anonymous

verify-anon-pdfs:
	python3 verify_submission_bundle.py --verify-anon-pdfs

verify-all:
	@if python3 -c "import torch, numpy, pytest" >/dev/null 2>&1; then \
		set -e; \
		python3 wonm_unified_v2.py --self-test; \
		python3 zerobuf_factorial_ablation.py --self-test; \
		python3 cross_epoch_donor_rem.py --self-test; \
		python3 mquake_real_rem.py --self-test; \
		python3 wonm_repo_sleep_v4.py --self-test; \
	else \
		UV_CACHE_DIR=$(UV_CACHE_DIR) uv run --no-project --python 3.12 --with torch --with numpy --with pytest bash -euo pipefail -c '\
			python wonm_unified_v2.py --self-test && \
			python zerobuf_factorial_ablation.py --self-test && \
			python cross_epoch_donor_rem.py --self-test && \
			python mquake_real_rem.py --self-test && \
			python wonm_repo_sleep_v4.py --self-test'; \
	fi
	python3 analyze_n10k_horizon.py --self-test
	python3 analyze_gemma4_ortho.py --self-test
	python3 analyze_baselines_cl.py --self-test
	python3 analyze_theorem5_depth3.py --self-test
	python3 analyze_natural_5schema.py --self-test
	python3 analyze_wave6.py --self-test
	python3 prepare_mquake_blocks.py --self-test
	@if python3 -c "import numpy, matplotlib" >/dev/null 2>&1; then \
		set -e; \
		python3 plot_architecture_figure.py --self-test; \
		python3 plot_wave6_figures.py --self-test; \
	else \
		UV_CACHE_DIR=$(UV_CACHE_DIR) uv run --no-project --python 3.12 --with numpy --with matplotlib bash -euo pipefail -c '\
			python plot_architecture_figure.py --self-test && \
			python plot_wave6_figures.py --self-test'; \
	fi
	python3 statistical_significance.py --self-test
	python3 export_camera_ready.py --self-test
	$(MAKE) test
	$(MAKE) camera-ready-dryrun
	@if command -v tectonic >/dev/null 2>&1; then \
		$(MAKE) verify-anon-pdfs; \
	else \
		echo "Skipping verify-anon-pdfs (tectonic not installed)"; \
	fi
	python3 build_artifact_manifest.py --check
	python3 build_project_page.py --check
	python3 check_neurips_checklist.py
	python3 verify_submission_bundle.py
	$(MAKE) sanitize

fold-wave6a:
	@if python3 -c "import numpy, matplotlib" >/dev/null 2>&1; then \
		python3 plot_wave6_figures.py --dual-only --cross-epoch-stem fig_cross_epoch_donor_swap --mquake-stem fig_mquake_real_rem --out-dir figures; \
	else \
		UV_CACHE_DIR=$(UV_CACHE_DIR) uv run --no-project --python 3.12 --with numpy --with matplotlib python3 plot_wave6_figures.py --dual-only --cross-epoch-stem fig_cross_epoch_donor_swap --mquake-stem fig_mquake_real_rem --out-dir figures; \
	fi
	python3 analyze_wave6.py --only all --out results/wave6e_sleepcode_v4_analysis.json
	python3 statistical_significance.py
	python3 build_artifact_manifest.py
	python3 build_project_page.py
	python3 verify_v2_claims.py --strict

all: demo test manifest stats figs pdf audit sanitize
