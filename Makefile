# Top-level Makefile for ablation eval -> TeX -> paper
# Usage: make ablation_all DATA_ROOT=/path/to/real_dataset CHECKPOINT=/path/to/ckpt.pt

DATA_ROOT ?= /path/to/real_dataset
CHECKPOINT ?= checkpoints/tgs_real_scene.pt

ABLAT_OUT := real_ablation_outputs
ABLAT_SUMMARY := $(ABLAT_OUT)/ablation_summary_all_scenes.json
TEX_AUTOGEN := tex/autogen

.PHONY: all ablation_eval ablation_tex ablation_all paper ncf_paper

# Default target: build papers
all: paper ncf_paper

# Build NCF paper
ncf_paper:
	latexmk -pdf NCF_RF_Tracking_Paper.tex

# 1) Run real-data evaluation (renders + metrics + per-scene JSON + summary)
ablation_eval:
	@echo "Running ablation evaluation..."
	@if [ ! -d "$(DATA_ROOT)" ]; then \
		echo "Error: DATA_ROOT '$(DATA_ROOT)' does not exist."; \
		echo "Usage: make ablation_eval DATA_ROOT=/path/to/your/dataset"; \
		exit 1; \
	fi
	python3 code/evaluate_real_ablation.py \
		--data-root $(DATA_ROOT) \
		--checkpoint $(CHECKPOINT) \
		--out-dir $(ABLAT_OUT)

# 2) Convert JSON summary -> LaTeX tables + captions
ablation_tex: 
	@if [ -f "$(ABLAT_SUMMARY)" ]; then \
		echo "Converting ablation results to LaTeX..."; \
		python3 tools/make_ablation_tex.py \
			--summary $(ABLAT_SUMMARY) \
			--out-tex-dir $(TEX_AUTOGEN); \
	else \
		echo "Warning: $(ABLAT_SUMMARY) not found. Skipping ablation table generation."; \
		echo "Run 'make ablation_eval DATA_ROOT=/path/to/dataset' first."; \
	fi

# 3) Convenience: do both
ablation_all: ablation_eval ablation_tex

# 4) Full paper build (try ablation tables, then build regardless)
paper: 
	@$(MAKE) ablation_tex || true
	latexmk -pdf TGS_CVPR2026_Paper.tex

# Quick paper builds without dependencies
paper-only:
	latexmk -pdf TGS_CVPR2026_Paper.tex

ncf-only:
	latexmk -pdf NCF_RF_Tracking_Paper.tex
