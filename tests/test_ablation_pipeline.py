import os
import json
from pathlib import Path

import pytest

SUMMARY_PATH = Path("real_ablation_outputs_demo/ablation_summary_all_scenes.json")
AUTOGEN_DIR = Path("tex/autogen")
MAKEFILE_PATH = Path("Makefile")

EXPECTED_VARIANTS = ["no_ncf", "no_gate", "tgs_full"]
EXPECTED_LABEL_SNIPPET = "TGS (ours)"


@pytest.fixture
def summary():
    """Load the ablation summary JSON and sanity-check top-level structure."""
    assert SUMMARY_PATH.is_file(), f"Summary JSON not found: {SUMMARY_PATH}"
    with SUMMARY_PATH.open("r") as f:
        data = json.load(f)
    assert isinstance(data, list) and len(data) > 0, "Summary should be a non-empty list of scenes"
    return data


def test_summary_has_expected_keys(summary):
    """Each scene JSON should have scene_id, variants, temporal_metrics, and the three variants."""
    for scene in summary:
        assert "scene_id" in scene, "scene_id missing in scene entry"
        assert "variants" in scene, "variants missing in scene entry"
        assert "temporal_metrics" in scene, "temporal_metrics missing in scene entry"

        variants = scene["variants"]
        for v in EXPECTED_VARIANTS:
            assert v in variants, f"Variant '{v}' missing in scene {scene['scene_id']}"
            # basic metric keys
            for key in ["psnr_mean", "ssim_mean", "lpips_mean"]:
                assert key in variants[v], f"Metric '{key}' missing for variant '{v}' in scene {scene['scene_id']}"

        tm = scene["temporal_metrics"]
        for metric_name in ["tLPIPS", "flicker"]:
            assert metric_name in tm, f"Temporal metric '{metric_name}' missing in scene {scene['scene_id']}"
            for v in EXPECTED_VARIANTS:
                assert v in tm[metric_name], f"Temporal metric '{metric_name}' missing for variant '{v}'"


def test_metrics_table_contains_expected_variants():
    """metrics_table.tex should exist and contain the pretty variant labels (e.g. 'TGS (ours)')."""
    metrics_tex = AUTOGEN_DIR / "metrics_table.tex"
    assert metrics_tex.is_file(), f"{metrics_tex} not found; did make_ablation_tex.py run?"

    text = metrics_tex.read_text()
    # Check that the human-readable labels appear
    assert "No NCF" in text, "Expected 'No NCF' row in metrics_table.tex"
    assert "NCF (no gating)" in text, "Expected 'NCF (no gating)' row in metrics_table.tex"
    assert EXPECTED_LABEL_SNIPPET in text, f"Expected '{EXPECTED_LABEL_SNIPPET}' row in metrics_table.tex"


def test_temporal_table_contains_expected_variants():
    """temporal_table.tex should exist and list the same methods."""
    temporal_tex = AUTOGEN_DIR / "temporal_table.tex"
    assert temporal_tex.is_file(), f"{temporal_tex} not found; did make_ablation_tex.py run?"

    text = temporal_tex.read_text()
    assert "No NCF" in text, "Expected 'No NCF' row in temporal_table.tex"
    assert "NCF (no gating)" in text, "Expected 'NCF (no gating)' row in temporal_table.tex"
    assert EXPECTED_LABEL_SNIPPET in text, f"Expected '{EXPECTED_LABEL_SNIPPET}' row in temporal_table.tex"


def test_captions_exist_for_all_scenes(summary):
    """Each scene should have a caption_<scene_id>.tex under tex/autogen/captions/."""
    captions_dir = AUTOGEN_DIR / "captions"
    assert captions_dir.is_dir(), f"Captions dir not found: {captions_dir}"

    for scene in summary:
        scene_id = scene["scene_id"]
        caption_path = captions_dir / f"caption_{scene_id}.tex"
        assert caption_path.is_file(), f"Caption file missing for scene {scene_id}: {caption_path}"

        text = caption_path.read_text()
        # Weak checks: mention of TGS and at least one metric name
        assert "TGS" in text or "TGS (ours)" in text, f"Caption for {scene_id} does not mention TGS"
        assert "PSNR" in text or "LPIPS" in text or "tLPIPS" in text, (
            f"Caption for {scene_id} does not mention any metrics"
        )


def test_makefile_paper_depends_on_ablation_tex():
    """Ensure 'paper' target has 'ablation_tex' as a dependency so we don't ship stale tables."""
    assert MAKEFILE_PATH.is_file(), "Makefile not found in project root"
    text = MAKEFILE_PATH.read_text()

    # Find the 'paper:' line
    paper_lines = [line for line in text.splitlines() if line.strip().startswith("paper:")]
    assert paper_lines, "No 'paper:' target found in Makefile"

    # Check at least one of the lines lists ablation_tex
    for line in paper_lines:
        deps = line.split(":")[1].split()
        if "ablation_tex" in deps:
            break
    else:
        pytest.fail("Makefile target 'paper' does not depend on 'ablation_tex'")
