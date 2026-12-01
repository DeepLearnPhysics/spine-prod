"""Keep generated support/provenance listings aligned with actual resources."""

import runpy
from pathlib import Path

import pytest

CATALOG = runpy.run_path(str(Path(__file__).resolve().parents[2] / "docs/catalog.py"))


@pytest.fixture
def catalog_root(tmp_path):
    (tmp_path / "templates").mkdir()
    (tmp_path / "templates/profiles.yaml").write_text("profiles: {}\ndetectors: {}\n")
    for family in ("infer", "convert", "train"):
        (tmp_path / "config" / family / "common").mkdir(parents=True)
    model = tmp_path / "config/infer/example/model"
    model.mkdir(parents=True)
    (model / "model_260101.yaml").write_text(
        '__meta__: {training_set: "v0"}\nweight: !download {url: never-fetch-this}\n'
    )
    (model.parent / "full_chain_260101.yaml").write_text(
        "include: [model/model_260101.yaml]\n"
    )
    return tmp_path


def test_catalog_updates_latest_and_lists_new_detector(catalog_root):
    output = catalog_root / "catalog.md"
    generate = CATALOG["generate"]
    generate(catalog_root, output)
    assert "[example](#example)" in output.read_text()
    assert "[common]" not in output.read_text()
    model = catalog_root / "config/infer/example/model/model_260202.yaml"
    model.write_text('__meta__: {training_set: "v1"}\n')
    generate(catalog_root, output, ref="release-commit")
    selected = output.read_text().split("**Dated inference bundles**")[0]
    assert "model_260202.yaml" in selected
    assert "model_260101.yaml" not in selected
    assert "| v1 |" in selected
    assert "/blob/release-commit/" in selected


def test_provenance_falls_back_to_model_but_preserves_bundle(catalog_root):
    path = catalog_root / "config/infer/example/full_chain_260101.yaml"
    provenance = CATALOG["provenance"]
    assert provenance(path, catalog_root)["training_set"] == "v0"
    path.write_text(
        '__meta__: {training_set: "v2"}\ninclude: [model/model_260101.yaml]\n'
    )
    assert provenance(path, catalog_root)["training_set"] == "v2"


def test_missing_provenance_is_explicit(catalog_root):
    model = catalog_root / "config/infer/example/model/model_260101.yaml"
    model.write_text("model: {}\n")
    output = catalog_root / "catalog.md"
    CATALOG["generate"](catalog_root, output)
    assert "| Not recorded |" in output.read_text()


def test_partial_detector_is_not_advertised_as_released_inference(catalog_root):
    partial = catalog_root / "config/infer/partial/base"
    partial.mkdir(parents=True)
    (partial / "base_260101.yaml").write_text("base: {}\n")
    output = catalog_root / "catalog.md"
    CATALOG["generate"](catalog_root, output)
    text = output.read_text()
    assert "[partial](#partial) | Components only" in text
    assert "**CLI latest:** `infer/partial/latest`" not in text
    assert "no inference model is supplied" in text
