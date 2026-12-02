"""Generate the supported-resource catalog without resolving SPINE custom tags."""

import contextlib
import io
import tempfile
from pathlib import Path

import yaml

from spine_prod.config import ConfigManager


def document(path):
    """Read declarative metadata; BaseLoader neither executes tags nor downloads."""
    return yaml.load(path.read_text(), Loader=yaml.BaseLoader) or {}


def cell(value):
    return str(value or "Not recorded").replace("|", "\\|").replace("\n", " ")


def provenance(path, root):
    """Use explicit bundle metadata, falling back to its included model wrapper."""
    data = document(path)
    meta = dict(data.get("__meta__", {}))
    includes = data.get("include", [])
    if isinstance(includes, str):
        includes = [includes]
    for include in includes:
        if "model/" not in include:
            continue
        candidates = (path.parent / include, root / "config" / include)
        target = next((p for p in candidates if p.is_file()), None)
        if target:
            for key, value in document(target).get("__meta__", {}).items():
                meta.setdefault(key, value)
    return meta


def generate(root, destination, ref="main"):
    """Catalog current files and use the actual CLI resolver for latest selection."""
    root, destination = Path(root), Path(destination)
    manager = ConfigManager(root)
    url = f"https://github.com/DeepLearnPhysics/spine-prod/blob/{ref}/"

    def link(path):
        relative = path.relative_to(root).as_posix()
        return f"[`{path.name}`]({url}{relative})"

    families = ("infer", "convert", "train")
    detectors = sorted(
        {
            p.name
            for family in families
            for p in (root / "config" / family).iterdir()
            if p.is_dir() and p.name != "common" and not p.name.startswith(".")
        }
    )
    lines = [
        "# Supported configurations",
        "",
        "Generated from the repository on every documentation build. This page describes",
        "the checked-out docs version: RTD `latest` tracks the development branch; a",
        "release version is a fixed snapshot. CLI `infer/DETECTOR/latest` composes",
        "component revisions and need not equal the newest dated full-chain bundle.",
        "",
        "Dataset labels are copied from explicit `__meta__` fields (including the",
        "included model wrapper). Missing provenance is shown as **Not recorded**.",
        "A training recipe or filename is not evidence of the dataset used for weights.",
        "",
        "| Detector | Inference | Conversion | Training recipes | Pipelines |",
        "| --- | --- | --- | --- | --- |",
    ]
    for detector in detectors:
        counts = [
            len(list((root / "config" / family / detector).rglob("*.yaml")))
            for family in families
        ]
        pipelines = sorted((root / "pipelines" / detector).glob("*.yaml"))
        availability = ["Available" if count else "—" for count in counts]
        if counts[0] and not list(
            (root / "config/infer" / detector).glob("full_chain_*.yaml")
        ):
            availability[0] = "Components only"
        lines.append(
            f"| [{detector}](#{detector}) | "
            + " | ".join(availability)
            + f" | {len(pipelines) or '—'} |"
        )
    for detector in detectors:
        lines += ["", f"## {detector}", ""]
        infer = root / "config/infer" / detector
        if infer.is_dir():
            with (
                tempfile.TemporaryDirectory() as tmp,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                selected = Path(manager.create_latest_config(detector, Path(tmp)))
                includes = document(selected)["include"]
            complete = any("/model/" in include for include in includes)
            if not complete:
                lines += [
                    "**Components only:** no inference model is supplied. These fragments",
                    "support training workflows; this is not a released inference chain.",
                    "",
                ]
            lines += [
                (
                    f"**CLI latest:** `infer/{detector}/latest`"
                    if complete
                    else "**Resolver preview (incomplete):**"
                ),
                "",
                "| Selected component | Training dataset | Details |",
                "| --- | --- | --- |",
            ]
            for include in includes:
                path = root / "config" / include
                meta = provenance(path, root)
                lines.append(
                    f"| {link(path)} | {cell(meta.get('training_set'))} | "
                    f"{cell(meta.get('training_description') or meta.get('description'))} |"
                )
            lines += [
                "",
                "**Dated inference bundles** (newest revision first):",
                "",
                "| Config | Training dataset | Training recipe | Details |",
                "| --- | --- | --- | --- |",
            ]
            for path in sorted(
                infer.glob("full_chain_*.yaml"),
                key=lambda p: (manager.extract_version(p) or "", p.name),
                reverse=True,
            ):
                meta = provenance(path, root)
                lines.append(
                    f"| {link(path)} | {cell(meta.get('training_set'))} | "
                    f"{cell(meta.get('training_recipe'))} | "
                    f"{cell(meta.get('training_description') or meta.get('description'))} |"
                )
        for label, pattern in (
            ("Conversion bundles", f"config/convert/{detector}/truth_*.yaml"),
            ("Training recipes", f"config/train/{detector}/**/train_*.yaml"),
            ("Pipelines", f"pipelines/{detector}/*.yaml"),
        ):
            paths = sorted(root.glob(pattern))
            if paths:
                lines += ["", f"**{label}:**", ""]
                # Full relative path distinguishes equally dated component trainers.
                lines += [f"- {link(p)} — `{p.relative_to(root)}`" for p in paths]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n")
