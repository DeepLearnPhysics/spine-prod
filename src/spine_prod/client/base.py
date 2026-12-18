"""Shared batch client utilities."""

import json
from datetime import datetime
from pathlib import Path

from jinja2 import Template

from ..paths import cli_path


class BatchClient:
    """Shared functionality for batch scheduler clients."""

    script_suffix = ".sh"

    def __init__(self, basedir: Path, jobs_dir: Path):
        """Initialize the batch client.

        Parameters
        ----------
        basedir : Path
            Base directory of spine-prod
        jobs_dir : Path
            Directory for storing job artifacts
        """
        self.basedir = basedir
        self.jobs_dir = jobs_dir

    def load_template(self, template_name: str) -> Template:
        """Load a job template by name."""
        template_path = self.basedir / "templates" / template_name
        if not template_path.exists():
            raise FileNotFoundError(f"Template not found: {template_path}")
        with open(template_path, "r", encoding="utf-8") as f:
            template = Template(f.read())
            template.globals["sprod_entry"] = str(cli_path())
            return template

    def render_job(self, template_name, **context):
        """Render a prepared workload for this execution backend."""
        return self.load_template(template_name).render(**context)

    def create_job_dir(self, job_name: str) -> Path:
        """Create an automatically named run directory."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        job_dir = self.jobs_dir / f"{timestamp}_{job_name}"
        job_dir.mkdir(parents=True, exist_ok=True)
        return job_dir

    def save_job_metadata(self, job_dir: Path, metadata: dict):
        """Save job metadata for tracking."""
        metadata_path = job_dir / "job_metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    def submit(self, script_path: Path, dry_run: bool = False) -> str | None:
        """Submit a batch script and return its job ID."""
        raise NotImplementedError

    def graceful_stop(self, job_id: str, dry_run: bool = False) -> None:
        """Request graceful completion of a running SPINE training job."""
        raise NotImplementedError

    def format_dependency(self, dependency: str | None) -> str | None:
        """Format a dependency string for scheduler directives."""
        return dependency

    def dependency_afterok(self, job_id: str) -> str:
        """Build an afterok dependency for a single upstream job."""
        return f"afterok:{job_id}"
