# Development

## Contributing

### Adding New Profiles

Edit `templates/profiles.yaml`:

```yaml
profiles:
  my_custom_profile:
    site: s3df
    allocation_role: single_gpu
    gpu_mem: 40g
    partition: my_partition
    gpus: 1
    cpus_per_task: 16
    mem_per_cpu: 8g
    time: "6:00:00"
    description: "My custom profile description"
```

### Adding Detector Defaults

Edit `templates/profiles.yaml`:

```yaml
detectors:
  my_detector:
    default_profile: s3df_ampere
    configs_dir: infer/my_detector
    account: "my:account"
```

### Installation for Development

For contributors who need to run tests and development tools:

```bash
# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # On Linux/Mac

# Install SPINE (required for running parsing tests)
python -m pip install "spine==$(cat DEFAULT_SPINE_VERSION)"

# Install development dependencies
python -m pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install
```

**Note:** SPINE installation is only required for development if you want to run the configuration parsing tests. Production submissions use the configured SPINE container; the host needs the installed `spine-prod` package.

### Running Tests

```bash
# Run all tests
pytest

# Run config validation tests only
pytest tests/configurations/test_config_validation.py

# Run with coverage
pytest --cov=src/spine_prod --cov-branch --cov-report=html
```

### Pre-commit Hooks

This repository uses pre-commit hooks for code quality:
- **check-yaml**: Validates YAML syntax
- **yamllint**: Lints YAML files for style
- **prettier**: Formats YAML files
- **trailing-whitespace**: Removes trailing whitespace
- **end-of-file-fixer**: Ensures files end with newline

```bash
# Run hooks manually
pre-commit run --all-files
```

### Config Validation

All configuration files are automatically validated in CI to ensure they parse correctly:

```python
from spine.config import load_config_file

config = load_config_file("config/infer/icarus/full_chain_co_260501.yaml")
```

## Validation scope

Run the full suite and `pre-commit run --all-files` before submitting a change.
CI checks Python 3.10–3.13, standard-library-only worker execution on Python 3.9,
and a wheel installed outside the checkout. Production Python requires 100%
line and branch coverage. Manager smoke tests requiring optional PyTorch skip
when that dependency is absent; cluster execution is covered by the separate
[deployment smoke](testing.md).

Historical fingerprint fixtures retain their original names (including
`spine140_baseline.json`) so their provenance stays clear. They remain active
regressions; migration-era audit counts are not current test-suite totals.

See [source organization](architecture.md) for package boundaries.

## Test organization

Tests mirror package boundaries where possible:

| Location | Coverage |
| --- | --- |
| `tests/cli/` | Public command dispatch, submission parsing, runtime version checks |
| `tests/client/` | Slurm/PBS clients |
| `tests/submission/` | Rendering and submission integration, runtime and container behavior |
| `tests/pipeline/` | Pipeline definitions and cache/storage routing |
| `tests/continuation/` | State, scheduling, runtime, recovery, and site automation |
| `tests/test_<module>.py` | Corresponding top-level package modules |
| `tests/configurations/` | Detector YAML, composition, calibration, and scientific regression contracts |
| `tests/fixtures/` | Shared reference data |
| `tests/packaging/` | Installed-distribution checks run outside the checkout |
| `tests/deployment/` | Real cluster smoke helpers and their regression tests |

Configuration tests stay distinct from Python unit tests because they validate
resources under `config/` and `pipelines/`, not a single Python module. Existing
submission integration tests remain grouped rather than being split merely to
match filenames. Run `pytest` from the repository root to collect all unit and
configuration tests; cluster helpers require explicit invocation.
