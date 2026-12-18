"""Software setup, executable, bind, and container runtime resolution."""

import os
import shlex
import shutil
from pathlib import Path

from ..paths import cli_path, data_root
from .base import SubmissionComponent


class RuntimeResolver(SubmissionComponent):
    """Resolve local and container execution environments for SPINE."""

    @staticmethod
    def resolve_setup_path(
        path: str | None, option_name: str
    ) -> tuple[str | None, str | None]:
        """Resolve a software setup path to a source command and bind root."""
        if not path:
            return None, None

        root = Path(path).expanduser()
        configure_script = root / "configure.sh"
        if not configure_script.is_file():
            raise RuntimeError(
                f"{option_name} must point to a directory containing configure.sh: {root}"
            )

        return f"source {shlex.quote(str(configure_script))}", str(root)

    @staticmethod
    def default_container_version() -> str:
        """Return the repository default SPINE container version."""
        version_path = data_root() / "DEFAULT_SPINE_VERSION"
        with open(version_path, "r", encoding="utf-8") as f:
            return f.read().strip()

    @staticmethod
    def container_version() -> str:
        """Return configured container version, or the repo default fallback."""
        if os.environ.get("SPINE_PROD_CONFIGURED") == "1":
            version = os.environ.get("SPINE_CONTAINER_VERSION")
            if version:
                return version

        return RuntimeResolver.default_container_version()

    @staticmethod
    def default_container_path() -> str:
        """Build the default local SIF path from the configured SPINE version."""
        version = RuntimeResolver.container_version()
        version = version[1:] if version.startswith("v") else version
        path_version = version.replace(".", "-")
        return f"/sdf/data/neutrino/images/spine_v{path_version}.sif"

    @staticmethod
    def resolve_spine_command(
        spine_path: str | None = None,
        *,
        allow_host_path: bool = False,
    ) -> tuple[str | None, str | None]:
        """Resolve explicit overrides; discover host installs only for local use."""
        configured = spine_path or os.environ.get("SPINE_LOCAL_PATH")
        if configured:
            configured_path = Path(configured).expanduser()
            if configured_path.is_dir():
                bind_root = configured_path
                candidate_commands = [
                    configured_path / "bin" / "spine",
                    configured_path / "bin" / "run.py",
                ]
            else:
                if configured_path.parent.name == "bin":
                    bind_root = configured_path.parent.parent
                else:
                    bind_root = configured_path.parent
                candidate_commands = [configured_path]

            for candidate in candidate_commands:
                if candidate.exists() and candidate.is_file():
                    quoted_candidate = shlex.quote(str(candidate))
                    if candidate.suffix == ".py":
                        return f"python3 {quoted_candidate}", str(bind_root)
                    return quoted_candidate, str(bind_root)

            option_name = "--spine-path" if spine_path else "SPINE_LOCAL_PATH"
            raise RuntimeError(
                f"{option_name} is set, but no local SPINE executable was found. "
                "Expected a file path or a directory containing bin/spine or "
                "bin/run.py."
            )

        local_spine = shutil.which("spine") if allow_host_path else None
        if local_spine:
            return shlex.quote(local_spine), None

        return None, None

    @staticmethod
    def resolve_spine_report_command(
        spine_path: str | None = None,
    ) -> tuple[str | None, str | None]:
        """Resolve ``spine-report`` against an install or source checkout.

        A source checkout does not need to install its console entry point.
        Running the report module with that checkout's ``src`` directory on
        ``PYTHONPATH`` exercises the same code selected by ``--spine-path``.
        """
        configured = spine_path or os.environ.get("SPINE_LOCAL_PATH")
        if configured:
            configured_path = Path(configured).expanduser()
            if configured_path.is_dir():
                root = configured_path
            elif configured_path.parent.name == "bin":
                root = configured_path.parent.parent
            else:
                root = configured_path.parent

            report_module = root / "src" / "spine" / "bin" / "report.py"
            if not report_module.is_file():
                option_name = "--spine-path" if spine_path else "SPINE_LOCAL_PATH"
                raise RuntimeError(
                    f"{option_name} does not provide spine.bin.report: {root}"
                )
            src_dir = shlex.quote(str(root / "src"))
            command = (
                f"env PYTHONPATH={src_dir}:$PYTHONPATH " "python3 -m spine.bin.report"
            )
            return command, str(root)

        # Batch execution occurs inside the configured SPINE container, where
        # the release entry point is expected even if it is absent on the host.
        return None, None

    @staticmethod
    def resolve_spine_filter_command(
        spine_path: str | None = None,
    ) -> tuple[str | None, str | None]:
        """Resolve ``spine-filter`` against an install or source checkout."""
        configured = spine_path or os.environ.get("SPINE_LOCAL_PATH")
        if configured:
            configured_path = Path(configured).expanduser()
            if configured_path.is_dir():
                root = configured_path
            elif configured_path.parent.name == "bin":
                root = configured_path.parent.parent
            else:
                root = configured_path.parent

            filter_module = root / "src" / "spine" / "bin" / "filter.py"
            if not filter_module.is_file():
                option_name = "--spine-path" if spine_path else "SPINE_LOCAL_PATH"
                raise RuntimeError(
                    f"{option_name} does not provide spine.bin.filter: {root}"
                )
            src_dir = shlex.quote(str(root / "src"))
            command = (
                f"env PYTHONPATH={src_dir}:$PYTHONPATH " "python3 -m spine.bin.filter"
            )
            return command, str(root)

        return None, None

    @staticmethod
    def resolve_spine_cache_command(
        spine_path: str | None = None,
    ) -> tuple[str | None, str | None]:
        """Resolve ``spine-cache`` against an install or source checkout."""
        configured = spine_path or os.environ.get("SPINE_LOCAL_PATH")
        if configured:
            configured_path = Path(configured).expanduser()
            if configured_path.is_dir():
                root = configured_path
            elif configured_path.parent.name == "bin":
                root = configured_path.parent.parent
            else:
                root = configured_path.parent

            cache_module = root / "src" / "spine" / "bin" / "cache.py"
            if not cache_module.is_file():
                option_name = "--spine-path" if spine_path else "SPINE_LOCAL_PATH"
                raise RuntimeError(
                    f"{option_name} does not provide spine.bin.cache: {root}"
                )
            src_dir = shlex.quote(str(root / "src"))
            command = (
                f"env PYTHONPATH={src_dir}:$PYTHONPATH " "python3 -m spine.bin.cache"
            )
            return command, str(root)

        # Scheduled execution uses the entry point in the release container.
        return None, None

    @staticmethod
    def merge_bind_paths(
        bind_paths: str | None, extra_paths: list[str] | None = None
    ) -> str | None:
        """Merge user bind roots with required extra paths."""
        resolved_paths = []
        seen_paths = set()

        for raw_value in [bind_paths, *(extra_paths or [])]:
            if not raw_value:
                continue

            for path in str(raw_value).split(","):
                stripped = path.strip()
                if not stripped or stripped in seen_paths:
                    continue
                seen_paths.add(stripped)
                resolved_paths.append(stripped)

        return ",".join(resolved_paths) if resolved_paths else None

    @staticmethod
    def default_bind_paths_for_site(site: str | None) -> str | None:
        """Return the implicit bind roots required by a site template."""
        if site == "s3df":
            return "/sdf/"
        return None

    @staticmethod
    def container_tag_for_cli() -> str:
        """Return the configured container tag in Docker/Podman CLI form."""
        version = RuntimeResolver.container_version()
        version = version[1:] if version.startswith("v") else version
        tag = os.environ.get(
            "SPINE_CONTAINER_TAG", f"docker:ghcr.io/deeplearnphysics/spine:{version}"
        )
        return tag[len("docker:") :] if tag.startswith("docker:") else tag

    @staticmethod
    def sif_runtime_executable() -> str | None:
        """Return the Singularity/Apptainer executable for local SIF execution."""
        configured = os.environ.get("SPINE_CONTAINER_RUNTIME_BIN")
        if configured:
            runtime = shutil.which(configured)
            if not runtime:
                raise RuntimeError(
                    "SPINE_CONTAINER_RUNTIME_BIN is set, but no executable was found "
                    f"for: {configured}"
                )
            return runtime

        return shutil.which("singularity") or shutil.which("apptainer")

    @staticmethod
    def sif_runtime_args() -> str:
        """Return additional args for interactive Singularity/Apptainer execution."""
        configured = os.environ.get("SPINE_CONTAINER_RUNTIME_ARGS", "")
        if not configured:
            return ""

        return " ".join(shlex.quote(arg) for arg in shlex.split(configured))

    @staticmethod
    def interactive_bind_paths(bind_paths: str | None = None) -> str:
        """Return the bind roots for interactive Singularity/Apptainer execution."""
        resolved_paths = {str(Path.cwd())}
        if bind_paths:
            resolved_paths.update(
                path.strip() for path in bind_paths.split(",") if path.strip()
            )
        return ",".join(sorted(resolved_paths))

    def build_interactive_container_command(
        self,
        inner_cmd: str,
        cvmfs: bool,
        bind_paths: str | None = None,
        *,
        gpus: int = 0,
    ) -> str:
        """Build an interactive container command for local smoke tests."""
        # Container workloads must not import packages from the mounted user home.
        inner_cmd = f"export PYTHONNOUSERSITE=1; {inner_cmd}"
        container_path = os.environ.get(
            "SPINE_CONTAINER_PATH", self.default_container_path()
        )

        if Path(container_path).exists():
            singularity = self.sif_runtime_executable()
            if singularity:
                runtime_args = self.sif_runtime_args()
                runtime_args = f" {runtime_args}" if runtime_args else ""
                resolved_bind_paths = self.interactive_bind_paths(bind_paths)
                resolved_bind_path_set = set(resolved_bind_paths.split(","))
                resolved_bind_path_set.add(str(self.basedir))
                resolved_bind_path_set.add(str(cli_path().parent))
                if cvmfs:
                    resolved_bind_path_set.add("/cvmfs")
                bind_arg = ",".join(sorted(resolved_bind_path_set))
                return (
                    f"{shlex.quote(singularity)} exec{runtime_args} --bind {shlex.quote(bind_arg)} "
                    f"--nv {shlex.quote(container_path)} bash -c "
                    f"{shlex.quote(inner_cmd)}"
                )

        docker = shutil.which("docker") or shutil.which("podman")
        if docker:
            workdir = str(Path.cwd())
            platform = os.environ.get("SPINE_CONTAINER_PLATFORM", "linux/amd64")
            platform_arg = f"--platform {shlex.quote(platform)} " if platform else ""
            gpu_args = ""
            if gpus:
                mask = os.environ.get("CUDA_VISIBLE_DEVICES")
                devices = (
                    mask.split(",")[:gpus] if mask else list(map(str, range(gpus)))
                )
                if Path(docker).name == "podman":
                    gpu_args = "".join(
                        f"--device nvidia.com/gpu={shlex.quote(device)} "
                        for device in devices
                    )
                else:
                    selector = '"device=' + ",".join(devices) + '"'
                    gpu_args = f"--gpus {shlex.quote(selector)} "
            volume_args = [f"-v {shlex.quote(f'{workdir}:{workdir}')}"]
            package_dir = str(cli_path().parent)
            volume_args.append(f"-v {shlex.quote(f'{package_dir}:{package_dir}')}")
            basedir = str(self.basedir)
            if basedir != workdir:
                volume_args.append(f"-v {shlex.quote(f'{basedir}:{basedir}')}")
            mounted = {workdir, package_dir, basedir}
            for root in (bind_paths or "").split(","):
                if not root or not Path(root).is_absolute() or not Path(root).exists():
                    continue
                root = str(Path(root))
                if root not in mounted:
                    volume_args.append(f"-v {shlex.quote(f'{root}:{root}')}")
                    mounted.add(root)
            if cvmfs and Path("/cvmfs").exists():
                volume_args.append("-v /cvmfs:/cvmfs:ro")

            env_args = [
                f"-e SPINE_PROD_BASEDIR={shlex.quote(basedir)}",
                f"-e SPINE_CONFIG_PATH={shlex.quote(os.environ.get('SPINE_CONFIG_PATH', str(self.basedir / 'config')))}",
            ]
            for data_dir_var in ("ICARUS_DATA_DIR", "SBND_DATA_DIR"):
                if os.environ.get(data_dir_var):
                    data_dir = shlex.quote(os.environ[data_dir_var])
                    env_args.append(f"-e {data_dir_var}={data_dir}")

            return (
                f"{shlex.quote(docker)} run --rm {gpu_args}{platform_arg}{' '.join(volume_args)} "
                f"-w {shlex.quote(workdir)} {' '.join(env_args)} "
                f"{shlex.quote(self.container_tag_for_cli())} bash -c "
                f"{shlex.quote(inner_cmd)}"
            )

        raise RuntimeError(
            "Interactive container runtime requested, but no usable runtime was "
            "found. Install spine on PATH, provide a readable SPINE_CONTAINER_PATH "
            "with singularity/apptainer, or make docker/podman available with "
            "SPINE_CONTAINER_TAG."
        )
