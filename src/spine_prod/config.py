"""Configuration and profile management for SPINE production."""

import os
import re
import warnings
from datetime import datetime
from pathlib import Path

import yaml


class ConfigManager:
    """Manages configuration files, profiles, and modifiers."""

    LATEST_CONFIG_FAMILIES = ("convert", "infer")

    def __init__(self, basedir: Path):
        """Initialize ConfigManager.

        Parameters
        ----------
        basedir : Path
            Resource root containing config/ and templates/ (checkout or package data)
        """
        self.basedir = basedir
        self.profiles = self._load_profiles()

    @property
    def detector_aliases(self) -> dict[str, str]:
        """Map deprecated detector identifiers to their canonical names."""
        aliases = {}
        for detector, config in self.profiles.get("detectors", {}).items():
            for alias in config.get("aliases", []):
                aliases[alias.lower()] = detector
        return aliases

    def normalize_detector_name(self, detector: str) -> str:
        """Return the canonical detector name and warn for a deprecated alias."""
        canonical = self.detector_aliases.get(detector.lower())
        if canonical is None:
            return detector

        warnings.warn(
            f"Detector name '{detector}' is deprecated; use '{canonical}' instead.",
            FutureWarning,
            stacklevel=2,
        )
        return canonical

    def normalize_config_request(self, config: str) -> str:
        """Rewrite deprecated detector path segments to their canonical names."""
        config_path = Path(config)
        parts = list(config_path.parts)

        for index, part in enumerate(parts):
            canonical = self.detector_aliases.get(part.lower())
            if canonical is not None:
                warnings.warn(
                    f"Detector name '{part}' is deprecated; use "
                    f"'{canonical}' instead.",
                    FutureWarning,
                    stacklevel=2,
                )
                parts[index] = canonical

        return str(Path(*parts))

    def _load_profiles(self) -> dict:
        """Load resource profiles from YAML.

        Returns
        -------
        Dict
            Resource profiles configuration
        """
        profiles_path = self.basedir / "templates" / "profiles.yaml"
        if not profiles_path.exists():
            raise FileNotFoundError(f"Profiles not found: {profiles_path}")

        with open(profiles_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def detect_detector(self, config: str) -> str:
        """Auto-detect detector from config path.

        Parameters
        ----------
        config : str
            Path to configuration file

        Returns
        -------
        str
            Detector name or 'unknown_detector'
        """
        config_path = Path(self.normalize_config_request(config))
        # Match the nearest complete path component, never a substring of the
        # checkout name (e.g. spine-prod-icarus can contain other detectors).
        for component in reversed(config_path.parts):
            if component in self.profiles["detectors"]:
                return component
        return "unknown_detector"

    def detect_config_family(self, config: str) -> str:
        """Identify the top-level configuration family in a request.

        Ordinary and absolute paths are both supported. Requests without a
        recognized family retain the historical inference behavior.
        """
        config_parts = Path(self.normalize_config_request(config)).parts
        config_root = self.basedir / "config"
        families = set(self.LATEST_CONFIG_FAMILIES)
        if config_root.is_dir():
            families.update(
                path.name for path in config_root.iterdir() if path.is_dir()
            )

        for family in families:
            if family in config_parts:
                return family
        return "infer"

    def modifier_search_path(
        self,
        config: str,
        family: str | None = None,
        detector: str | None = None,
    ) -> str:
        """Return the family-local directory used to discover modifiers.

        Repository configurations are scoped by their first two path components,
        conventionally ``<family>/<detector>``. This lets nested configurations
        such as ``train/generic/uresnet/train.yaml`` share modifiers from
        ``train/generic/modifier`` while keeping modifiers from other families
        isolated. Explicit ``family`` and ``detector`` values support generated
        configs whose temporary path no longer identifies their original scope.
        """
        config = self.normalize_config_request(config)
        config_root = (self.basedir / "config").resolve()

        # ``detector`` predates family-aware lookup and historically meant an
        # inference config generated in a temporary directory.
        if detector and not family:
            family = "infer"

        if family and detector:
            return str(config_root / family / self.normalize_detector_name(detector))

        config_path = Path(config).expanduser()
        try:
            relative = config_path.resolve().relative_to(config_root)
        except ValueError:
            relative = config_path

        if relative.is_absolute():
            return config

        parts = relative.parts
        if parts and parts[0] == "config":
            parts = parts[1:]

        if len(parts) >= 2 and (config_root / parts[0]).is_dir():
            return str(config_root / parts[0] / parts[1])

        return config

    def resolve_config_path(self, config: str) -> Path:
        """Resolve a configuration using the standard SPINE search roots.

        Relative paths are checked from the current working directory, the
        spine-prod resource root, its ``config`` directory, and each entry
        in ``SPINE_CONFIG_PATH``. This makes repository-relative forms such as
        ``config/train/generic/uresnet/train_240718.yaml`` and SPINE-style
        forms such as ``train/generic/uresnet/train_240718.yaml`` equivalent.
        """
        config = self.normalize_config_request(config)
        config_path = Path(config).expanduser()
        if config_path.is_absolute():
            candidates = [config_path]
        else:
            candidates = [
                config_path,
                self.basedir / config_path,
                self.basedir / "config" / config_path,
            ]
            search_path = os.getenv("SPINE_CONFIG_PATH", "")
            candidates.extend(
                Path(root).expanduser() / config_path
                for root in search_path.split(os.pathsep)
                if root
            )

        tried = []
        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved in tried:
                continue
            tried.append(resolved)
            if resolved.is_file():
                return resolved

        attempted = "\n".join(f"  Tried: {path}" for path in tried)
        raise FileNotFoundError(f"Config not found: {config}\n{attempted}")

    def get_profile(self, profile_name: str, detector: str | None = None) -> dict:
        """Get resource profile with detector defaults.

        Parameters
        ----------
        profile_name : str
            Name of the profile or 'auto'
        detector : Optional[str], optional
            Detector name for auto profile selection, by default None

        Returns
        -------
        Dict
            Profile configuration dictionary

        Raises
        ------
        ValueError
            If profile not found
        """
        if detector:
            detector = self.normalize_detector_name(detector)

        if profile_name == "auto":
            # Auto-select based on detector
            if detector and detector in self.profiles["detectors"]:
                profile_name = self.profiles["detectors"][detector].get(
                    "default_profile", "s3df_ampere"  # fallback to s3df_ampere
                )
            else:
                # Fallback to s3df_ampere if no default_profile in defaults
                profile_name = self.profiles["defaults"].get(
                    "default_profile", "s3df_ampere"
                )

        # Get profile
        if profile_name not in self.profiles["profiles"]:
            available = ", ".join(self.profiles["profiles"].keys())
            raise ValueError(f"Unknown profile: {profile_name}. Available: {available}")

        # Start with defaults, then overlay profile-specific settings
        profile_config = self.profiles["defaults"].copy()
        profile_config.update(self.profiles["profiles"][profile_name])

        return profile_config

    def discover_modifiers(self, config: str) -> dict[str, list[Path]]:
        """Discover available modifier configs in the same directory as the base config.

        Parameters
        ----------
        config : str
            Path to the base configuration file or detector directory

        Returns
        -------
        Dict[str, List[Path]]
            Dict mapping modifier names to lists of available version paths
            (excluding *_common.yaml).
            Example: {'data': [Path('mod_data_240719.yaml'), Path('mod_data_250625.yaml')]}
        """
        config = self.normalize_config_request(config)
        config_path = Path(config).resolve()
        # If path is a directory, use it directly; if file, use its parent
        if config_path.is_dir():
            config_dir = config_path
        else:
            config_dir = config_path.parent
        detector = config_dir.name

        modifiers = {}

        # First check for modifier/ subdirectory (new YAML structure)
        modifier_dir = config_dir / "modifier"
        if modifier_dir.exists():
            # Look for versioned modifier files in subdirectories
            for subdir in modifier_dir.iterdir():
                if subdir.is_dir():
                    mod_name = subdir.name
                    # Find all versioned modifiers (exclude *_common.yaml)
                    yaml_files = [
                        f
                        for f in subdir.glob("mod_*.yaml")
                        if not f.stem.endswith("_common")
                    ]
                    if yaml_files:
                        modifiers[mod_name] = sorted(yaml_files, key=lambda p: p.stem)

        # Fall back to old pattern: <detector>_*_mod.{yaml,cfg} in same directory
        if not modifiers:
            for pattern in [f"{detector}_*_mod.yaml", f"{detector}_*_mod.cfg"]:
                modifier_files = list(config_dir.glob(pattern))
                for mod_file in modifier_files:
                    # Extract modifier name: "2x2_data_mod.yaml" -> "data"
                    mod_name = mod_file.stem.replace(f"{detector}_", "").replace(
                        "_mod", ""
                    )
                    if mod_name not in modifiers:
                        modifiers[mod_name] = []
                    modifiers[mod_name].append(mod_file)

        return modifiers

    def extract_version(self, config_path: Path) -> str | None:
        """Extract version number from config filename (YYMMDD format).

        Parameters
        ----------
        config_path : Path
            Path to config file

        Returns
        -------
        Optional[str]
            Version string (e.g., '250625') or None if no version found
        """
        # Look for 6-digit date pattern (YYMMDD)
        match = re.search(r"_(\d{6})(?:_|\.|$)", config_path.stem)
        return match.group(1) if match else None

    @staticmethod
    def _bundle_metadata(description: str, version: str | None = None) -> str:
        """Format explicit bundle metadata for a generated configuration."""
        metadata = {"kind": "bundle"}
        if version:
            metadata["version"] = version
            metadata["date"] = datetime.strptime(version, "%y%m%d").date().isoformat()
        metadata["description"] = description
        return yaml.safe_dump({"__meta__": metadata}) + "\n"

    def resolve_modifier_version(
        self,
        mod_name: str,
        available_versions: list[Path],
        base_version: str | None,
        explicit_version: str | None,
    ) -> Path:
        """Resolve which version of a modifier to use.

        Parameters
        ----------
        mod_name : str
            Name of the modifier (e.g., 'data')
        available_versions : List[Path]
            List of available version paths, sorted by version
        base_version : Optional[str]
            Version from base config (e.g., '250625')
        explicit_version : Optional[str]
            User-specified version (e.g., '240719')

        Returns
        -------
        Path
            Path to the selected modifier file
        """
        if not available_versions:
            raise ValueError(f"No versions found for modifier '{mod_name}'")

        # If user specified a version explicitly
        if explicit_version:
            for version_path in available_versions:
                if explicit_version in version_path.stem:
                    print(f"  {mod_name}: Using explicit version {explicit_version}")
                    return version_path
            raise ValueError(
                f"Modifier '{mod_name}' version '{explicit_version}' not found. "
                f"Available: {[self.extract_version(p) or p.stem for p in available_versions]}"
            )

        # If base config has a version, try to match or find closest earlier
        if base_version:
            # Look for exact match
            for version_path in available_versions:
                if base_version in version_path.stem:
                    print(f"  {mod_name}: Using matching version {base_version}")
                    return version_path

            # Find closest earlier version
            earlier_versions = [
                v
                for v in available_versions
                if (self.extract_version(v) or "") <= base_version
            ]
            if earlier_versions:
                selected = earlier_versions[-1]  # Latest of the earlier versions
                selected_ver = self.extract_version(selected) or selected.stem
                print(
                    f"  {mod_name}: No exact match for {base_version}, using closest earlier "
                    f"version {selected_ver}"
                )
                return selected
            else:
                print(
                    f"  {mod_name}: WARNING - No earlier version found for {base_version}, "
                    "using oldest available"
                )
                return available_versions[0]

        # No version in base config - use latest
        selected = available_versions[-1]
        selected_ver = self.extract_version(selected) or selected.stem
        print(
            f"  {mod_name}: No version in base config, using latest version {selected_ver}"
        )
        return selected

    def create_composite_config(
        self,
        base_config: str,
        modifiers: list[str],
        job_dir: Path,
        detector: str | None = None,
        family: str | None = None,
    ) -> str:
        """Create a composite config that includes base + modifiers.

        Parameters
        ----------
        base_config : str
            Path to the base configuration file
        modifiers : List[str]
            List of modifier specs to apply (e.g., ['data', 'lite:250625', '/path/to/custom.yaml'])
        job_dir : Path
            Job directory to save the composite config
        detector : Optional[str], optional
            Detector name (for generated configs in job_dir), by default None
        family : Optional[str], optional
            Configuration family (for generated configs in job_dir), by default None

        Returns
        -------
        str
            Path to the generated composite config file
        """
        base_config = self.normalize_config_request(base_config)
        if detector:
            detector = self.normalize_detector_name(detector)

        # Resolve base config path
        # First try relative to cwd, then try SPINE_CONFIG_PATH
        config_dir = self.basedir / "config"
        base_config_path = Path(base_config)

        if base_config_path.is_absolute():
            config_path = base_config_path
            config_path_rel_to_spine = None
        else:
            # Try relative to cwd first
            if base_config_path.exists():
                config_path = base_config_path.resolve()
                # Check if it's under SPINE_CONFIG_PATH
                try:
                    rel = os.path.relpath(config_path, config_dir)
                    if not rel.startswith(".."):
                        config_path_rel_to_spine = rel
                    else:
                        config_path_rel_to_spine = None
                except ValueError:
                    config_path_rel_to_spine = None
            else:
                # Try under SPINE_CONFIG_PATH
                config_under_spine = config_dir / base_config
                if config_under_spine.exists():
                    config_path = config_under_spine.resolve()
                    config_path_rel_to_spine = str(base_config)
                else:
                    raise FileNotFoundError(
                        f"Base config not found: {base_config}\n"
                        f"  Tried: {base_config_path.absolute()}\n"
                        f"  Tried: {config_under_spine}"
                    )

        base_name = config_path.stem
        base_version = self.extract_version(config_path)

        modifier_search_path = self.modifier_search_path(
            str(config_path), family=family, detector=detector
        )

        available_mods = self.discover_modifiers(modifier_search_path)

        # Parse modifier specs and resolve versions
        resolved_mods = []
        mod_names = []  # For naming the composite file

        print(
            f"Resolving modifiers for base config version: {base_version or 'unversioned'}"
        )

        for mod_spec in modifiers:
            # Check if it's a file path
            if (
                "/" in mod_spec
                or mod_spec.endswith(".yaml")
                or mod_spec.endswith(".cfg")
            ):
                mod_path = Path(mod_spec)
                if not mod_path.exists():
                    raise ValueError(f"Custom modifier file not found: {mod_spec}")
                resolved_mods.append(mod_path.resolve())
                mod_names.append(mod_path.stem.replace("mod_", ""))
                print(f"  custom: Using custom file {mod_path}")
                continue

            # Parse modifier:version syntax
            if ":" in mod_spec:
                mod_name, explicit_version = mod_spec.split(":", 1)
            else:
                mod_name = mod_spec
                explicit_version = None

            # Validate modifier exists
            if mod_name not in available_mods:
                raise ValueError(
                    f"Unknown modifier: {mod_name}. "
                    f"Available: {', '.join(available_mods.keys())}"
                )

            # Resolve version
            selected_path = self.resolve_modifier_version(
                mod_name, available_mods[mod_name], base_version, explicit_version
            )
            resolved_mods.append(selected_path)
            mod_names.append(mod_name)

        # Create composite config content
        composite_content = "# Auto-generated composite configuration\n"
        composite_content += f"# Base: {base_config}\n"
        composite_content += f"# Modifiers: {', '.join(modifiers)}\n"

        # Keep generated wrappers byte-for-byte reproducible. Training retries
        # use the configuration content as part of the run identity, so a
        # wall-clock timestamp would make an unchanged composition appear to
        # be a different training configuration.
        composite_content += "\n"
        composite_content += self._bundle_metadata(
            f"Auto-generated composite configuration based on {config_path.name}",
            base_version,
        )

        # Save composite config first to determine its location. If the base
        # is already a generated composite, keep only the final composite tag.
        output_base_name = (
            base_name[: -len("_composite")]
            if base_name.endswith("_composite")
            else base_name
        )
        composite_name = f"{output_base_name}_{'_'.join(mod_names)}_composite.yaml"
        composite_path = job_dir / composite_name

        # Make all paths relative to the config directory (SPINE_CONFIG_PATH)
        # Find the config directory (should be .../config)
        config_dir = self.basedir / "config"

        composite_content += "include:\n"

        # If config is under SPINE_CONFIG_PATH, use relative path so SPINE can resolve it
        # Otherwise use relative path from composite file's directory
        if config_path_rel_to_spine:
            composite_content += f"  - {config_path_rel_to_spine}\n"
        else:
            # For configs outside SPINE_CONFIG_PATH (e.g., 'latest' in job dir),
            # use relative path from composite file's directory
            rel_to_composite = os.path.relpath(config_path, composite_path.parent)
            composite_content += f"  - {rel_to_composite}\n"

        for mod_path in resolved_mods:
            try:
                rel_mod = os.path.relpath(mod_path, config_dir)
                composite_content += f"  - {rel_mod}\n"
            except ValueError:
                composite_content += f"  - {mod_path}\n"

        # If this is a 'latest' composite (i.e., base config is a built composite),
        # rewrite all includes in the base composite to be relative to SPINE_CONFIG_PATH
        if base_name.endswith("_composite") or "latest" in base_name:
            # Patch the just-written base composite file to rewrite its includes
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    lines = f.readlines()
                with open(config_path, "w", encoding="utf-8") as f:
                    for line in lines:
                        if line.strip().startswith("- "):
                            inc_path = line.strip()[2:]
                            # Check if this is already a proper SPINE_CONFIG_PATH relative path
                            # (i.e., file exists when resolved from config_dir)
                            spine_config_resolved = (config_dir / inc_path).resolve()
                            if spine_config_resolved.exists():
                                # Already correct - keep as-is
                                f.write(line)
                            else:
                                # Need to rewrite - resolve and make relative to config_dir
                                inc_path_abs = (
                                    (Path(config_path).parent / inc_path).resolve()
                                    if not os.path.isabs(inc_path)
                                    else Path(inc_path)
                                )
                                try:
                                    rel_inc = os.path.relpath(inc_path_abs, config_dir)
                                    f.write(f"  - {rel_inc}\n")
                                except (ValueError, OSError):
                                    f.write(line)
                        else:
                            f.write(line)

            except (OSError, IOError) as e:
                print(f"WARNING: Could not rewrite includes in base composite: {e}")

        # Write the composite config
        with open(composite_path, "w", encoding="utf-8") as f:
            f.write(composite_content)

        print(f"Created composite config: {composite_path}")
        print(f"  Base: {Path(base_config).name}")
        print(f"  Modifiers: {', '.join(modifiers)}")

        return str(composite_path)

    def create_latest_config(
        self, detector: str, job_dir: Path, family: str = "infer"
    ) -> str:
        """Materialize the latest configuration for a detector and family.

        Parameters
        ----------
        detector : str
            Detector name (e.g., 'icarus', 'sbnd')
        job_dir : Path
            Job directory to save the generated config
        family : str, default "infer"
            Top-level configuration family. Inference configurations compose
            their latest component fragments, while conversion configurations
            select and snapshot the latest complete conversion bundle.

        Returns
        -------
        str
            Path to the generated latest config file
        """
        detector = self.normalize_detector_name(detector)

        if family not in self.LATEST_CONFIG_FAMILIES:
            raise ValueError(f"Latest configuration is not supported for '{family}'")

        config_dir = self.basedir / "config" / family / detector

        if not config_dir.exists():
            raise ValueError(f"Detector config directory not found: {config_dir}")

        if family == "convert":
            return self._create_latest_conversion_config(
                detector, config_dir, Path(job_dir)
            )

        # Component subdirectories to check (in order)
        component_dirs = ["base", "io", "model", "post"]
        latest_components = {}
        latest_version = None

        print(f"Composing latest config for {detector}:")

        for component in component_dirs:
            comp_dir = config_dir / component
            if not comp_dir.exists():
                continue

            # Find all versioned files (exclude *_common.yaml)
            yaml_files = [
                f
                for f in comp_dir.glob(f"{component}_*.yaml")
                if not f.stem.endswith("_common")
            ]

            if yaml_files:
                # Prefer the canonical component over named variants at the
                # same revision; filesystem enumeration order is not stable.
                latest = max(
                    yaml_files,
                    key=lambda p: (
                        self.extract_version(p) or "",
                        p.stem == f"{component}_{self.extract_version(p)}",
                        p.name,
                    ),
                )
                latest_components[component] = latest
                version = self.extract_version(latest)
                version_str = version or latest.stem
                print(f"  {component:8} -> {version_str}")

                # Track the latest version number for naming
                if version and (not latest_version or version > latest_version):
                    latest_version = version

        if not latest_components:
            raise ValueError(
                f"No versioned components found for {detector}. "
                f"Expected files like base_YYMMDD.yaml, io_YYMMDD.yaml, etc."
            )

        # Create composite config with version in filename
        composite_content = "# Auto-generated 'latest' configuration\n"
        composite_content += f"# Detector: {detector}\n"
        composite_content += f"# Components: {', '.join(latest_components.keys())}\n"
        if latest_version:
            composite_content += f"# Latest version: {latest_version}\n"
        composite_content += "\n"
        composite_content += self._bundle_metadata(
            f"Auto-generated latest {detector} configuration", latest_version
        )

        composite_content += "include:\n"
        for component in component_dirs:
            if component in latest_components:
                comp_path = latest_components[component]
                # Use path relative to SPINE_CONFIG_PATH (config dir)
                # This allows SPINE to resolve includes via SPINE_CONFIG_PATH
                try:
                    rel_path = os.path.relpath(comp_path, self.basedir / "config")
                    composite_content += f"  - {rel_path}\n"
                except ValueError:
                    # Fallback to absolute path if on different drives/filesystems
                    composite_content += f"  - {comp_path}\n"

        # Save the config with version in filename
        composite_name = f"{detector}_latest"
        if latest_version:
            composite_name += f"_{latest_version}"
        composite_name += "_composite.yaml"
        composite_path = job_dir / composite_name

        with open(composite_path, "w", encoding="utf-8") as f:
            f.write(composite_content)

        print(f"Created latest config: {composite_path}")
        return str(composite_path)

    def _create_latest_conversion_config(
        self, detector: str, config_dir: Path, job_dir: Path
    ) -> str:
        """Snapshot the newest complete truth-conversion bundle for a detector."""
        # Unqualified ``latest`` refers only to canonical bundles. Named
        # variants encode an additional user choice (input format, generator,
        # and so on) and must never win merely because they have a newer date.
        candidates = [
            candidate
            for candidate in config_dir.glob("truth_*.yaml")
            if re.fullmatch(r"truth_\d{6}\.yaml", candidate.name)
        ]
        versioned = [
            (self.extract_version(candidate), candidate) for candidate in candidates
        ]
        versioned = [item for item in versioned if item[0] is not None]
        if not versioned:
            raise ValueError(
                f"No versioned truth conversion bundles found for {detector}. "
                "Expected files like truth_YYMMDD.yaml."
            )

        version, selected = max(versioned, key=lambda item: item[0])
        snapshot = job_dir / f"{detector}_truth_latest_{version}.yaml"
        snapshot.write_text(selected.read_text(encoding="utf-8"), encoding="utf-8")

        print(f"  truth    -> {version}")
        print(f"Created latest config: {snapshot}")
        return str(snapshot)

    def list_modifiers(self, config_path: str) -> dict:
        """List available modifiers for a given configuration file.

        Parameters
        ----------
        config_path : str
            Path to the base configuration file

        Returns
        -------
        Dict
            Dictionary with 'base_version', 'config_name', and 'modifiers' keys.
            Each modifier contains 'selected', 'available', and 'paths' information.
        """
        config_path = self.normalize_config_request(config_path)
        config_path_obj = Path(config_path)
        base_version = self.extract_version(config_path_obj)

        modifier_search_path = self.modifier_search_path(config_path)

        modifiers = self.discover_modifiers(modifier_search_path)

        result = {
            "base_version": base_version,
            "config_name": config_path_obj.name,
            "modifiers": {},
        }

        for mod_name, version_paths in sorted(modifiers.items()):
            versions = [
                self.extract_version(p)
                or p.stem.replace("mod_", "").replace(f"{mod_name}_", "")
                for p in version_paths
            ]
            selected = self.resolve_modifier_version(
                mod_name, version_paths, base_version, None
            )
            selected_ver = self.extract_version(selected) or selected.stem

            result["modifiers"][mod_name] = {
                "selected": selected_ver,
                "available": versions,
                "paths": version_paths,
            }

        return result
