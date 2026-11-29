"""Load suites and agent configs from YAML, with ${ENV_VAR} interpolation for configs."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from agent_eval.agents import AgentConfig
from agent_eval.models import Suite

_ENV = re.compile(r"\$\{([A-Z_][A-Z0-9_]*)(?::-([^}]*))?\}")


class ConfigError(ValueError):
    """A suite or agent file is missing or invalid."""


def _format(path: Path, exc: ValidationError) -> str:
    problems = [f"  {'.'.join(map(str, e['loc'])) or '<root>'}: {e['msg']}" for e in exc.errors()]
    return f"{path}:\n" + "\n".join(problems)


def _read_yaml(path: Path) -> Any:
    try:
        return yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def suite_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files += sorted([*path.rglob("*.yaml"), *path.rglob("*.yml")])
        elif path.is_file():
            files.append(path)
        else:
            raise ConfigError(f"{path}: no such file or directory")
    return files


def load_suite(path: Path) -> Suite:
    try:
        return Suite.model_validate(_read_yaml(path))
    except ValidationError as exc:
        raise ConfigError(_format(path, exc)) from exc


def load_suites(paths: list[Path]) -> list[Suite]:
    return [load_suite(p) for p in suite_files(paths)]


def interpolate(value: Any) -> Any:
    """Replace ${VAR} / ${VAR:-default} in strings; unset variables without a default fail."""
    if isinstance(value, str):

        def replace(match: re.Match[str]) -> str:
            name, default = match.group(1), match.group(2)
            if name in os.environ:
                return os.environ[name]
            if default is not None:
                return default
            raise ConfigError(f"environment variable {name} is not set")

        return _ENV.sub(replace, value)
    if isinstance(value, dict):
        return {k: interpolate(v) for k, v in value.items()}
    if isinstance(value, list):
        return [interpolate(v) for v in value]
    return value


def load_agent_config(path: Path) -> AgentConfig:
    raw = interpolate(_read_yaml(path))
    try:
        config = AgentConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(_format(path, exc)) from exc
    source_dir = path.resolve().parent
    update: dict[str, Any] = {"source_dir": source_dir}
    if config.system_prompt_file:
        if config.system_prompt:
            raise ConfigError(f"{path}: set system_prompt or system_prompt_file, not both")
        prompt_path = source_dir / config.system_prompt_file
        try:
            update["system_prompt"] = prompt_path.read_text().strip()
        except OSError as exc:
            raise ConfigError(f"{path}: cannot read system_prompt_file: {exc}") from exc
    return config.model_copy(update=update)
