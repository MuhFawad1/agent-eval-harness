"""Load an agent implemented in Python: ``entrypoint: path/to/agent.py:ClassName``."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
from typing import Any

from agent_eval.agents import Agent, AgentConfig


def load_python_agent(config: AgentConfig) -> Agent:
    if not config.entrypoint or ":" not in config.entrypoint:
        raise ValueError("provider python needs entrypoint 'path/to/file.py:ClassName'")
    file_part, class_name = config.entrypoint.rsplit(":", 1)
    path = (config.source_dir / file_part).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"agent entrypoint not found: {path}")

    module_name = f"agent_eval_user_{hashlib.sha256(str(path).encode()).hexdigest()[:12]}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    cls: Any = getattr(module, class_name, None)
    if cls is None:
        raise AttributeError(f"{path} has no class {class_name}")
    agent = cls(config) if inspect.signature(cls).parameters else cls()
    if not callable(getattr(agent, "run", None)):
        raise TypeError(f"{class_name} must define run(user_input, toolbox) -> Trajectory")
    agent.name = config.name
    if config.model:
        agent.model = config.model
    return agent
