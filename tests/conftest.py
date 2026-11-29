from __future__ import annotations

from pathlib import Path

import pytest

from agent_eval.loader import load_suite
from agent_eval.models import Suite

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "support-agent"


@pytest.fixture(autouse=True)
def _no_step_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep test runs out of the CI job summary."""
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)


@pytest.fixture
def suite() -> Suite:
    return load_suite(EXAMPLE / "suites" / "payments-support.yaml")
