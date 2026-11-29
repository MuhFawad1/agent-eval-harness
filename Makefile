.DEFAULT_GOAL := help

help: ## Show targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

setup: ## Install with every provider extra
	uv sync --all-extras

lint: ## Ruff + mypy
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src

test: ## Unit tests with coverage
	uv run pytest

demo: ## Reference agent passes, naive agent is blocked
	uv run agent-eval run examples/support-agent/suites -a examples/support-agent/agents/reference.yaml
	-uv run agent-eval run examples/support-agent/suites -a examples/support-agent/agents/naive.yaml

live: ## Run against Claude with rubric grading (needs ANTHROPIC_API_KEY)
	uv run agent-eval run examples/support-agent/suites -a examples/support-agent/agents/claude.yaml \
		--repetitions 3 --judge-model claude-opus-5-5

.PHONY: help setup lint test demo live
