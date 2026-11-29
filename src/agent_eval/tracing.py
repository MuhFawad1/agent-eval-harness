"""OpenTelemetry spans using the GenAI semantic conventions.

Spans are no-ops until a tracer provider is configured, either by the host process or
with ``configure_otlp`` (``agent-eval run --otlp-endpoint ...``), so any OTLP backend
(Langfuse, Grafana Tempo, Jaeger, Honeycomb) can receive one trace per scenario run.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace

_tracer = trace.get_tracer("agent_eval")


@contextmanager
def span(name: str, attributes: dict[str, Any]) -> Iterator[trace.Span]:
    clean = {k: v for k, v in attributes.items() if v is not None}
    with _tracer.start_as_current_span(name, attributes=clean) as current:
        yield current


def configure_otlp(endpoint: str, service_name: str = "agent-eval") -> None:
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise RuntimeError("install agent-eval-harness[otel] to export traces") from exc

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    exporter = OTLPSpanExporter(endpoint=f"{endpoint.rstrip('/')}/v1/traces")
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
