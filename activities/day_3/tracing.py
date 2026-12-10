"""OpenTelemetry tracing for the LangChain agent, viewed in Phoenix.

Off unless OTEL_EXPORTER_OTLP_ENDPOINT is set (the standard OTel variable), so runs
without a trace server behave exactly as before. Typical local setup:

    uvx arize-phoenix serve                               # UI: http://localhost:6006
    export OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317

Traces include prompts, tool arguments and tool outputs; Phoenix keeps them on this machine.
"""
from __future__ import annotations

import os

_enabled = False


def setup_tracing(service_name: str = 'xrb-langchain-agent') -> bool:
    """Instrument LangChain once per process; return whether tracing is on."""
    global _enabled
    if _enabled or not os.environ.get('OTEL_EXPORTER_OTLP_ENDPOINT'):
        return _enabled

    from openinference.instrumentation.langchain import LangChainInstrumentor
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    # Phoenix groups traces into projects by this resource attribute.
    resource = Resource.create({'service.name': service_name, 'openinference.project.name': service_name})
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))  # endpoint read from env
    LangChainInstrumentor().instrument(tracer_provider=provider)
    _enabled = True
    return True
