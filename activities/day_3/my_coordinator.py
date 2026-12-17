"""Step 2: a coordinator agent that fans questions out to one worker agent per campaign.

    CoordinatorAgent  --ask_campaign / ask_all-->  CampaignAgent x N (one per campaign)

Workers own the Step 1 aggregate tools pinned to their campaign; the coordinator splits a
cross-campaign question, asks workers (in parallel via Academy handles), and combines.
Run: uv run python my_coordinator.py [--model M] [--worker-model M]
"""
from __future__ import annotations

import argparse
import asyncio
import json
from typing import Any

from academy.agent import action
from academy.agent import Agent
from academy.exchange import LocalExchangeFactory
from academy.handle import Handle
from academy.logging.recommended import recommended_logging
from academy.manager import Manager
from langchain.agents import create_agent
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from openinference.instrumentation.langchain import get_current_span
from opentelemetry import context as otel_context
from opentelemetry import propagate
from opentelemetry import trace

import xrb_data
from mag_inference import configure_mag_env
from mag_inference import TOP_MODEL
from mag_inference import WORKER_MODEL
from tracing import setup_tracing

# Shared by every agent's LLM in this process, so callers can total tokens across agents.
USAGE = UsageMetadataCallbackHandler()


def total_tokens() -> int:
    return sum(u.get('total_tokens', 0) for u in USAGE.usage_metadata.values())


def _run(fn) -> str:
    try:
        return json.dumps(fn(), indent=1)
    except ValueError as exc:
        return f'Error: {exc}'


def _trace_carrier() -> dict[str, str]:
    """Current trace context as W3C headers ({'traceparent': ...}); empty if tracing is off.

    Academy messages don't carry OpenTelemetry context, so we pass it explicitly; it is a
    plain string, so this keeps working if workers move to other processes or machines.
    """
    carrier: dict[str, str] = {}
    # OpenInference never makes its spans the "current" OTel context, so ask it for the
    # span of the running LangChain tool explicitly.
    span = get_current_span()
    propagate.inject(carrier, context=trace.set_span_in_context(span) if span else None)
    return carrier


def _llm(model: str) -> ChatOpenAI:
    return ChatOpenAI(model=model, timeout=600, max_retries=1, callbacks=[USAGE])


class CampaignAgent(Agent):
    """Worker: answers questions about exactly one campaign with whole-campaign tools."""

    def __init__(self, campaign: str, model: str = WORKER_MODEL) -> None:
        self.campaign = campaign
        self.model = model
        self.graph: Any = None

    async def agent_on_startup(self) -> None:
        setup_tracing()
        data = await asyncio.to_thread(xrb_data.load, self.campaign)

        @tool
        def overview() -> str:
            """This campaign's run count, status counts, design (rate changes per run, scale
            factors, distinct rates), baseline values, valid features and constant features."""
            return _run(data.overview)

        @tool
        def rate_sensitivity(feature: str, scale: float | None = None, top_k: int = 10) -> str:
            """Rank ALL rates in this campaign by median relative change of `feature` from baseline.

            Args:
                feature: Feature name, e.g. "peak_flux_1e9_erg_cm2_s".
                scale: Only runs where the rate was multiplied by this factor; omit for all.
                top_k: How many top rates to return (max 50).
            """
            return _run(lambda: data.rate_sensitivity(feature, scale, top_k))

        @tool
        def rate_effect(rate: str, feature: str) -> str:
            """One rate, per scale factor: how many runs contain it (n_runs), how many of those
            failed (n_failed), and the relative change of `feature` (median/min/max).
            Use it for "how often does rate X at scale S run / fail" and for dose-response.

            Args:
                rate: Rate name without scale, e.g. "59Cu(p,g)60Zn"; a unique substring also works.
                feature: Feature name.
            """
            return _run(lambda: data.rate_effect(rate, feature))

        @tool
        def failures() -> str:
            """Every failed (non-ok) run in this campaign with its error and rate changes,
            plus the rate changes shared by all failures."""
            return _run(data.failures)

        self.graph = create_agent(
            _llm(self.model),
            [overview, rate_sensitivity, rate_effect, failures],
            system_prompt=(
                f'You are the analyst for ONE Improv XRB simulation campaign: `{self.campaign}`. '
                'Answer only about this campaign, using your tools; they cover every run. '
                'If the question mentions other campaigns, answer the part about yours. '
                'Always include the exact counts (runs, failures) and values from tool output, '
                'and run_ids where relevant. Never compute statistics yourself. '
                'In multi-rate campaigns effects are marginal (partner rates also vary): say so. '
                'Be concise: a short paragraph or small table.'
            ),
        )

    @action
    async def ready(self) -> bool:
        return True

    @action
    async def ask(self, question: str, trace_context: dict[str, str] | None = None) -> str:
        """Answer one self-contained question about this campaign (no memory between calls).

        trace_context: the caller's W3C trace headers, so this run nests under its trace.
        """
        token = otel_context.attach(propagate.extract(trace_context or {}))
        try:
            result = await self.graph.ainvoke({'messages': [{'role': 'user', 'content': question}]})
        finally:
            otel_context.detach(token)
        return str(result['messages'][-1].content)


class CoordinatorAgent(Agent):
    """Splits cross-campaign questions across campaign workers and combines their answers."""

    def __init__(self, workers: dict[str, Handle[CampaignAgent]], model: str = TOP_MODEL) -> None:
        self.workers = workers
        self.model = model
        self.graph: Any = None

    async def agent_on_startup(self) -> None:
        setup_tracing()
        workers = self.workers

        @tool
        def list_campaigns() -> str:
            """Campaign names (one worker each) and their experiment design."""
            return json.dumps({
                name: {k: xrb_data.load(name).overview()[k]
                       for k in ('runs', 'rate_changes_per_run', 'scale_factors', 'status_counts')}
                for name in workers
            }, indent=1)

        @tool
        async def ask_campaign(campaign: str, question: str) -> str:
            """Ask ONE campaign's worker a self-contained question (it has no memory and
            knows nothing about the other campaigns).

            Args:
                campaign: Exact campaign name from list_campaigns.
                question: Full question, including feature names, rates and scale factors.
            """
            if campaign not in workers:
                return f'Error: unknown campaign {campaign!r}. Valid: {sorted(workers)}'
            return await workers[campaign].ask(question, _trace_carrier())

        @tool
        async def ask_all(question: str) -> str:
            """Ask EVERY campaign's worker the same self-contained question, in parallel.
            Returns each campaign's answer, labelled. Use for any cross-campaign comparison.

            Args:
                question: Full question, including feature names, rates and scale factors.
            """
            carrier = _trace_carrier()
            answers = await asyncio.gather(*(h.ask(question, carrier) for h in workers.values()))
            return '\n\n'.join(f'### {name}\n{ans}' for name, ans in zip(workers, answers))

        self.graph = create_agent(
            _llm(self.model),
            [list_campaigns, ask_campaign, ask_all],
            system_prompt=(
                'You coordinate analysts of Improv X-ray burst (XRB) simulation campaigns; each '
                'analyst (worker) sees ONLY its own campaign and has whole-campaign statistics tools. '
                'Break the user question into self-contained sub-questions. For anything that spans '
                'campaigns, use `ask_all` so every campaign answers the same question; use '
                '`ask_campaign` for follow-ups to one campaign. '
                'Combine the answers into one reply that reports numbers PER CAMPAIGN (a table is '
                'good) and names the campaign each number came from. You may add or compare numbers '
                'that workers report; do not invent any. If a worker could not answer, say so.'
            ),
            checkpointer=MemorySaver(),
        )

    @action
    async def ready(self) -> bool:
        return True

    @action
    async def ask(self, question: str, thread_id: str = 'default') -> str:
        """Answer a (possibly cross-campaign) question; memory per thread_id."""
        result = await self.graph.ainvoke(
            {'messages': [{'role': 'user', 'content': question}]},
            config={'configurable': {'thread_id': thread_id}},
        )
        return str(result['messages'][-1].content)


async def launch_coordinator(manager: Manager, model: str = TOP_MODEL,
                             worker_model: str = WORKER_MODEL) -> Handle[CoordinatorAgent]:
    """Launch one worker per campaign plus the coordinator; return the coordinator's handle."""
    workers = {
        name: await manager.launch(CampaignAgent, args=(name,), kwargs={'model': worker_model})
        for name in xrb_data.campaign_names()
    }
    await asyncio.gather(*(h.ready() for h in workers.values()))  # waits for data loading
    coordinator = await manager.launch(CoordinatorAgent, args=(workers,), kwargs={'model': model})
    await coordinator.ready()
    return coordinator


async def main(model: str, worker_model: str) -> int:
    configure_mag_env()
    async with await Manager.from_exchange_factory(
        factory=LocalExchangeFactory(),
        log_config=recommended_logging(),
    ) as manager:
        coordinator = await launch_coordinator(manager, model, worker_model)
        print(f'Coordinator ready ({len(xrb_data.campaign_names())} campaign workers). Type a question (or "quit").')
        while True:
            try:
                question = (await asyncio.to_thread(input, '\n> ')).strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not question or question.lower() in {'quit', 'exit', 'q'}:
                break
            print(f'\n{await coordinator.ask(question)}')
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default=TOP_MODEL, help='Coordinator model')
    parser.add_argument('--worker-model', default=WORKER_MODEL, help='Worker model')
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.model, args.worker_model)))
