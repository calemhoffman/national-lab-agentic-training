from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from academy.agent import action
from academy.agent import Agent
from academy.exchange import LocalExchangeFactory
from academy.logging.recommended import recommended_logging
from academy.manager import Manager
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver

from alcf_inference import configure_alcf_env
from alcf_inference import TOP_MODEL as DEFAULT_MODEL
import xrb_data
from my_agent import MANIFEST_DIR
from my_agent import NucAstroManifest
from tracing import setup_tracing


def _run(fn, *args) -> str:
    """Call an xrb_data query; return JSON, or the error text so the LLM can retry."""
    try:
        return json.dumps(fn(*args), indent=1)
    except ValueError as exc:
        return f'Error: {exc}'


class NucAstroLangChainAgent(Agent):
    """LangChain/LangGraph-powered Academy agent for Improv XRB manifests."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        manifest_dir: Path = MANIFEST_DIR,
    ) -> None:
        self.model = model
        self.manifest = NucAstroManifest(manifest_dir)
        self.graph: Any = None

    async def agent_on_startup(self) -> None:
        setup_tracing()  # no-op unless OTEL_EXPORTER_OTLP_ENDPOINT is set

        @tool
        def list_campaigns() -> str:
            """List available Improv XRB campaigns, file counts, and compressed sizes."""
            return json.dumps(self.manifest.list_campaigns(), indent=2)

        @tool
        def query_runs(
            campaign: str,
            rate_filter: str = '',
            status: str = '',
            limit: int = 10,
        ) -> str:
            """Stream a campaign manifest and return up to `limit` matching runs.

            Args:
                campaign: Exact campaign name from list_campaigns.
                rate_filter: Optional substring in rate_changes, e.g. "59Cu(p,g)".
                status: Optional run status, e.g. "ok" or "integration_error".
                limit: Maximum number of runs to return (capped at 25).
            """
            try:
                rows = self.manifest.query_runs(
                    campaign=campaign,
                    rate_filter=rate_filter or None,
                    status=status or None,
                    limit=min(limit, 25),
                )
                return json.dumps(rows, indent=2)
            except Exception as exc:
                return f'Error: {exc}'

        @tool
        def campaign_overview(campaign: str) -> str:
            """Whole-campaign summary: run count, status counts, design (rate changes per run,
            scale factors, distinct rates), baseline feature values, and valid feature names."""
            return _run(lambda c: xrb_data.load(c).overview(), campaign)

        @tool
        def rate_sensitivity(campaign: str, feature: str, scale: float | None = None, top_k: int = 10) -> str:
            """Rank ALL rates in a campaign by median relative change of `feature` from baseline.

            Args:
                campaign: Exact campaign name.
                feature: Feature name, e.g. "peak_flux_1e9_erg_cm2_s" or "recurrence_time_h".
                scale: Only runs where the rate was multiplied by this factor (e.g. 100); omit for all.
                top_k: How many top rates to return (max 50).
            """
            return _run(lambda: xrb_data.load(campaign).rate_sensitivity(feature, scale, top_k))

        @tool
        def rate_effect(campaign: str, rate: str, feature: str) -> str:
            """One rate, per scale factor: how many runs contain it (n_runs), how many of those
            failed (n_failed), and the relative change of `feature` (median/min/max).
            Use it for "how often does rate X at scale S run / fail" and for dose-response.

            Args:
                campaign: Exact campaign name.
                rate: Rate name without scale, e.g. "59Cu(p,g)60Zn"; a unique substring also works.
                feature: Feature name.
            """
            return _run(lambda: xrb_data.load(campaign).rate_effect(rate, feature))

        @tool
        def failures(campaign: str) -> str:
            """Every failed (non-ok) run in a campaign with its error and rate changes,
            plus the rate changes shared by all failures."""
            return _run(lambda: xrb_data.load(campaign).failures())

        # Load every campaign now (~17 s) so the first question is not slow.
        for name in xrb_data.campaign_names():
            await asyncio.to_thread(xrb_data.load, name)

        llm = ChatOpenAI(model=self.model, timeout=60, max_retries=1)
        self.graph = create_agent(
            llm,
            [list_campaigns, campaign_overview, rate_sensitivity, rate_effect, failures, query_runs],
            system_prompt=(
                'You are a nuclear astrophysics research assistant helping the user '
                'explore X-ray burst (XRB) simulation manifests generated on Improv. '
                'For any question about counts, rankings, or effects, use the aggregate tools '
                '(`campaign_overview`, `rate_sensitivity`, `rate_effect`, `failures`): they cover '
                'every run. `query_runs` returns only a sample, use it to show example runs. '
                'For cross-campaign questions, call the tools once per campaign and compare. '
                'In corr2/corr3 campaigns several rates change per run, so effects are marginal: '
                'say so. Never compute statistics yourself; quote exact values and run_ids '
                'from tool outputs and name the campaign each number comes from.'
            ),
            checkpointer=MemorySaver(),
        )

    @action
    async def ready(self) -> bool:
        """No-op action to ensure startup has completed before prompting."""
        return True

    @action
    async def ask(self, question: str, thread_id: str = 'default') -> str:
        """Answer a question; each thread_id keeps its own conversation memory."""
        # The OpenInference instrumentor turns thread_id into Phoenix's session.id (one per tab).
        result = await self.graph.ainvoke(
            {'messages': [{'role': 'user', 'content': question}]},
            config={'configurable': {'thread_id': thread_id}},
        )
        return str(result['messages'][-1].content)


async def main(model: str = DEFAULT_MODEL) -> int:
    configure_alcf_env()
    async with await Manager.from_exchange_factory(
        factory=LocalExchangeFactory(),
        log_config=recommended_logging(),
    ) as manager:
        hdl = await manager.launch(NucAstroLangChainAgent, kwargs={'model': model})
        await hdl.ready()
        print('NucAstroLangChainAgent ready. Type a question (or "quit" to exit).')
        while True:
            try:
                question = await asyncio.to_thread(input, '\n> ')
            except (EOFError, KeyboardInterrupt):
                break
            question = question.strip()
            if not question or question.lower() in {'quit', 'exit', 'q'}:
                break
            answer = await hdl.ask(question)
            print(f'\n{answer}')
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--model',
        default=DEFAULT_MODEL,
        help=f'Model used for LLM inference (default: {DEFAULT_MODEL})',
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.model)))
