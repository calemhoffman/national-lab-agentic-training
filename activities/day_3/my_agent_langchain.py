from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from academy.agent import action
from academy.agent import Agent
from academy.exchange import LocalExchangeFactory
from academy.logging.recommended import recommended_logging
from academy.manager import Manager
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

from my_agent import MANIFEST_DIR
from my_agent import NucAstroManifest

logger = logging.getLogger(__name__)

DEFAULT_MODEL = 'beam-1.0-fp8'
ALCF_OPENAI_BASE_URL = 'https://inference-api.alcf.anl.gov/resource_server/tara/api/v1'


def _configure_alcf_openai_env() -> None:
    """Populate ALCF OpenAI-compatible env vars if not already set."""
    if os.environ.get('OPENAI_API_KEY'):
        return
    os.environ.setdefault('OPENAI_BASE_URL', ALCF_OPENAI_BASE_URL)
    if shutil.which('uvx'):
        try:
            token = subprocess.check_output(
                ['uvx', 'alcf-tokens', 'get-token', 'inference'],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if token:
                os.environ['OPENAI_API_KEY'] = token
                return
        except Exception:
            pass

    logger.warning(
        'No OPENAI_API_KEY found and automatic ALCF token lookup failed. '
        'Run `source alcf_env.sh` or export OPENAI_API_KEY before running.'
    )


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
        self.thread_id = 'default'

    async def agent_on_startup(self) -> None:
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

        llm = ChatOpenAI(model=self.model, timeout=60, max_retries=1)
        self.graph = create_react_agent(
            llm,
            [list_campaigns, query_runs],
            prompt=(
                'You are a nuclear astrophysics research assistant helping the user '
                'explore X-ray burst (XRB) simulation manifests generated on Improv. '
                'Use `list_campaigns` to see available datasets and `query_runs` to '
                'inspect run statuses, rate changes, and burst features. '
                'Be concise and cite exact run_ids and values from tool outputs.'
            ),
            checkpointer=MemorySaver(),
        )

    @action
    async def ready(self) -> bool:
        """No-op action to ensure startup has completed before prompting."""
        return True

    @action
    async def ask(self, question: str) -> str:
        """Answer a question about the Improv XRB simulation manifests."""
        result = await self.graph.ainvoke(
            {'messages': [{'role': 'user', 'content': question}]},
            config={'configurable': {'thread_id': self.thread_id}},
        )
        return str(result['messages'][-1].content)


async def main(model: str = DEFAULT_MODEL) -> int:
    _configure_alcf_openai_env()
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
