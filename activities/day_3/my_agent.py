from __future__ import annotations

import argparse
import asyncio
import gzip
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
from claude_agent_sdk import ClaudeAgentOptions
from claude_agent_sdk import ClaudeSDKClient
from claude_agent_sdk import create_sdk_mcp_server
from claude_agent_sdk import ResultMessage
from claude_agent_sdk import tool

logger = logging.getLogger(__name__)

DEFAULT_MODEL = 'muse-spark-bf16'
ALCF_ANTHROPIC_BASE_URL = 'https://inference-api.alcf.anl.gov/resource_server/tara/api'
MANIFEST_DIR = Path('/Users/L00057898/Documents/GitHub/science-results/manifest/xrb')


def _configure_alcf_env() -> None:
    """Populate ALCF Anthropic env vars if not already set."""
    if os.environ.get('ANTHROPIC_API_KEY'):
        return
    os.environ.setdefault('ANTHROPIC_BASE_URL', ALCF_ANTHROPIC_BASE_URL)
    if os.environ.get('ANTHROPIC_AUTH_TOKEN'):
        return

    commands = []
    if shutil.which('alcf-ai'):
        commands.append(['alcf-ai', 'auth', 'get-access-token'])
    if shutil.which('uvx'):
        commands.append(['uvx', 'alcf-tokens', 'get-token', 'inference'])

    for cmd in commands:
        try:
            token = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
            if token:
                os.environ['ANTHROPIC_AUTH_TOKEN'] = token
                return
        except Exception:
            continue

    logger.warning(
        'No ANTHROPIC_AUTH_TOKEN or ANTHROPIC_API_KEY found and automatic ALCF token '
        'lookup failed. Export ANTHROPIC_AUTH_TOKEN (or ANTHROPIC_API_KEY) before running.'
    )


class NucAstroManifest:
    """Read-only interface to local Improv XRB simulation manifests."""

    def __init__(self, manifest_dir: Path = MANIFEST_DIR) -> None:
        self.manifest_dir = Path(manifest_dir)

    def _campaign_files(self) -> dict[str, list[Path]]:
        """Group .jsonl.gz manifest files by campaign name."""
        campaigns: dict[str, list[Path]] = {}
        for path in sorted(self.manifest_dir.glob('*.jsonl.gz')):
            # Strip '.jsonl.gz' and optional '.partNN' suffix to get campaign name
            name = path.name.removesuffix('.jsonl.gz')
            if '.part' in name:
                name = name.rsplit('.part', 1)[0]
            campaigns.setdefault(name, []).append(path)
        return campaigns

    def list_campaigns(self) -> list[dict[str, Any]]:
        """Return available campaigns with their file counts and total size in MB."""
        summary = []
        for name, files in self._campaign_files().items():
            total_mb = sum(f.stat().st_size for f in files) / (1024 * 1024)
            summary.append({
                'campaign': name,
                'files': len(files),
                'compressed_mb': round(total_mb, 2),
            })
        return summary

    def query_runs(
        self,
        campaign: str,
        rate_filter: str | None = None,
        status: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Stream manifest rows for a campaign and return up to `limit` matches."""
        files = self._campaign_files().get(campaign)
        if not files:
            raise ValueError(f'Unknown campaign: {campaign}')

        matches: list[dict[str, Any]] = []
        for path in files:
            with gzip.open(path, 'rt', encoding='utf-8') as f:
                for line in f:
                    row = json.loads(line)
                    if status and row.get('status') != status:
                        continue
                    rate_changes = row.get('inputs', {}).get('rate_changes', [])
                    if rate_filter and not any(rate_filter in r for r in rate_changes):
                        continue
                    matches.append({
                        'run_id': row.get('run_id'),
                        'status': row.get('status'),
                        'error': row.get('error'),
                        'rate_changes': rate_changes,
                        'flows_ok': row.get('flows_ok'),
                        'features': row.get('features'),
                    })
                    if len(matches) >= limit:
                        return matches
        return matches


class NucAstroAgent(Agent):
    """An LLM-powered agent for exploring Improv XRB simulation manifests."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        manifest_dir: Path = MANIFEST_DIR,
    ) -> None:
        self.model = model
        self.manifest = NucAstroManifest(manifest_dir)
        self.client: ClaudeSDKClient | None = None

    async def agent_on_startup(self) -> None:
        @tool(
            'list_campaigns',
            'List available Improv XRB campaigns, file counts, and compressed sizes.',
            {},
        )
        async def list_campaigns(_args: dict[str, Any]) -> dict[str, Any]:
            text = json.dumps(self.manifest.list_campaigns(), indent=2)
            return {'content': [{'type': 'text', 'text': text}]}

        @tool(
            'query_runs',
            (
                'Stream a campaign manifest and return up to `limit` matching runs. '
                'Optional filters: `rate_filter` (substring in rate_changes, e.g. "59Cu(p,g)") '
                'and `status` (e.g. "ok" or "integration_error").'
            ),
            {
                'campaign': str,
                'rate_filter': str,
                'status': str,
                'limit': int,
            },
        )
        async def query_runs(args: dict[str, Any]) -> dict[str, Any]:
            try:
                rows = self.manifest.query_runs(
                    campaign=args['campaign'],
                    rate_filter=args.get('rate_filter') or None,
                    status=args.get('status') or None,
                    limit=min(int(args.get('limit', 10)), 25),
                )
                text = json.dumps(rows, indent=2)
            except Exception as exc:
                text = f'Error: {exc}'
            return {'content': [{'type': 'text', 'text': text}]}

        options = ClaudeAgentOptions(
            model=self.model,
            system_prompt=(
                'You are a nuclear astrophysics research assistant helping the user '
                'explore X-ray burst (XRB) simulation manifests generated on Improv. '
                'Use `list_campaigns` to see available datasets and `query_runs` to '
                'inspect run statuses, rate changes, and burst features. '
                'Be concise and cite exact run_ids and values from tool outputs.'
            ),
            mcp_servers={
                'nucastro': create_sdk_mcp_server(
                    'nucastro',
                    tools=[list_campaigns, query_runs],
                ),
            },
            tools=[],
            strict_mcp_config=True,
            allowed_tools=[
                'mcp__nucastro__list_campaigns',
                'mcp__nucastro__query_runs',
            ],
            max_turns=10,
        )

        self.client = ClaudeSDKClient(options=options)
        await self.client.connect()

    async def agent_on_shutdown(self) -> None:
        if self.client is not None:
            await self.client.disconnect()

    @action
    async def ready(self) -> bool:
        """No-op action to ensure startup has completed before prompting."""
        return True

    @action
    async def ask(self, question: str) -> str:
        """Answer a question about the Improv XRB simulation manifests."""
        result = ''
        await self.client.query(question)
        async for message in self.client.receive_response():
            if isinstance(message, ResultMessage):
                result = message.result or ''
        return result


async def main(model: str = DEFAULT_MODEL) -> int:
    _configure_alcf_env()
    async with await Manager.from_exchange_factory(
        factory=LocalExchangeFactory(),
        log_config=recommended_logging(),
    ) as manager:
        hdl = await manager.launch(NucAstroAgent, kwargs={'model': model})
        await hdl.ready()
        print('NucAstroAgent ready. Type a question (or "quit" to exit).')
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
