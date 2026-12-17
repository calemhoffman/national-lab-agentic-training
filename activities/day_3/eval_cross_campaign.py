"""Score an agent on eval_cross_campaign.json: accuracy, time, tokens, tool calls.

Run: uv run python eval_cross_campaign.py [--agent single|coordinator] [--model M] [--only ID ...]
Each question gets a fresh conversation thread. Steps 2 and 3 reuse this file.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
import unicodedata
from pathlib import Path

from academy.exchange import LocalExchangeFactory
from academy.manager import Manager

import my_coordinator
from mag_inference import configure_mag_env
from mag_inference import TOP_MODEL
from mag_inference import WORKER_MODEL
from my_agent_langchain import NucAstroLangChainAgent

EVAL_PATH = Path(__file__).with_name('eval_cross_campaign.json')


def grade(answer: str, must_contain: list[list[str]]) -> list[str]:
    """Return the groups that are missing; each group passes if any alternative appears.

    shortcut: substring grading (commas and case ignored) can pass a wrong answer that
    mentions the right tokens; upgrade to an LLM judge if scores look too generous.
    """
    # NFKC turns styled characters into plain ones, e.g. "29S(p,g)³⁰Cl" -> "29S(p,g)30Cl".
    text = re.sub(r'(?<=\d),(?=\d)', '', unicodedata.normalize('NFKC', answer)).lower()
    return [' | '.join(g) for g in must_contain if not any(alt.lower() in text for alt in g)]


async def run_cases(ask, cases: list[dict], t0: float) -> None:
    """ask(case) -> (answer, tokens, tool_calls). Prints one line per case and the score."""
    passed = tokens = 0
    for case in cases:
        t = time.time()
        try:
            answer, used, calls = await ask(case)
        except Exception as exc:  # one timeout must not lose the remaining questions
            print(f"ERROR {case['id']:26s} {time.time() - t:5.1f}s  tokens not counted  {type(exc).__name__}: {str(exc)[:200]}")
            continue
        missing = grade(answer, case['must_contain'])
        passed += not missing
        tokens += used
        print(f"{'PASS' if not missing else 'FAIL'}  {case['id']:26s} {time.time() - t:5.1f}s {used:7d} tok  tools={calls}")
        if missing:
            print(f'      missing: {missing}\n      answer:  {answer[:400]!r}')
    print(f'\nSCORE {passed}/{len(cases)}  tokens={tokens}  total {time.time() - t0:.0f}s')


async def main(agent_kind: str, model: str, worker_model: str, only: list[str]) -> None:
    configure_mag_env()
    cases = [c for c in json.loads(EVAL_PATH.read_text()) if not only or c['id'] in only]
    t0 = time.time()

    if agent_kind == 'single':
        agent = NucAstroLangChainAgent(model=model)
        await agent.agent_on_startup()
        print(f'agent=single model={model}  startup {time.time() - t0:.0f}s\n')

        async def ask(case):
            result = await agent.graph.ainvoke(
                {'messages': [{'role': 'user', 'content': case['question']}]},
                config={'configurable': {'thread_id': case['id']}},
            )
            msgs = result['messages']
            used = sum((getattr(m, 'usage_metadata', None) or {}).get('total_tokens', 0) for m in msgs)
            calls = [tc['name'] for m in msgs for tc in (getattr(m, 'tool_calls', None) or [])]
            return str(msgs[-1].content), used, calls

        await run_cases(ask, cases, t0)
        return

    async with await Manager.from_exchange_factory(factory=LocalExchangeFactory()) as manager:
        coordinator = await my_coordinator.launch_coordinator(manager, model, worker_model)
        print(f'agent=coordinator model={model} workers={worker_model}  startup {time.time() - t0:.0f}s\n')

        async def ask(case):
            before = my_coordinator.total_tokens()  # counts coordinator + all workers
            answer = await coordinator.ask(case['question'], case['id'])
            return answer, my_coordinator.total_tokens() - before, ['see Phoenix']

        await run_cases(ask, cases, t0)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--agent', choices=['single', 'coordinator'], default='single')
    p.add_argument('--model', default=TOP_MODEL)
    p.add_argument('--worker-model', default=WORKER_MODEL, help='coordinator only')
    p.add_argument('--only', nargs='*', default=[])
    a = p.parse_args()
    asyncio.run(main(a.agent, a.model, a.worker_model, a.only))
