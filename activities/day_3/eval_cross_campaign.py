"""Score an agent on eval_cross_campaign.json: accuracy, time, tokens, tool calls.

Run: uv run python eval_cross_campaign.py [--model M] [--only ID ...]
Each question gets a fresh conversation thread. Steps 2 and 3 reuse this file.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from pathlib import Path

from alcf_inference import configure_alcf_env
from alcf_inference import TOP_MODEL
from my_agent_langchain import NucAstroLangChainAgent

EVAL_PATH = Path(__file__).with_name('eval_cross_campaign.json')


def grade(answer: str, must_contain: list[list[str]]) -> list[str]:
    """Return the groups that are missing; each group passes if any alternative appears.

    shortcut: substring grading (commas and case ignored) can pass a wrong answer that
    mentions the right tokens; upgrade to an LLM judge if scores look too generous.
    """
    text = re.sub(r'(?<=\d),(?=\d)', '', answer).lower()
    return [' | '.join(g) for g in must_contain if not any(alt.lower() in text for alt in g)]


async def main(model: str, only: list[str]) -> None:
    configure_alcf_env()
    cases = [c for c in json.loads(EVAL_PATH.read_text()) if not only or c['id'] in only]
    agent = NucAstroLangChainAgent(model=model)
    t0 = time.time()
    await agent.agent_on_startup()
    print(f'model={model}  startup {time.time() - t0:.0f}s\n')

    passed = tokens = 0
    for case in cases:
        t = time.time()
        result = await agent.graph.ainvoke(
            {'messages': [{'role': 'user', 'content': case['question']}]},
            config={'configurable': {'thread_id': case['id']}},
        )
        msgs = result['messages']
        answer = str(msgs[-1].content)
        used = sum((getattr(m, 'usage_metadata', None) or {}).get('total_tokens', 0) for m in msgs)
        calls = [tc['name'] for m in msgs for tc in (getattr(m, 'tool_calls', None) or [])]
        missing = grade(answer, case['must_contain'])
        passed += not missing
        tokens += used
        print(f"{'PASS' if not missing else 'FAIL'}  {case['id']:26s} {time.time() - t:5.1f}s {used:7d} tok  tools={calls}")
        if missing:
            print(f'      missing: {missing}\n      answer:  {answer[:400]!r}')
    print(f'\nSCORE {passed}/{len(cases)}  tokens={tokens}  total {time.time() - t0:.0f}s')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', default=TOP_MODEL)
    p.add_argument('--only', nargs='*', default=[])
    a = p.parse_args()
    asyncio.run(main(a.model, a.only))
