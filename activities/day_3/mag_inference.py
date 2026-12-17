"""One place for AmSC Model Access Gateway (MAG) settings, shared by the Day 3 agents and web app.

MAG serves both API styles:
  OpenAI-style (LangChain):  {MAG_BASE_URL}/v1/chat/completions
  Anthropic-style (Claude):  {MAG_BASE_URL}/v1/messages
List what is served: GET {MAG_BASE_URL}/v1/models
Docs: https://docs.amsc.energy.gov/mag-get-started
"""
from __future__ import annotations

import os

MAG_BASE_URL = 'https://mag.genesis.americansciencecloud.org'
TOP_MODEL = os.environ.get('MAG_MODEL', 'gemini-4-carbon')
# Coordinator workers mostly call fixed tools and report numbers, so use a cheaper model at low effort.
WORKER_MODEL = 'gemini-4-hydrogen:low'


def configure_mag_env() -> None:
    """Point OpenAI- and Anthropic-style clients at MAG, using the PAT in AMSC_TOKEN.

    Overwrites existing values so a key is never paired with another provider's URL.
    """
    token = os.environ.get('AMSC_TOKEN')
    if not token:
        raise SystemExit('AMSC_TOKEN is not set: generate a PAT at https://my.amsc.energy.gov/dashboard')
    os.environ['OPENAI_BASE_URL'] = f'{MAG_BASE_URL}/v1'
    os.environ['ANTHROPIC_BASE_URL'] = MAG_BASE_URL
    os.environ['OPENAI_API_KEY'] = os.environ['ANTHROPIC_AUTH_TOKEN'] = token
    os.environ['CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS'] = '1'  # MAG docs: recommended for compatibility
