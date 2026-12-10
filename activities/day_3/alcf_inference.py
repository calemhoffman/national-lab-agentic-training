"""One place for ALCF inference settings, shared by the Day 3 agents and web app.

tara serves both API styles from one base URL:
  OpenAI-style (LangChain):  {ALCF_BASE_URL}/v1/chat/completions
  Anthropic-style (Claude):  {ALCF_BASE_URL}/v1/messages
List what is served: GET https://inference-api.alcf.anl.gov/resource_server/list-endpoints
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess

logger = logging.getLogger(__name__)

ALCF_BASE_URL = 'https://inference-api.alcf.anl.gov/resource_server/tara/api'
# Chosen 2026-12-10: top-tier model on tara, tool calling passed the agent eval, works with both APIs.
TOP_MODEL = os.environ.get('ALCF_MODEL', 'nemotron-3-ultra')


def _fetch_token() -> str | None:
    """Ask the local ALCF CLIs for an inference token (needs a prior login)."""
    commands = [
        ['alcf-ai', 'auth', 'get-access-token'],
        ['uvx', 'alcf-tokens', 'get-token', 'inference'],
    ]
    for cmd in commands:
        if not shutil.which(cmd[0]):
            continue
        try:
            token = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
        except subprocess.CalledProcessError:
            continue
        if token:
            return token
    return None


def configure_alcf_env() -> None:
    """Point OpenAI- and Anthropic-style clients at ALCF; fetch a token if none is set.

    Values already in the environment (e.g. from `source alcf_env.sh`) win.
    """
    os.environ.setdefault('OPENAI_BASE_URL', f'{ALCF_BASE_URL}/v1')
    os.environ.setdefault('ANTHROPIC_BASE_URL', ALCF_BASE_URL)

    token = os.environ.get('OPENAI_API_KEY') or os.environ.get('ANTHROPIC_AUTH_TOKEN') or _fetch_token()
    if not token:
        logger.warning(
            'No ALCF token found. Run `uvx alcf-tokens login inference` once, '
            'then `source alcf_env.sh` (tokens expire after 48h).'
        )
        return
    os.environ.setdefault('OPENAI_API_KEY', token)
    os.environ.setdefault('ANTHROPIC_AUTH_TOKEN', token)
