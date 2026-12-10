# National Labs Agentic Workshop

Hands-on materials for the **National Labs Agentic Workshop**, a four-day course on building, evaluating, and scaling LLM agents for research applications.

The workshop starts with direct model inference and tool calling, then progresses through agentic frameworks, coding agents, context engineering, retrieval-augmented generation (RAG), remote execution, and multi-agent coordination. 
The examples use Python and [ALCF inference service](https://docs.alcf.anl.gov/services/inference-endpoints/).

## What you will learn

- How tool calling and agent loops turn an LLM into an agent
- How to build structured, multi-step workflows with LangGraph and Pydantic
- How to expose domain tools through the Model Context Protocol (MCP)
- How coding agents read files, edit code, and execute commands
- How to evaluate long-context recall and compare it with RAG
- How agents can invoke computations on remote resources with Globus Compute
- How different communication patterns enable multi-agent systems 

## Repository contents

| Path | Contents |
| --- | --- |
| `activities/day_1/` | Model inference, structured extraction, review strategies, tool calling, LangGraph, MCP, and Globus Compute |
| `activities/day_2/` | A simple coding agent, agent skills, long-context evaluation, and RAG with Chroma |
| `activities/day_3/` | Multi-agent examples built with Academy and the Claude Agent SDK |
| `slides/` | Slide decks for each day |
| `pyproject.toml` | Python version and project dependencies |
| `uv.lock` | Locked dependency versions for reproducible setup with `uv` |
| `Agents.md` | Guidance for AI coding assistants working through the tutorials |

Several activity files are intentionally incomplete starter code. Look for `TODO` comments and follow the day-specific instructions below.
