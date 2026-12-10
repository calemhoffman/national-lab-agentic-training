import argparse
import os
import atexit
import inspect
import json
import re
import time
import shlex
import subprocess
from pathlib import Path
from typing import Callable
from typing import Any

from openai import OpenAI
from openai.types.responses import Response
from openai.types.responses import ResponseFunctionToolCall
from pydantic import TypeAdapter

YOU_COLOR = "\u001b[94m"
ASSISTANT_COLOR = "\u001b[93m"
SYSTEM_COLOR = "\u001b[90m"
RESET_COLOR = "\u001b[0m"

# Together.ai serverless price (USD per 1M tokens) for gpt-oss-120B, checked 2026-11-12.
# The ALCF models are not sold there, so this is a stand-in; swap in any model's prices.
PRICE_PER_M = {"model": "gpt-oss-120B (Together.ai)", "input": 0.15, "output": 0.60}

def cost_usd(input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * PRICE_PER_M["input"] + output_tokens * PRICE_PER_M["output"]) / 1e6

# One JSON object per line; viewer.html polls this file.
LOG_PATH = Path(__file__).parent / "agent_log.jsonl"

LOGS_DIR = LOG_PATH.parent / "logs"                 # previous sessions' full logs
SESSIONS_PATH = LOG_PATH.parent / "sessions.jsonl"  # one summary line per question, viewer compares them

def log_event(kind: str, **data: Any) -> None:
    with LOG_PATH.open("a") as f:
        f.write(json.dumps({"t": time.time(), "kind": kind, **data}) + "\n")

def summarize_turns(events: list[dict], note: str = "") -> list[dict]:
    '''One summary per user question: tokens, cost, tool calls, and whether it ended in a reply.'''
    turns, cur, skills, model = [], None, [], None
    for e in events:
        k = e["kind"]
        if k == "session":
            model = e.get("model")
            s = e.get("skills")
            skills = [x["name"] for x in s] if isinstance(s, list) else (["on"] if s else [])
        elif k == "user":
            cur = {"t": e["t"], "question": e["text"][:120], "model": model, "skills": skills,
                   "requests": 0, "tool_calls": 0, "auto": 0, "blocked": 0, "denied": 0,
                   "redacted": 0, "input": 0, "output": 0, "replied": False, "note": note}
            turns.append(cur)
        elif cur is None:
            continue
        elif k == "usage":
            cur["requests"] += 1
            cur["input"] += e["input"]
            cur["output"] += e["output"]
        elif k == "tool_call":
            cur["tool_calls"] += 1
            cur["auto"] += bool(e.get("auto"))
            cur["replied"] = False
        elif k == "tool_result":
            cur["blocked"] += e["output"].startswith("Error: refusing paths")
            cur["denied"] += e["output"].startswith("The user denied")
            cur["redacted"] += e.get("redacted", 0)
        elif k == "assistant":
            cur["replied"] = True   # stays True only if no tool call follows: the turn ended in a reply
        elif k in ("denied_stop", "stopped"):
            cur["replied"] = False
    for c in turns:
        c["cost"] = cost_usd(c["input"], c["output"])
    return turns

def finish_session() -> None:
    events = [json.loads(line) for line in LOG_PATH.read_text().splitlines() if line]
    with SESSIONS_PATH.open("a") as f:
        for turn in summarize_turns(events):
            f.write(json.dumps(turn) + "\n")

SYSTEM_PROMPT = """
You are a coding assistant whose goal it is to help us solve coding tasks. 
You have access to a series of tools you can execute to read, write and execute code.
After receiving a tool_result, continue the task.
If no tool is needed, respond normally.

Only run safe commands --- those that read, write or run commands in the current directory.
Only run the minimal set of commands needed to complete your task.
Refuse unsafe or unethical tasks.
"""

def find_skills(root: str = ".agents/skills") -> list[dict]:
    '''Reads name + description from each SKILL.md frontmatter.'''
    import yaml
    out = []
    for f in sorted(Path(root).glob("*/SKILL.md")):
        meta = yaml.safe_load(f.read_text().split("---")[1])
        out.append({"name": meta["name"], "description": meta["description"], "path": str(f)})
    return out

def skills_prompt(skills: list[dict]) -> str:
    '''Lists skills like Pi does: name + description + path; the model reads SKILL.md on demand.'''
    lines = [f"- {s['name']}: {s['description']} (read {s['path']} before using it)" for s in skills]
    return "\n\nAvailable skills:\n" + "\n".join(lines) if lines else ""

def check_path(path: str) -> Path:
    '''Resolves path and raises ValueError if it is outside the current directory.'''
    p = Path(path).resolve()  # resolve() follows symlinks and "..", so neither can escape
    if not p.is_relative_to(Path.cwd()):
        raise ValueError(f"{path} is outside the current directory")
    return p

MAX_CHARS = 10_000  # ~2,500 tokens per tool result

def truncate(text: str, limit: int = MAX_CHARS) -> str:
    '''Keeps the first and last limit/2 chars; headers and errors live at the ends.'''
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n[... {len(text) - 2 * half:,} chars cut ...]\n{text[-half:]}"

def read_file(path: str, offset: int = 1, limit: int = 200) -> str:
    '''Reads part of a file, `limit` lines starting at line `offset`.
    Only files inside the current directory are allowed.

    Each line is prefixed with its line number and a tab; the number and tab
    are NOT part of the file, so leave them out of edit_file's old_content.
    A footer says which lines were shown and the offset to read the next page.

    Args:
        path: Path to the file, relative to the current directory.
        offset: First line to read (1-based). Default 1.
        limit: Maximum number of lines to return. Default 200.
    '''
    lines = check_path(path).read_text().splitlines()
    if not lines:
        return "[empty file]"
    start = max(offset, 1) - 1
    if start >= len(lines):
        return f"[offset {offset} is past the end; the file has {len(lines)} lines]"
    page = lines[start:start + max(limit, 1)]
    end = start + len(page)
    body = "\n".join(f"{n}\t{line}" for n, line in enumerate(page, start + 1))
    footer = f"[lines {start + 1}-{end} of {len(lines)}"
    footer += f". Call again with offset={end + 1} for more]" if end < len(lines) else "]"
    return truncate(body) + "\n" + footer  # footer outside truncate so it is never cut

def edit_file(path: str, old_content: str, new_content: str) -> bool:
    '''Edits a file.
    
    Replaces the first occurrence of old_content with new_content.
    To append to a file, pass an empty old_content. 
    The file is created if it does not exist.
    Only files inside the current directory are allowed.

    Args:
        path: Path to the file, relative to the current directory.
        old_content: Exact text to replace, or empty to append.
        new_content: Text to insert in place of old_content.

    Returns True if the file was edited. Raises ValueError if old_content
    was not found.
    '''
    p = check_path(path)
    content = p.read_text() if p.exists() else ""

    if old_content == "":
        content += new_content
    elif old_content not in content:
        raise ValueError(f"old_content not found in {path}")
    else:
        content = content.replace(old_content, new_content, 1)

    p.write_text(content)
    return True

def run_command(cmd: str) -> str:
    '''Runs a shell command in the current directory and returns its output.

    Use this to list files, run scripts or tests, and check results.
    Commands time out after 60 seconds; do not start interactive programs.
    Stay in the current directory: arguments that are absolute paths
    (/...), home paths (~...), contain "..", or use $variables / $(...) /
    backticks are rejected.

    Args:
        cmd: The shell command to run, e.g. "ls" or "python script.py".

    Returns the exit code, stdout and stderr. A non-zero exit code means
    the command failed; read stderr to see why. Long stdout/stderr is cut
    in the middle; use grep, head or tail to see a specific part.
    '''
    # shortcut: a speed bump, not a sandbox (python -c "open('/etc/x')" gets through); use a container for real isolation.
    try:
        tokens = shlex.split(cmd)
    except ValueError:
        tokens = cmd.split()
    # $VAR / $(...) / `...` are expanded by the shell AFTER this check, so they could hide any path.
    outside = [t for t in tokens if t.startswith(("/", "~")) or ".." in t or "$" in t or "`" in t]
    if outside:
        return f"Error: refusing paths outside the current directory: {outside}"
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return f"Error: command timed out after 60s: {cmd}"
    return f"exit code: {r.returncode}\nstdout:\n{truncate(r.stdout)}\nstderr:\n{truncate(r.stderr)}"

TOOL_REGISTRY = {
    func.__name__:func for func in [read_file, edit_file, run_command]
}

def generate_tool_schema(func: Callable[..., Any]) -> dict:
    '''Generates the tool description.'''

    return {
        'type': 'function',
        'name': func.__name__,
        'description': inspect.getdoc(func),
        'parameters': TypeAdapter(func).json_schema(),
    }

def extract_tool_calls(response: Response) -> list[ResponseFunctionToolCall]:
    '''Returns the function calls the model requested in its response.'''
    return [item for item in response.output if item.type == 'function_call']

# Read-only commands that may run without asking (allowlist: anything unlisted is asked).
SAFE_COMMANDS = {"ls", "pwd", "cat", "head", "tail", "wc", "grep", "find",
                 "diff", "sort", "uniq", "stat", "file", "echo"}  # echo is safe: > and $ are blocked below
FIND_ACTIONS = {"-delete", "-exec", "-execdir", "-ok", "-okdir",
                "-fprint", "-fprint0", "-fprintf", "-fls"}

def writes_files(cmd: str, args: list[str]) -> bool:
    '''Catches the allowlisted commands that can still write or run things.'''
    if cmd == "find":
        return any(a in FIND_ACTIONS for a in args)
    if cmd == "sort":  # -o FILE / --output writes; "-ro" is -r plus -o
        return any(a.startswith("--o") or (a.startswith("-") and not a.startswith("--") and "o" in a) for a in args)
    if cmd == "uniq":  # "uniq in out" writes out; allow at most one file argument
        return len([a for a in args if not a.startswith("-")]) > 1
    return False

def is_safe(name: str, arguments: str) -> bool:
    '''True if a tool call is read-only and can skip the approval prompt.'''
    if name == "read_file":
        return True  # check_path already confines it to the current directory
    if name != "run_command":
        return False
    try:
        cmd = json.loads(arguments)["cmd"]
        if any(c in cmd for c in "$`\n"):  # substitution / variables / a second command
            return False
        lex = shlex.shlex(cmd, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        tokens = list(lex)
    except (ValueError, KeyError, TypeError):
        return False

    # Split into commands at | ; && ||; every one must be safe. Other operators (> < & parentheses) mean ask.
    stages: list[list[str]] = [[]]
    for t in tokens:
        if t in {"|", ";", "&&", "||"}:
            stages.append([])
        elif set(t) <= set("();<>|&"):
            return False
        else:
            stages[-1].append(t)
    return all(s and s[0] in SAFE_COMMANDS and not writes_files(s[0], s[1:]) for s in stages)

# shortcut: regex redaction misses secrets with no telltale key or format (e.g. "db: hunter2");
# the real fix is running the agent where no secrets exist.
SECRET_PATTERNS = [
    # PEM private key blocks
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
     "[REDACTED PRIVATE KEY]"),
    # key = value / key: value, where the key name sounds secret; keep the key, hide the value
    (re.compile(r"(?i)((?:password|passwd|secret|token|api[_-]?key|access[_-]?key|private[_-]?key)\w*[\"']?\s*[:=]\s*[\"']?)([^\s\"']+)"),
     r"\1[REDACTED]"),
    # well-known token formats: OpenAI-style, GitHub, AWS access key id, Slack
    (re.compile(r"\b(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_\w{30,}|AKIA[0-9A-Z]{16}|xox[abprs]-[A-Za-z0-9-]{10,})\b"),
     "[REDACTED]"),
]

def redact(text: str) -> tuple[str, int]:
    '''Masks likely secrets in tool output before it reaches the model or the log.'''
    total = 0
    for pattern, replacement in SECRET_PATTERNS:
        text, n = pattern.subn(replacement, text)
        total += n
    return text, total

DENIED = "The user denied this tool call. Do not retry it another way; wait for their instructions."

def approve() -> str:
    '''Asks the user to approve a tool call. Ctrl-C / EOF count as "no" instead of crashing.'''
    try:
        return input(f"{SYSTEM_COLOR}Approve? [y/N]:{RESET_COLOR} ").strip().lower()
    except (KeyboardInterrupt, EOFError):
        print()
        return "n"

def execute_tool_call(call: ResponseFunctionToolCall) -> dict[str, Any]:
    '''Runs the requested tool.'''
    
    print(f"{SYSTEM_COLOR}Tool call: {call.name}({call.arguments}){RESET_COLOR}")
    auto = is_safe(call.name, call.arguments)
    log_event("tool_call", name=call.name, args=call.arguments, auto=auto)
    tool = TOOL_REGISTRY.get(call.name)
    if tool is None:
        output = f"Error: unknown tool '{call.name}'"
    elif not auto and approve() not in ('y', 'yes'):
        output = DENIED
    else:
        if auto:
            print(f"{SYSTEM_COLOR}Auto-approved (read-only).{RESET_COLOR}")
        try:
            # Validates the JSON arguments against the tool's signature, then calls it.
            result = TypeAdapter(tool).validate_json(call.arguments)
            output = str(result)
        except Exception as e:
            output = f"Error: {e}"

    # Redact here so every tool (and any added later) is covered in one place.
    output, redacted = redact(output)
    if redacted:
        print(f"{SYSTEM_COLOR}Redacted {redacted} likely secret(s) from the output.{RESET_COLOR}")
    log_event("tool_result", name=call.name, output=output, redacted=redacted)
    return {
        'type': 'function_call_output',
        'call_id': call.call_id,
        'output': output,
    }


def coding_agent_loop(model: str, max_iter: int = 20, skills: bool = False):
    client = OpenAI()
    found = find_skills() if skills else []
    instructions = SYSTEM_PROMPT + skills_prompt(found)

    tools = [generate_tool_schema(tool) for tool in TOOL_REGISTRY.values()]

    conversation: list[dict[str, Any]]= []
    if LOG_PATH.exists() and LOG_PATH.stat().st_size:   # keep the previous session instead of deleting it
        LOGS_DIR.mkdir(exist_ok=True)
        LOG_PATH.rename(LOGS_DIR / f"agent_log_{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    LOG_PATH.write_text("")
    atexit.register(finish_session)  # also runs if the session crashes, so the summary is never lost
    log_event("session", model=model, max_iter=max_iter, price=PRICE_PER_M,
              skills=[{"name": s["name"], "path": s["path"]} for s in found])
    total_in = total_out = 0
    while True:
        try:
            user_input = input(f"{YOU_COLOR}You:{RESET_COLOR} ")
        except (KeyboardInterrupt, EOFError):
            break

        if user_input.strip().lower() == 'exit' or user_input.strip().lower() == 'quit':
            print(f"{SYSTEM_COLOR}Goodbye!{RESET_COLOR}")
            break

        conversation.append({
            "role": "user",
            "content": user_input.strip()
        })
        log_event("user", text=user_input.strip())

        for i in range(max_iter):
            log_event("round", n=i + 1, max_iter=max_iter)
            response = client.responses.create(
                model=model,
                instructions=instructions,
                input=conversation,
                tools=tools,
            )
            # Keep the model's own items (incl. function_call) so each call_id has a match.
            conversation += response.output

            u = response.usage
            if u:
                total_in += u.input_tokens
                total_out += u.output_tokens
                details = u.input_tokens_details
                log_event("usage", input=u.input_tokens, output=u.output_tokens,
                          cached=(details.cached_tokens or 0) if details else 0,
                          total_input=total_in, total_output=total_out,
                          cost=cost_usd(total_in, total_out))
            if response.output_text:
                print(f"{ASSISTANT_COLOR}Assistant:{RESET_COLOR} {response.output_text}")
                log_event("assistant", text=response.output_text)

            calls = extract_tool_calls(response)
            if not calls:
                break
            # Run every call from this round before asking the model again.
            results = [execute_tool_call(call) for call in calls]
            conversation += results
            # A denial hands control back to the user; otherwise the model tends to retry the
            # same goal by other routes (seen: ~10 workarounds, ~40k tokens).
            if any(r["output"] == DENIED for r in results):
                print(f"{SYSTEM_COLOR}Tool call denied; tell the agent how to proceed.{RESET_COLOR}")
                log_event("denied_stop")
                break
        else:
            print(f"{SYSTEM_COLOR}Stopped after {max_iter} rounds of tool calls.{RESET_COLOR}")
            log_event("stopped", max_iter=max_iter)

        print(f"{SYSTEM_COLOR}Session so far: {total_in:,} input + {total_out:,} output tokens"
              f" ≈ ${cost_usd(total_in, total_out):.4f} at {PRICE_PER_M['model']} prices{RESET_COLOR}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-m', '--model', default=os.environ.get('ALCF_MODEL', 'nemotron-3-ultra'))
    parser.add_argument('--skills', action='store_true', help='advertise .agents/skills/* in the system prompt')
    ops = parser.parse_args()
    coding_agent_loop(ops.model, skills=ops.skills)