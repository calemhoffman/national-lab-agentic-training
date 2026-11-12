# Coding Agent — Session Notes

Notes from completing `01_coding_agent.py` (Day 2), plus the viewer and safety
work added on top. Use this as a review guide and a checklist for next time.

---

## 1. The problem

Build a terminal coding agent: an LLM that can **read files, edit files, and run
commands** on your machine, with you approving every action.

Given (already in the file): system prompt, `read_file`, tool registry,
`generate_tool_schema` (docstring + type hints → JSON schema), `extract_tool_calls`,
`execute_tool_call` (approval + run + wrap result), outer chat loop.

Three TODOs:

| TODO | What it needed |
|---|---|
| `edit_file` | Replace first match / append if `old_content` empty / create file / raise if not found |
| `run_command` | `subprocess.run`, capture output, **write the docstring** (the model's only manual) |
| Agent loop | Call model → run tool calls → feed results back → repeat until no calls or `max_iter` |

---

## 2. What was built, in order

### Step 1 — `edit_file`
```python
p = check_path(path)                      # (added later, see Step 6)
content = p.read_text() if p.exists() else ""
if old_content == "":
    content += new_content                # append
elif old_content not in content:
    raise ValueError(...)                 # model sees "Error: ..." and retries
else:
    content = content.replace(old_content, new_content, 1)   # 1 = first only
p.write_text(content)
```
**Key point:** the empty check must come *before* the `in` check, because
`"" in anything` is always `True`.

### Step 2 — `run_command`
- `shell=True` → pipes/`&&`/globs work (but runs anything — approval is the guard).
- `capture_output=True, text=True` → strings, not terminal output.
- `timeout=60` → a hung/interactive command can't freeze the agent.
- Returns **exit code + stdout + stderr** so the model can diagnose its own failures.
- Timeout is *returned* as a string, not raised, so the model gets a useful message.

### Step 3 — the agent loop
```python
for i in range(max_iter):
    response = client.responses.create(model=..., instructions=SYSTEM_PROMPT,
                                       input=conversation, tools=tools)
    conversation += response.output          # keep the model's function_call items
    if response.output_text: print(...)
    calls = extract_tool_calls(response)
    if not calls: break                      # model is done
    conversation += [execute_tool_call(c) for c in calls]
else:
    print("Stopped after max_iter rounds")   # for/else: runs only if no break
```
- **Order matters:** append `response.output` *before* tool results — every
  `function_call_output` must match an earlier `function_call` by `call_id`.
- All calls from one round run before the next request (fewer round trips).
- `conversation` lives outside the `while True`, so memory persists across your messages.

### Step 4 — Memory: client side
Verified the ALCF endpoint does **not** support `previous_response_id` (HTTP 404
"Response … not found"). So the full history is resent every round.
Cost: long sessions grow the context; big tool outputs fill it fastest.

### Step 5 — Logging + viewer
- `log_event(kind, **data)` appends one JSON line to `activities/day_2/agent_log.jsonl`
  (cleared at session start, git-ignored).
- Events: `session`, `user`, `round`, `tool_call`, `tool_result`, `assistant`, `stopped`.
- `viewer.html`: plain HTML/JS, polls the log every second. Shows a colored
  timeline, `edit_file` as a red/green diff, failures in red, round counter,
  and sidebar lists of files read/edited and commands run.

### Step 6 — Safety hardening
- `check_path()` → `resolve()` then `is_relative_to(cwd)`. Used by `read_file` and
  `edit_file`. Catches `/etc/hosts`, `../x`, `sub/../../x`, and symlinks out.
- `run_command` rejects arguments starting with `/` or `~` or containing `..`.
  **This is a speed bump, not a sandbox** — `python -c "open('/etc/passwd')"` bypasses it.
- Docstrings state the rule, so the model knows before it tries.

### Step 7 — Crash fix
`approve()` wraps the `Approve?` prompt; Ctrl-C / EOF → `"n"` (fail closed)
instead of a traceback that loses the conversation.

### Step 8 — Viewer server bound to localhost
`python -m http.server` binds **all interfaces** by default → anyone on the
network could read the log (file contents, command output). Always use
`--bind 127.0.0.1`.

---

## 2b. README extensions

### Ext 2 — Tool limits (done first: everything else reads files)
- `truncate(text, limit=10_000)` keeps the first + last 5,000 chars with a
  `[... N chars cut ...]` marker. Ends are kept because headers and errors live there.
- `read_file(path, offset=1, limit=200)` pages by line, numbers each line
  (`n<TAB>text`), and ends with a footer that is **never truncated**:
  `[lines 1-200 of 5000. Call again with offset=201 for more]`.
  Docstring warns the numbers are not part of the file (matters for `edit_file`).
- `run_command` truncates stdout and stderr separately; exit code always kept.
- `generate_tool_schema` picked up the new optional params automatically from type hints.

**Answer to the README question — what limits cost:** finding one line in
5,000 took **16 paged reads and still failed**; with `grep` it took **2 calls**.
Limits only work if the agent also has a *search* tool to jump to the right place.

### Ext 1 — Cost estimates
- `PRICE_PER_M` = Together.ai gpt-oss-120B, $0.15 in / $0.60 out per 1M tokens
  (checked 2026-11-12). Stand-in: `beam-1.0` isn't sold there.
- `response.usage` gives input / output / **cached** tokens per request; the loop
  keeps running totals and logs a `usage` event. Terminal prints a session summary.
- Dashboard: header totals + cost, a `↳ request: …` line per request, a sidebar Cost box.

**What the numbers showed:** input tokens grow every request (699 → 1,159 over
6 requests) because the full history is resent. Input was ~94% of tokens.
Total cost grows faster than the number of rounds. ~90% of input was *cached*
by the server — providers with a cached-token discount would be much cheaper.

### Ext 3 — Safe command classification
- **Allowlist, not blocklist** (fails closed): `ls pwd cat head tail wc grep find
  diff sort uniq stat file echo`. `read_file` auto-approved; `edit_file` always asks.
- `shlex(punctuation_chars=True)` tokenizes like the shell, so `grep 'a|b' f`
  (quoted text) ≠ `grep a f | head` (real pipe).
- `| ; && ||` split commands — **every** part must be safe. Any `> < & ( )`,
  `$`, backtick or newline → ask.
- "Safe" commands that aren't: `find -delete/-exec`, `sort -o` (and `-ro`),
  `uniq in out` (writes `out`!).
- Viewer badges: *auto-approved* / *asked you*, header `(N auto · M asked)`.
- Result: magic-word search went from 16 approvals to **0 prompts**.

### Ext 3b — Secret redaction (`grep -r password .` problem)
The command is read-only, but its **output** leaves the machine (model, log,
viewer). A command check can't know file contents, so the fix inspects output.
- `redact()` runs once in `execute_tool_call` → covers every current and future tool.
- Masks PEM private keys, `secret-sounding-key = value` (keeps the key name),
  and known token formats (`sk-`, `ghp_`, `AKIA`, `xox…`).
- Live test on a fake `.env`: 3/3 secrets hidden, `DEBUG=true` untouched.
- Gaps: `db: hunter2` (no telltale name); false positives like
  `token = get_token()` make that line un-editable (fails safe). Real fix: no
  secrets where the agent runs.

### Test files
```bash
cd activities/day_2
uv run python test_tool_limits.py     # truncate, paging, cost math
uv run python test_safe_commands.py   # 51 classifier cases + 13 redaction cases
```

### Activity 02 preview: the `med-budget` skill
A skill in `.agents/skills/med-budget/` (Pi format: `SKILL.md` with `name` +
`description` frontmatter, `scripts/`, `references/`). It wraps the external
`med_calc` package (path from `MED_CALC_DIR`, never hard-coded) to give the
MED decomposition per state vs measured MEDs, with trust flags.
- **Test first, then build:** 10 pre-build checks found that `med.compute()` disagrees
  with `run_sequence` (-253.5 vs -316.1 keV), `run_sequence.MED_EXP` is missing
  6 measured states, `med.dat` is easy to misparse, and bad inputs aren't rejected.
  The wrapper avoids all four.
- The skill **copies no data** into this repo; it reads the vault at run time, read-only.
- `--skills` flag on `01_coding_agent.py` mimics Pi: name + description + path go
  into the system prompt; the model reads `SKILL.md` itself when the task matches.

**With vs without the skill, same question:**

| | with skill | without |
|---|---|---|
| tool calls | 4 | 20 |
| input tokens | ~12.5k | 62.9k |
| answer | correct table + all caveats | none |

### Two more safety fixes found by the no-skill run
- **`$VAR` bypassed the path check:** `cd "$MED_CALC_DIR"` passed the literal-text
  check, then the shell expanded it to a path outside the folder. Fix: `run_command` refuses
  any word containing `$` or a backtick.
- **Denial → the model tried workarounds** (~10 retries, ~40k tokens, twice). Fix: a denial
  ends the round (`denied_stop`), and the user speaks next. The same question then stopped at 1.6k tokens.
- **Process lesson:** I piped `y` approvals blindly and that let `env | sort` through.
  Redaction caught the API key, but blind approval defeats the approval prompt.

### Dashboard additions
Skills on/off + per-skill call counts, `skill` / `blocked` / `denied` badges,
the denial-stop card, and a **Compare questions** panel: one row per question
from `sessions.jsonl` (written at exit via `atexit`; previous logs kept in `logs/`),
with an input-token bar, cost, and replied / no reply.

---

## 3. How to run it

```bash
# Terminal 1 — viewer (localhost only!)
uv run python -m http.server 8000 --bind 127.0.0.1 -d activities/day_2
# open http://127.0.0.1:8000/viewer.html

# Terminal 2 — agent (run from the folder you want it confined to)
source alcf_env.sh
uv run python activities/day_2/01_coding_agent.py

# with skills advertised (needs MED_CALC_DIR for med-budget)
export MED_CALC_DIR=/path/to/med_calc
uv run python activities/day_2/01_coding_agent.py --skills
```

---

## 4. Tests run and what they showed

| Test | Result | Lesson |
|---|---|---|
| Count `.py` files | 1 command, correct answer | Basic loop works |
| Create + run `hello.py` | Model issued **2 calls in one round** | Parallel calls handled |
| Read missing file | Error returned as text → model ran `ls`, then tried **`find /`** | Errors become information; **prompts don't enforce safety** |
| Ran out of input at approval | `EOFError` crash | Led to the `approve()` fix |
| Edit hello → goodbye | read → edit → run → report (4 rounds) | Full look-act-verify loop |
| Magic word, `read_file` only | 16 paged reads, **not found** | Paging alone is a poor search |
| Magic word, commands allowed | `grep -v` → found in 2 calls | Give agents a search tool |
| Fib script, cost tracking | input 699 → 1,159 tokens/request | History resend dominates cost |
| Magic word, classifier on | 3 calls, **0 prompts** | Read-only auto-approval removes fatigue |
| Model's first command | `wc && head && echo && tail` was asked | Models chain with `&&` → allowed safe chains |
| Read fake `.env` | 3 secrets → `[REDACTED]` | Output-side check covers all tools |

---

## 5. Key lessons

1. **The model never executes anything.** It *requests*; your code runs and reports back.
2. **Docstrings are the model's API docs.** Write them for the model: when to use, limits, how to read failures.
3. **Return errors, don't raise them to the top.** A readable error lets the model self-correct.
4. **Safety lives in code, not the prompt.** The prompt said "current directory
   only" and the model still tried `find /`. Layers, weakest → strongest:
   system prompt → checks in tool code → human approval → OS sandbox/container.
5. **Fail closed.** Anything ambiguous at an approval gate means "no".
6. **Check defaults of tools you use** (e.g. `http.server` binding to all interfaces).
7. **Test with scratch directories**, not your repo, when an agent can write files.
8. **Every tool result is paid for again on every later request.** Limit outputs early.
9. **Limits need a search tool**, or the agent wanders.
10. **Allowlists fail closed; blocklists fail open.** "Read-only" ≠ harmless:
    ask both *can it change anything?* and *can its output leak anything?*
11. **Put cross-cutting checks in one choke point** (`execute_tool_call`), not in each tool.

---

## 6. Comprehension questions (with answers)

<details><summary>Why include stderr in <code>run_command</code>'s output?</summary>
The exit code says <i>that</i> it failed; stderr says <i>why</i>
(e.g. <code>ModuleNotFoundError</code>). The model needs the why to fix it.
</details>

<details><summary>What breaks if <code>response.output</code> is appended after the tool results?</summary>
The <code>function_call_output</code> items would reference <code>call_id</code>s with no
preceding <code>function_call</code> — the API rejects it or the model loses track of what it asked.
</details>

<details><summary>Why does <code>check_path</code> call <code>resolve()</code> instead of checking for a leading <code>/</code>?</summary>
<code>subdir/../../etc/passwd</code> doesn't start with <code>/</code> but escapes. Symlinks can too.
<code>resolve()</code> computes the real location first.
</details>

<details><summary>Why does Ctrl-C quit at <code>You:</code> but only deny at <code>Approve?</code>?</summary>
At <code>You:</code> there's no pending action — quitting is the natural intent. At
<code>Approve?</code> the safe interpretation of an interruption is "don't do it", and
the conversation is worth keeping.
</details>

<details><summary>Why did the model read <code>hello.py</code> before editing?</summary>
<code>edit_file</code> needs the <i>exact</i> <code>old_content</code>; a guess that doesn't
match raises <code>ValueError</code>. Reading first makes the edit reliable.
</details>

<details><summary>If <code>print(1)</code> appears twice, which one does <code>edit_file</code> change? How to target the second?</summary>
The first. To target the second, include surrounding context in <code>old_content</code>
so it's unique (the same pattern Claude Code's own edit tool uses).
</details>

<details><summary>Why is <code>read_file</code>'s footer added <i>after</i> <code>truncate()</code>?</summary>
So it is never cut. Without it the model doesn't know there is more, or which offset to ask for.
</details>

<details><summary>What would <code>grep -v filler</code> output if the file had 3,000 different kinds of lines?</summary>
Almost the whole file. <code>truncate()</code> would keep the first and last 5,000 chars and
cut the middle — the target line could be in the cut part. A positive search
(<code>grep -n magic</code>) is the better query.
</details>

<details><summary>To use DeepSeek's cached-input price, what would <code>cost_usd</code> need?</summary>
The cached token count (<code>usage.input_tokens_details.cached_tokens</code>, already logged)
as a separate argument: <code>(input − cached) × input_price + cached × cached_price + output × output_price</code>.
</details>

<details><summary>Is <code>grep -r password .</code> safe?</summary>
It changes nothing, but its output goes to a remote model and the log. That's a leak
risk, not a modification risk — handled by output redaction, not the classifier.
</details>

<details><summary>Why does <code>redact()</code> live in <code>execute_tool_call</code>, not inside each tool?</summary>
One choke point covers every tool, including ones added later (e.g. a web-fetch tool
that returns a page with an API key). Per-tool redaction is easy to forget.
</details>

---

## 7. Improve next time

**Known gaps (not fixed):**
- [ ] API error or Ctrl-C *during* `responses.create` crashes and loses the conversation → wrap in `try/except`, log it, let the user retry.
- [ ] `run_command` path check is bypassable → run the agent in a container (Docker/Podman with only the project mounted) for real isolation.
- [x] ~~Truncate long tool outputs~~ (Ext 2). Still open: summarize old turns for long sessions.
- [ ] `edit_file` doesn't reject ambiguous matches → optionally raise if `old_content` occurs more than once.
- [ ] `cost_usd` ignores cached-token discounts.
- [ ] Redaction misses secrets with no telltale key/format; false positives block edits of that line.
- [ ] Limits (10k chars / 200 lines) aren't tuned to the model's real context window.

**Nice-to-haves:**
- [ ] Approve tool calls from the browser (needs the agent to wait on the web page — e.g. a small HTTP endpoint or file-based handshake).
- [x] ~~Auto-approve read-only tools~~ (Ext 3).
- [ ] A dedicated `grep`/search tool instead of relying on `run_command`.
- [ ] Unit tests for `edit_file` / `check_path`.

**From the skill work:**
- [ ] `med-budget` v2: `--inverse` (C2S needed to match a measured MED) and `--band` (r0 / quenching range from `systems.yaml`).
- [ ] Vault: fix or retire `med.compute()` (no E_Cr screening); drop `run_sequence.MED_EXP` in favour of `systems.yaml`.
- [ ] Vault: per-value sources (and later uncertainties) in `systems.yaml`.
- [ ] Classifier: allow `2>/dev/null`; consider auto-approving `uv run python .agents/skills/*/scripts/*` (trusted, reviewed code).
- [ ] The README asks for the skill to be tried in Pi itself (not installed yet).

**Still to do from the README:** task (2) — find an arXiv paper, produce multiple
reviews, then a unified score. Good end-to-end test of all the extensions.

**Process tips for next time:**
- Write the tool docstrings first — they force you to define the contract.
- Build the loop with one tool, test it end-to-end, then add tools.
- Try to break it on purpose (missing files, denials, `..` paths) before trusting it.
