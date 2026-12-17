# AmSC Model Access Gateway (MAG) cheat sheet

```
AMSC_TOKEN ──► https://mag.genesis.americansciencecloud.org
                 ├── /v1/chat/completions   OpenAI SDK, LangChain   base URL = host + /v1
                 ├── /v1/embeddings         OpenAI SDK, LangChain   base URL = host + /v1
                 ├── /v1/messages           Anthropic SDK, Claude   base URL = host only
                 └── /v1/models             live model list
```

The `/v1` difference is the easiest thing to get wrong: OpenAI-style clients need it, Anthropic-style clients add it themselves.

## Daily use

Once a computer is set up (section 1):

```bash
bash -l                                       # only if your terminal opens in zsh
cd ~/path/to/project
with-mag python3.11 app.py                    # run any script against MAG
with-mag uv run python app.py                 # same, for a uv project
mag chat --model gemini-4-hydrogen:low --message "Your question"    # no code needed
claude-amsc                                   # Claude Code on MAG
```

## 1. Set up a computer

1. Get a token (PAT) at https://my.amsc.energy.gov/dashboard → project → Personal Access Tokens. It is shown once and is short-lived. You need an approved project with a MAG allocation.

2. Download the skill that provides `mag` and `claude-amsc`:

   ```bash
   mkdir -p ~/Documents/GitHub ~/.claude/skills
   git clone https://github.com/AI-ModCon/genesis-skills.git ~/Documents/GitHub/genesis-skills
   ```

3. Add your token to `~/.bash_profile` as `export AMSC_TOKEN=<your token>`, then add this block below it. If you use zsh, put both in `~/.zshrc` instead.

```bash
# with-mag <command>: run one command against MAG; the current shell is left unchanged
with-mag() {
  if [ -z "${AMSC_TOKEN:-}" ]; then echo "with-mag: AMSC_TOKEN is not set" >&2; return 1; fi
  (
    unset ANTHROPIC_API_KEY  # otherwise the Anthropic SDK uses that key instead of the MAG token
    export OPENAI_BASE_URL=https://mag.genesis.americansciencecloud.org/v1
    export ANTHROPIC_BASE_URL=https://mag.genesis.americansciencecloud.org
    export OPENAI_API_KEY="$AMSC_TOKEN" ANTHROPIC_AUTH_TOKEN="$AMSC_TOKEN"
    export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1
    "$@"
  )
}
MAG_SKILL=~/Documents/GitHub/genesis-skills/skills/amsc-skills/amsc-mag   # change if cloned elsewhere
alias mag="python3.11 $MAG_SKILL/scripts/mag.py"                          # any Python 3.10 or newer works
source $MAG_SKILL/references/claude-amsc.sh                               # claude-amsc = Claude Code on MAG
```

4. Keep the token private to your account: `chmod 600 ~/.bash_profile`. Do not copy that file between computers or commit it.

5. Optional, for Claude Code: link the skill so it can set up MAG in any project. Type `/amsc-mag` in a new session to use it.

   ```bash
   ln -s ~/Documents/GitHub/genesis-skills/skills/amsc-skills/amsc-mag ~/.claude/skills/amsc-mag
   ```

6. Check it in a new shell (`bash -l`):

   ```bash
   mag list-models
   mag chat --model gemini-4-hydrogen:low --message "Say hi"
   ```

When the token expires, replace it everywhere you set it, then open a new shell.

## 2. Existing project: no URL or key changes

Run it through `with-mag` and change only the model name. This works if the code does not hardcode a URL or key. For example, this is a complete LangChain setup under `with-mag`:

```python
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gemini-4-carbon", timeout=600)
```

## 3. New project: copy one

These set the URL and key themselves, so they run with or without `with-mag`. `AMSC_TOKEN` must be set.

OpenAI SDK (`pip install openai`)

```python
import os
from openai import OpenAI

client = OpenAI(base_url="https://mag.genesis.americansciencecloud.org/v1",
                api_key=os.environ["AMSC_TOKEN"], timeout=600)
r = client.chat.completions.create(model="gemini-4-carbon",
                                   messages=[{"role": "user", "content": "Say hi"}])
print(r.choices[0].message.content)
```

LangChain (`pip install langchain-openai`)

```python
import os
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gemini-4-carbon", timeout=600,
                 base_url="https://mag.genesis.americansciencecloud.org/v1",
                 api_key=os.environ["AMSC_TOKEN"])
print(llm.invoke("Say hi").content)
```

Anthropic SDK (`pip install anthropic`)

```python
import os
from anthropic import Anthropic

client = Anthropic(base_url="https://mag.genesis.americansciencecloud.org",
                   auth_token=os.environ["AMSC_TOKEN"], timeout=600)
r = client.messages.create(model="claude-sonnet-5-5@google", max_tokens=2000,
                           messages=[{"role": "user", "content": "Say hi"}])
print(next(b.text for b in r.content if b.type == "text"))  # a thinking block can come first
```

Claude Agent SDK: run the script through `with-mag`, and pass `setting_sources=[]` in `ClaudeAgentOptions` to keep your own Claude Code settings and plugins out of the agent.

Working examples in this repo: [mag_inference.py](activities/day_3/mag_inference.py) (shared settings), [my_agent_langchain.py](activities/day_3/my_agent_langchain.py) and [my_agent.py](activities/day_3/my_agent.py).

## 4. Model names

`<model>[:<modifier>]...[@<provider>]`, for example `gpt-6.1-sol:high:flex@openai`

Being listed does not mean your project can use a model. Allocations are per provider, so a project with only a Google allocation can use `@google` models and gets a 403 for `@amazon` or `@openai`. Claude models are served by several providers, so name one: `claude-sonnet-5-5@google`, not `claude-sonnet`.

The full list has well over a thousand entries, mostly variants of the same models. To shorten it:

```bash
mag list-models | grep '^gemini-4' | grep -v @
mag list-models | grep embed
```

| Part | Values |
|---|---|
| Used in Day 3 | `gemini-4-carbon` (main), `gemini-4-hydrogen:low` (cheap workers) |
| Claude, on a Google allocation | `claude-opus-5-5@google`, `claude-sonnet-5-5@google`, `claude-haiku-5-5@google` |
| Aliases | `gemini-flash`, `gemini-pro` and similar; the version behind them can change |
| Effort | `none` `minimal` `low` `medium` `high` `xhigh` `max` |
| Half price, queued | `flex` (some models only; can return 429) |
| Provider | `@openai` `@amazon` `@google` `@microsoft` |

For reproducible results, use a versioned name plus `:nocompress` and `@provider`.

## 5. When it fails

| Symptom | Likely cause and fix |
|---|---|
| `with-mag: command not found` | The setup block is not in this shell: run `bash -l`, or add the block to `~/.zshrc` |
| `AMSC_TOKEN is not set` | Only bash login shells read `~/.bash_profile`; zsh, cron jobs and some IDEs do not |
| `Missing credentials` from the OpenAI SDK or LangChain | The script was run without `with-mag` |
| 401 | Token expired or invalid: generate a new one |
| 404 | Wrong base URL (see the `/v1` note), or an `anthropic/` model prefix |
| 400 `amsc_invalid_model_modifier` | That model does not accept that modifier |
| 400 `amsc_provider_unresolved` | Several providers serve that model: add `@google`, `@amazon`, etc. |
| 403 `amsc_provider_alloc_required` | Your project has no allocation with that provider; the message lists the ones it has |
| `permission_error`, "would bill zero" | Seen with `claude-sonnet@google`: use the versioned name, `claude-sonnet-5-5@google` |
| 429 | Over 120 requests/min or 5 in parallel, budget used up, or provider busy: read the response body |
| Empty reply | Reasoning used up the output limit: allow at least 2000 tokens |
| Timeout | Raise it to 600 s |

Never commit the token. Spend and model prices: https://mag.genesis.americansciencecloud.org/dashboard/

Docs: https://docs.amsc.energy.gov/mag-get-started

Model names and limits change; last checked 2026-12-17.
