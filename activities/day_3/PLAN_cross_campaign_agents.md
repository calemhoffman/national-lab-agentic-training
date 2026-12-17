# Plan: cross-campaign XRB agents

Goal: answer questions that span all Improv XRB campaigns, for example:

- "Which rate changes cause integration errors, and do the same rates move peak flux in the other campaigns?"
- "Is 59Cu(p,g) still a top-10 sensitivity for recurrence time when nuclear flows are turned off?"
- "Do any rate pairs in corr2 have a bigger effect together than the larger of the two alone in fullscan?"

We get there in three steps. Each step must pass the same evaluation before the next one starts.

| Step | What | Builds on |
|---|---|---|
| 1 | Aggregate tools on the existing single agent | `my_agent_langchain.py` |
| 2 | Coordinator with one worker agent per campaign | `3_coordinator.py` |
| 3 | Shared findings blackboard among the workers | `2_blackboard.py` |
| 4 | Coordinator as a web-app backend | `web_app.py` |

## What the data looks like (measured 2026-12-10)

| Campaign | Runs | Rate changes per run | Scale factors | Baseline runs | Non-ok |
|---|---|---|---|---|---|
| `fullscan_improv` | 61,694 | 1 (1,712 rates × 36 factors) | 0.01 to 100 | 62 | 2 `integration_error` |
| `corr2subscan_improv` | 32,541 | 2 | 0.01, 0.1, 0.5, 2, 10, 100 | 33 | 0 |
| `corr3subscan_flows` | 134,779 | 3 | 0.01, 0.1, 10, 100 | 135 | 0 |
| `corr3subscan_noflow` | 735,456 | 3 | 0.01, 0.1, 10, 100 | 736 | 6 `integration_error` |

About 965,000 runs in total. Notes:

- **Baseline runs** have an empty `inputs.rate_changes`. Every sensitivity is measured against them.
- **Features** (`features.*`) include `peak_flux_1e9_erg_cm2_s`, `recurrence_time_h`, `T_peak_GK`, `Q_nuc_MeV_per_u`, `rise_time_s`, `duration_s`, `fluence_1e6_erg_cm2`, `mean_A_ashes` and others.
- **A full pass over every row takes about 12 seconds**, because of the gzip and JSON parsing. Tools can't re-scan the files on every call, so the data is loaded once and kept in memory.
- **The current limit:** `query_runs` returns at most 25 rows, so the agent sees a sample, never a whole campaign.

## Step 1: aggregate tools (single agent)

**Principle:** the LLM never counts or does arithmetic over rows. Python computes the statistics, and the LLM interprets them and chooses what to ask next.

### 1a. Load each campaign into memory: `CampaignData`

- Read each campaign's manifest **once**, into NumPy arrays:
  - an `features` array (runs × features);
  - a `status` array;
  - a `rates` list holding `(rate, scale)` pairs per run, with rate names converted to integer IDs.
- Size: about 115 MB for the largest campaign. That's fine.
- Load at agent startup, all four campaigns in parallel.
- `NucAstroManifest` stays as it is. `query_runs` remains the tool for looking at individual runs.

### 1b. New tools

Each tool takes a `campaign` argument, so the single agent can already answer cross-campaign questions by calling a tool once per campaign.

| Tool | Returns |
|---|---|
| `campaign_overview(campaign)` | Row count, status counts, the experiment design (rates per run, scale factors) and the baseline median of each feature |
| `rate_sensitivity(campaign, feature, scale=None, top_k=10)` | Rates ranked by median relative change of `feature` from the baseline, with the run count and the largest single change for each |
| `rate_effect(campaign, rate, feature)` | The change in `feature` at each scale factor for one rate, i.e. its dose-response curve |
| `failures(campaign)` | Every non-ok run with its rates and error message, plus the rates shared by all failures |

- Outputs are small JSON documents of a few kilobytes, never raw row dumps.
- A missing feature, rate or campaign returns an error that lists the valid names, so the agent can correct itself.

### 1c. Check it with known answers

- **Assert-based self-check (`python my_agent_tools_check.py`):**
  - row counts match the table above;
  - the `integration_error` counts are 6 and 2;
  - `failures('corr3subscan_noflow')` reports the shared rate `59Cu(p,a)56Nix100`;
  - for one hand-picked rate, `rate_effect` matches a value computed independently.
- **Evaluation set (`eval_cross_campaign.json`):** 5 to 8 cross-campaign questions, each with an answer computed directly from the data. Each step reports **accuracy, response time and token use** on this set. A step that is no more accurate than the single agent has to justify its extra cost.

**Done when:** the self-check passes, and the single agent answers at least 80% of the evaluation set correctly.

### Step 1 results (2026-12-10, `nemotron-3-ultra`) ✅

| Run | Score | Tokens | Wall time |
|---|---|---|---|
| 1 | 5/6 | 68k | 123 s |
| 2 | 5/6 | 229k | 370 s |

- **Files:**
  - `xrb_data.py` holds the in-memory data and the queries.
  - `my_agent_tools_check.py` is the self-check. It passes, including a check against the raw JSON over 252 runs.
  - `eval_cross_campaign.json` and `eval_cross_campaign.py` are the evaluation set and its runner.
- **Facts the data revealed:**
  - The baseline is identical in all four campaigns (peak flux 74.1148).
  - `recurrence_time_h` and `T_start_K` are constant (model inputs). The default features are now peak flux, rise time, duration and `mean_A_ashes`.
  - 59Cu(p,a)×100 fails only in `noflow` (6 of 13,120 runs). It never fails in `flows` (3,135 runs), `corr2` (252) or `fullscan` (1).
- **The miss, the same in both runs (`failure_driver`):**
  - The agent gets the conclusion right but skips the `noflow` count and merges the other campaigns into one total instead of reporting each.
  - In run 2 it fell back to `query_runs` sampling: 104k tokens for that one question.
  - This is the case Step 2 should fix, because each worker reports its own campaign.
- **Load cost:** 17 s and about 0.9 GB peak memory for all campaigns. That's more than the 200 MB estimated below, because of the run_id strings.

## Step 2: coordinator and campaign workers (`my_coordinator.py`)

```
User ──► CoordinatorAgent  (plans, splits the question, combines the answers)
            │ ask_campaign(campaign, q) / ask_all(q)   ── asyncio.gather over Handles
   ┌────────┼─────────────┬──────────────┐
 Worker   Worker        Worker         Worker
 fullscan corr2         corr3 flows    corr3 noflow
 (each owns its CampaignData and the Step 1 tools, fixed to its own campaign)
```

- **`CampaignAgent(campaign)`:** an Academy `Agent` with a LangChain graph, like `NucAstroLangChainAgent`.
  - It has one action, `ask(question) -> str`.
  - Its prompt tells it to answer only about its own campaign and to cite run_ids and values.
- **`CoordinatorAgent(workers: list[Handle[CampaignAgent]])`:** the same structure as `CoordinatorAgent` in `3_coordinator.py`.
  - Tools: `list_campaigns()`, `ask_campaign(campaign, question)` and `ask_all(question)`. `ask_all` runs all four workers in parallel.
  - It combines the answers and must state which campaign each claim comes from.
- **Launch:** the `Manager` starts the 4 workers, then starts the coordinator with their handles, as `main()` does in `3_coordinator.py`.
- **Models:** start with `nemotron-3-ultra` everywhere. Then try a faster model such as `openai/gpt-oss-120b` for the workers and compare on the evaluation set.

**Done when:** accuracy on the evaluation set is at least the Step 1 result. Response time and token cost are reported next to the Step 1 numbers.

### Step 2 results (2026-12-10, `nemotron-3-ultra` for the coordinator and workers) ✅

| | Step 1: single agent (2 runs) | Step 2: coordinator + 4 workers (4 runs) |
|---|---|---|
| Score | 5/6, 5/6 | **6/6, 6/6, 6/6, 5/6** (see notes) |
| Tokens | 68k, 229k | 113k, 113k, 143k, 106k |
| Wall time | 123 s, 370 s | 144 s, 141 s, 163 s, 144 s |
| `failure_driver` | failed 2/2 | passed 3/4 |

- **Run 4's miss:** the coordinator phrased its `ask_all` sub-question as "*for runs with integration_error status*, how many contain 59Cu(p,a)×100?" instead of "how many runs contain it, and how many of those failed?" The workers answered the narrower question correctly, so the totals never appeared. This is a **question-splitting error by the coordinator**, a different weakness from Step 1's skipped campaign. It was diagnosed from the nested trace.
- A one-question spot check of `flows_vs_noflow_peak_flux` also failed once, out of 7 attempts in total. Its answer wasn't captured.

- **How it fixed the miss:** the coordinator calls `ask_campaign(noflow)` to find the shared rate, then sends **one self-contained follow-up question to every worker** with `ask_all`. Each worker must report its own counts, so no campaign gets skipped or merged.
- **Cost:** on average it's similar to Step 1, but **more predictable**: 106k to 143k tokens across 4 runs (±15%), against a 3× spread for the single agent. The workers have small, fixed tools and no `query_runs` to fall back on, so the expensive raw-row sampling never happens.
- **Grading note:** run 2 was first scored 5/6. The answer was correct but wrote `29S(p,g)³⁰Cl` with superscript digits. The grader now applies Unicode NFKC normalisation; it was tested to pass that answer and still fail a wrong reaction.
- **Tracing across agents:** Academy messages don't carry OpenTelemetry context. So the coordinator now sends the W3C `traceparent` of its running tool span along with `CampaignAgent.ask(question, trace_context)`, and the worker attaches it.
  - Each question is now **one Phoenix trace**, with the 4 worker runs nested under `ask_all`. Verified: 55 spans, 1 trace ID.
  - OpenInference deliberately never makes its spans the current context, so the coordinator gets the tool span with `openinference.instrumentation.langchain.get_current_span()`.
  - With tracing off, the header is empty and nothing changes. Verified.
- **Files:** `my_coordinator.py` (`CampaignAgent`, `CoordinatorAgent`, `launch_coordinator`) and `eval_cross_campaign.py --agent coordinator`.

## Step 3: findings blackboard

Workers share findings so that a pattern found in one campaign gets checked in the others. For example, `noflow` reports "every failure contains 59Cu(p,a)×100". The `fullscan` worker then checks its own failures and confirms or rejects the claim.

- **Mechanism:** the same as `2_blackboard.py`. Each worker gets peer handles, a `receive_finding` action and `post_finding` / `read_board` tools, and `asyncio.gather` broadcasts to the peers.
- **One change from `2_blackboard.py`:** there, the board keeps **one insight per agent**, and a new insight overwrites the old one. Here it must keep **a list of findings**, each with a structure like:

  `{id, campaign, claim, evidence: [run_ids or tool+args], status: proposed|confirmed|refuted, checked_by: [campaigns]}`

- **Rules, set in the worker prompt:**
  - Every finding cites evidence from tool output.
  - Workers read the board before answering.
  - A worker confirms or refutes a finding only with its own tool call.
- **The coordinator reports only findings marked `confirmed` in at least one *other* campaign, or says plainly that a finding hasn't been checked.**

**Done when:** at least one evaluation question that needs cross-checking (for example the failures question) is answered with evidence from both campaigns, and the blackboard log shows the propose-then-confirm sequence.

## Step 4: web app

- Add `'coordinator'` to `BACKENDS` in `web_app.py`.
- The coordinator exposes the same `ready()` and `ask(question, thread_id)` actions, so the UI needs no changes.
- Optional: show the blackboard as a side panel, via a `GET /api/board` endpoint.

### Step 4 results (2026-12-14, `nemotron-3-ultra`) ✅

Done ahead of Step 3; the blackboard side panel waits for Step 3.

- **Not a `BACKENDS` entry:** the coordinator needs its 4 workers launched first, so `lifespan` calls `launch_coordinator()` for `--backend coordinator`, and the other backends launch as before.
- **Run:** `OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317 python web_app.py --backend coordinator`.
- **Startup:** about 20 s, while the workers load their data.
- **Check:** "How many failed runs does each campaign have?" was answered with a per-campaign table (noflow 6, fullscan 2, the others 0) in 6 s.
- **Tracing:** that question was one Phoenix trace of 35 spans, with the 4 worker runs nested under `ask_all`.

## Open decisions

1. **In-memory NumPy vs. DuckDB.** NumPy needs no new dependency, but group-by queries have to be written by hand. DuckDB reads `.jsonl.gz` directly and lets the tools use SQL, at the cost of one new dependency. *Leaning toward NumPy; revisit if the tools get complicated.*
2. **Baseline definition.** Use the median over each campaign's baseline runs, and first check that they really are identical.
3. **Which features matter most.** Proposed default for rankings: `peak_flux`, `recurrence_time_h`, `T_peak_GK` and `Q_nuc_MeV_per_u`.
4. **Flows vs. noflow.** Should the coordinator compare these two campaigns directly as a pair (same rate triples, flows on and off)? If so, add a `compare_campaigns` tool for it in Step 2.

## Risks

- **LLM arithmetic.** The tools do the arithmetic, and the evaluation questions check the numbers in the answers.
- **Startup time and memory.** All campaigns take about 12 seconds and about 200 MB to load. Acceptable, but the workers should load in parallel.
- **Token cost.** `ask_all`, then blackboard rounds, means many LLM calls per question. Record the token count for each evaluation run.
- **MAG token expiry.** PATs are short-lived: on a 401, generate a new one, update `AMSC_TOKEN` and restart (see `mag_inference.py`).
