# Plan: a policy harness for removing reaction-rate uncertainty

**Goal:** find the **minimum number of measurements** that bring the reaction-rate contribution to the uncertainty of the GS1826 burst fit down to a negligible level, ε.

Two related outputs:
- **To start:** a fixed, ordered list of rate measurements, plus the simulations needed to justify it.
- **Later:** a full policy. It decides each next step after seeing the result of the last one.

This plan builds on `PLAN_cross_campaign_agents.md`, which built agents that answer questions about the campaigns. This one is a separate, longer project: agents that plan.

## The problem

### Why the greedy approach isn't enough

The objective is **not** "which next measurement reduces the uncertainty the most?" (greedy). It is "which shortest sequence of measurements reaches ε?". The two differ because:

- **Some measurements enable others.** Measuring rate A can reduce little uncertainty on its own. But if A sits at a branch point, measuring it can make many later rates irrelevant. Greedy search never picks A early.
- **Rates interact.** In the corr2 and corr3 scans, rates can amplify or cancel each other. Two rates can each look minor alone and dominate together, or the reverse.
- **Results change the plan.** The physics is nonlinear, so a measurement that moves a rate's central value can change which rates matter afterwards. The real answer is therefore a policy ("do A; if the result is X, do B, otherwise C"), not a fixed list.

### Terms

| Term | Meaning |
|---|---|
| **Action** | A measurement of one rate, which shrinks that rate's uncertainty. **Only measurements count toward the minimum.** |
| **Simulation** | One-zone (cheap, about 965k runs already exist) or MESA (hours per run, a few hundred in total). Simulations are the budget spent *finding* the plan; they don't count as actions. |
| **State** | What is known now: each rate's current uncertainty, sensitivity results, findings with evidence, open hypotheses, and the remaining budget. |
| **Residual** | The rate-driven uncertainty that remains in the GS1826 fit parameters. Done when residual ≤ ε. |
| **Episode** | One complete planning run, from the starting state to residual ≤ ε or the budget running out. |
| **Policy** | Anything that maps a state to the next action. |

How exactly to define ε, the fit parameters and the starting rate uncertainties is still open (see the end). The design below doesn't depend on those choices.

## Design

### 1. One slot for the policy

Every planner implements the same interface:

```
next_action(state) -> action        # full policy
plan(state) -> [action, ...]        # fixed list: the first stages only use this
```

| Policy | Role |
|---|---|
| Greedy | Baseline: the simplest approach. |
| Look-ahead (beam search, branch and bound) | Best known answer where exhaustive search is too slow. |
| Exhaustive search | The true optimum; only feasible for short plans over 42 rates (about 850k sets of 5 rates). |
| A general model in the harness | A model that hasn't been fine-tuned, using tools and memory. |
| A fine-tuned open model | The same harness, with a model trained on recorded episodes. |

The same evaluator scores all of them. So whether the harness or fine-tuning adds anything is a measurement, not an opinion.

### 2. The environment

The environment answers one question: "take these actions; what is the residual now?"

- **42-rate environment:** built from the one-zone corr3 campaigns (`xrb_data.CampaignData`). These campaigns include interactions between rates, so greedy search and the optimum can genuinely differ.
- **Variations:** many problem instances, with different starting uncertainties, rate subsets and values of ε. They give a policy something to generalize across, and fine-tuning something to train on, rather than one answer to memorize.
- **MESA environment (later):** a surrogate (a statistical model trained on the MESA runs) predicts the residual. A limited number of real MESA runs check the key claims, because a trained policy will exploit errors in a surrogate if it can.

The residual is computed by **code, not by a model.** This is the same rule as in `PLAN_cross_campaign_agents.md`.

### 3. The harness: saved state and agents

```
                    Planner (the policy)
          reads the state, proposes actions, asks for evidence
                            │
     ┌──────────────┬───────┴──────┬──────────────────┐
 Campaign        Flow analyst   Simulation        Surrogate
 analysts        (structure of  manager           builder
 (my_coordinator) the network)  (runs one-zone
                                 and MESA)
                            │
               Shared saved state (SQLite)
     rates · uncertainties · findings with evidence · hypotheses · plan · budget
```

- **Shared saved state:** kept on disk, so a run survives restarts and the 48-hour ALCF token expiry. It grows out of the Step 3 findings board in the other plan.
- **Agents start as needed:** Academy can start agents while a run is in progress. The planner starts a specialist, such as an analyst for one reaction, when it needs one.
- **Calculation tools are ordinary code:** sensitivity, residual, the surrogate and the search baselines. The agents choose what to calculate and interpret the results.
- **The flow analyst carries the "understanding":** reaction-flow data shows the network's structure (branch points, waiting points, rates that gate flow to many others). That's where the candidates for enabling measurements come from. Each such claim is a hypothesis that simulations check.
- **Human checkpoints:** before spending MESA runs, and before finalizing a list of measurements.

### 4. Every episode is recorded

Each episode stores its (state, action, outcome) sequence and the planner's reasoning. That record is the harness's **memory** (past episodes it can look up) and the **training data** for fine-tuning. The Phoenix tracing already captures the agent side.

## Stages

Each stage has a "done when" check, and the next stage starts only once it passes.

| Stage | What | Done when |
|---|---|---|
| 1 | 42-rate environment and the search baselines | Exhaustive and look-ahead search run; the gap between greedy and the best answer is reported across the variations. |
| 2 | Harness with a general model producing a fixed list | Plan length is compared with the baselines on the same variations, and enabling steps are identified when the model finds them. |
| 3 | Recording episodes | Every run from stages 1 and 2 produces a complete record that can be replayed. |
| 4 | Fine-tuning an open model | First on the optimal plans from stage 1, then by reinforcement learning (reward: reaching ε in fewer actions). It beats the stage 2 model on variations it wasn't trained on. |
| 5 | Full policy | Measurement results are revealed one step at a time. The expected number of actions is compared with the fixed-list plans. |
| 6 | Moving to MESA | One-zone results and flows cut 1000+ rates down to the candidates. Real MESA runs check the plan's key claims, within a budget of a few hundred runs. |

**Decision point after stage 1:** if greedy search already matches the optimum on most variations, the 42-rate problem can't tell planners apart. In that case, make the variations harder (more interaction between rates, a tighter ε) before building stage 2.

**Pilot result (2026-12-17):** greedy does match the optimum on most variations when it sees all the data, so the benchmark limits simulation lookups instead. See [FINDINGS.md](tasks/rate_planning/FINDINGS.md) and the benchmark [plan.md](tasks/rate_planning/plan.md).

**Stages 1 to 3 pay off even without fine-tuning.** They also show whether fine-tuning is needed at all.

## How success is measured

- **Primary:** the number of actions to reach ε, relative to the best known plan (exhaustive or look-ahead).
- **Generalization:** the same measure on variations a model wasn't trained or tuned on.
- **Cost:** model tokens and simulations used per episode.
- **Checking the reasoning:** for each enabling step the planner proposes, did the environment confirm that it reduces the number of later actions?

## What we reuse

- `xrb_data.py`: campaign data held in memory, sensitivity and rate-effect tools.
- `my_coordinator.py`: campaign analysts, and a coordinator that fans questions out to them.
- Academy (`Manager`, handles): starting agents and messaging between them.
- `tracing.py` and Phoenix: tracing across agents, the starting point for episode records.
- `run_on_polaris.py`: the pattern for submitting simulations from the harness.
- The open models on ALCF, and Polaris or Aurora for fine-tuning.

## Open decisions

1. **ε and the fit parameters:** which GS1826 fit parameters, and "negligible" relative to what (for example, a fraction of the observational uncertainty).
2. **Starting rate uncertainties:** where each rate's starting uncertainty comes from (for example, a rate library or an evaluation).
3. **What a measurement achieves:** how much does a measurement shrink a rate's uncertainty? A fixed factor, or a value set per rate?
4. **Measurement costs:** a table supplied by a human (rate → facility, rough effort), or estimates the agent proposes for you to check. Start with the human table.
5. **How the residual is calculated:** linear propagation from sensitivities (fast, but misses interactions) or sampling with the surrogate (slower, includes interactions).

## Risks

- **A plausible but wrong mechanism:** a model can give a convincing explanation of the physics that is wrong. Every claim needs evidence from the environment or simulations.
- **Exploiting the surrogate:** a policy trained against a surrogate may find plans that only work on the surrogate. Check with real MESA runs.
- **Results that don't transfer:** what is learned on 42 one-zone rates may not carry over to 1000+ MESA rates. Training on many variations reduces the risk; stage 6 measures it.
- **A benchmark that can't tell planners apart:** greedy search may already be optimal on 42 rates. See the decision point after stage 1.
- **Long runs:** token expiry, restarts and cost. Saved state and budgets are part of the design from stage 2.
