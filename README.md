<h1 align="center">OpenRSE</h1>
<p align="center"><strong>An open framework for building and comparing Recommender Systems Engineer Agents</strong></p>

<p align="center">
  <strong>English</strong> · <a href="README_zh.md">简体中文</a>
</p>
<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#workbench">Web UI</a> ·
  <a href="#framework">Framework</a> ·
  <a href="#change-a-method">Swap a method</a> ·
  <a href="#six-tasks">Tasks &amp; results</a> ·
  <a href="#paper-examples">Paper examples</a> ·
  <a href="#repository-map">Repository map</a>
</p>

Give OpenRSE a recommendation task, a baseline and a metric. An **RSE-Agent** proposes a change, edits the recommender, runs the experiment and uses the evidence to plan its next round.

![OpenRSE turns a recommendation task into a research plan, an evaluated code change and experience for the next round.](assets/readme/overview.png)

**13 steps · 28 built-in research methods · 6 [AutoRSE](https://github.com/Ray-Tiann/AutoRSE) tasks · 8 [paper adaptations](#paper-examples)**

[Six benchmarks](#public-validation-results) compare one research strategy across recommenders. [Eight adaptations](#paper-examples) compare different strategies on HSTU, each reusing 7–11 of the 13 steps.

## Quickstart

### Preview without a GPU or API key

Use Python 3.10+ and Git. After cloning, run all commands from the repository root.

```sh
git clone https://github.com/openrse/OpenRSE.git
cd OpenRSE
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` in Bash or `.\.venv\Scripts\Activate.ps1` in PowerShell.

```sh
python -m pip install -e .
openrse run --plan
openrse run hstu --plan
```

The first preview prints the six-task method matrix. The second shows HSTU's resolved steps, backends and budget. Neither starts training, downloads task data or calls a model.

### Run a real experiment

You need Bash, a CUDA-enabled PyTorch environment and an OpenAI-compatible Chat Completions endpoint with native tool calling. Install the agent dependencies in the active environment.

```sh
python -m pip install -e ".[agent]"
```

Choose your platform below. Replace the interpreter path and `https://provider.example/v1` with your own values. Use only a key issued for that endpoint. The templates use `openai/deepseek-v4.1-flash`. Set `model.model_name` in the task YAML if your provider uses a different ID.

<details>
<summary><strong>Linux / WSL2 · Bash</strong></summary>

Point to the Python environment with CUDA PyTorch. Use the same interpreter for both installs if it already has CUDA support.

```bash
export OPENRSE_TASK_PYTHON=/path/to/cuda-env/bin/python
"$OPENRSE_TASK_PYTHON" -m pip install ".[tasks]"
export OPENRSE_API_BASE=https://provider.example/v1
read -rsp 'API key: ' OPENRSE_API_KEY && echo
export OPENRSE_API_KEY
```

RankMixer and OneTrans require Linux with NCCL. In WSL2, use Linux paths and a Linux Python environment.

</details>

<details>
<summary><strong>Windows · PowerShell and Git Bash</strong></summary>

Use a short checkout path such as `D:\OpenRSE`. Adjust the Git Bash path if needed. `configure-api` reads the key privately and saves it with Windows DPAPI for the current user.

```powershell
$env:OPENRSE_TASK_PYTHON = 'D:\path\to\cuda-env\python.exe'
& $env:OPENRSE_TASK_PYTHON -m pip install ".[tasks]"
openrse configure-api --api-base https://provider.example/v1 --bash 'C:\Program Files\Git\bin\bash.exe'
```

TIGER, HSTU, WuKong and IntSR run locally. For RankMixer and OneTrans, start a Linux Docker engine with NVIDIA GPU support. Build the image once before running either task.

```powershell
docker build -t openrse-research:cu128 docker/research
```

</details>

**Check costs before launching.** `check-api` sends a model request. `run` uses GPU time and may incur API charges. When pricing is unavailable the ledger records unknown cost. Check the resolved `budget` in `--plan`. The [defaults](src/openrse/contracts.py) allow 2,000 calls overall and 1,000 per round. TIGER caps the total at 1,000. Local agent commands run with your user permissions.

```sh
openrse check-api --config configs/tasks/hstu_beauty.yaml
openrse run hstu
```

The first run fetches [pinned code and public data](THIRD_PARTY.md), prepares HSTU on Amazon Beauty, measures the baseline and runs two research rounds. Later runs can reuse prepared assets. Each run gets its own directory under `runs/`. To use another training environment, pass `--task-python` or set `OPENRSE_TASK_PYTHON`. Otherwise OpenRSE looks for `.venv-gpu` before using the current Python.

## Workbench

```sh
openrse ui --port 8517
```

Open [127.0.0.1:8517](http://127.0.0.1:8517) on the same machine. The prebuilt workbench supports English and Chinese, light and dark themes, and resizable side panels. No Node.js installation is needed to use it.

1. **Start a study.** Select **New Run**, choose a task and goal, then open **Methods** to configure individual steps. Set **Budget & model** and click **Preflight** to check the configuration. **Launch run** starts the experiment.
2. **Trace a result.** Click a point on the validation curve to open that round. Select a step to inspect its output, input, events and files. **Show probes** reveals short trials when available. Only the baseline and formal trials count toward the best score.
3. **Compare runs.** Select **Compare** and choose two runs. The workbench overlays their curves only when the evaluation protocol, metric and optimization direction match.

[![The workbench showing the IntSR run list, all 13 steps, the validation curve and the result inspector.](assets/readme/workbench.png)](assets/readme/workbench.png)

This screenshot shows a separate IntSR run. Open Step 10 to see the score change and the evidence for the hypothesis side by side.

[View setup, check scripts and run comparison](assets/readme/workbench-tour.png) · [Light preview](assets/readme/workbench-en-light.png) · [Dark preview](assets/readme/workbench-en-dark.png)

## Framework

Each step has a typed input and output. A research method decides what to try. A [task adapter](src/openrse/tasks/base.py) defines the editable files, training commands, validation split and scoring protocol.

![Thirteen steps from scope resolution through capability updates, grouped into Proposal, Execution and Self-Evolution.](assets/readme/workflow.png)

| Phase | Steps | Methods | Decisions and outputs |
| --- | --- | ---: | --- |
| [Proposal](src/openrse/proposal/methods/) | 01–05 | 13 | Set constraints, gather evidence, generate and select a hypothesis, then specify the edit, budget and checks. |
| [Execution](src/openrse/execution/methods/) | 06–10 | 6 | Inspect the repository, implement and test the change, run the task and interpret scores alongside check results. |
| [Self-Evolution](src/openrse/evolution/methods/) | 11–13 | 9 | Select outcome and process evidence, distill lessons and update the agent's research state. |

The six templates cover **28 distinct research methods**, excluding shared executors, aliases and TIGER's task-specific `decoding_plan`. Run `openrse run --plan` to see which method each task uses at each step.

### What survives a round?

![The green path retains a validated recommender. The dashed path carries experience, guidelines and search state into the next proposal.](assets/readme/evolution.png)

- **Recommender.** The [default search policy](src/openrse/orchestrator.py) replaces the current best version only when a valid formal result beats it by more than the task margin. Short trials cannot promote a model.
- **Agent.** Step 13 can retain experience, update selection statistics, record rules or fit a proposal scorer. A rejected candidate can still change the next proposal.

**HSTU case study.** Round 1 logged an AMP scheduler-order warning. In Round 2 the agent retrieved that warning, fixed the scheduler order and adjusted early-stopping patience for the run’s largest gain. When Round 4 regressed, the previous best model stayed in place.

[Trace six rounds on HSTU and TIGER](assets/readme/case-studies.jpg)

### Change a method

`methods` chooses the strategy. `harnesses` routes supported methods to a structured model call (`direct_llm`) or a bounded coding agent (`mini_swe`). Programmatic methods run in Python. Steps **02, 10, 11, 12 and 13** accept lists of compatible methods, which share the same input and merge their outputs in order.

At Step 04 on HSTU, `model_estimate` asks the model to rank ideas. `probe_screening` runs short trials and passes the winning code to formal training. Match the proposal count, formal training budget and scoring protocol when comparing selectors.

<details>
<summary><strong>Prepare and preview both HSTU selectors</strong></summary>

Copy [hstu_beauty.yaml](configs/tasks/hstu_beauty.yaml) to `configs/tasks/hstu_estimate.local.yaml`. Set `proposal_count: 2` and add `execution: {max_epochs: 50}` inside `scenario`. Copy that file to `configs/tasks/hstu_probe.local.yaml` and apply the changes below to the probe copy only.

```diff
 scenario:
   execution: {max_epochs: 50}
+  probe_execution: {max_epochs: 12}
@@
 methods:
   retrieve_knowledge: [task_diagnostics, historical_experience]
   generate_proposals: evidence_reasoning
+  select_proposal: probe_screening
   build_plan: model_plan
@@
 harnesses:
   retrieve_knowledge.task_diagnostics: mini_swe
   generate_proposals.evidence_reasoning: direct_llm
-  select_proposal.model_estimate: direct_llm
   build_plan.model_plan: direct_llm
```

The probe selector ranks measured scores in Python, so remove the unused LLM override. With neither an epoch nor a step cap, [the default HSTU probe limit](src/openrse/tasks/autorse/execution.py) is 20 optimizer steps.

```sh
openrse methods --config configs/tasks/hstu_beauty.yaml
openrse run --config configs/tasks/hstu_estimate.local.yaml --plan
openrse run --config configs/tasks/hstu_probe.local.yaml --plan
```

Remove `--plan` from either run command to start that experiment. Each run generates its own proposals.

</details>

## Six tasks

Run `openrse run <task>` from the checkout. Select a task name below to open its YAML. On native Windows, use `openrse run rankmixer --executor docker` or `openrse run onetrans --executor docker` for the two NCCL tasks.

| Task | Dataset | Research setting | Command |
| --- | --- | --- | --- |
| [TIGER](configs/tasks/tiger_beauty.yaml) | Amazon Beauty | Decoding with a fixed checkpoint | `openrse run tiger` |
| [HSTU](configs/tasks/hstu_beauty.yaml) | Amazon Beauty | Sequential recommendation with full-catalog scoring | `openrse run hstu` |
| [IntSR](configs/tasks/intsr_kindle.yaml) | Amazon Kindle | Joint search and recommendation | `openrse run intsr` |
| [WuKong](configs/tasks/wukong_movielenslatest.yaml) | MovieLens Latest | Feature interactions for click prediction | `openrse run wukong` |
| [RankMixer](configs/tasks/rankmixer_criteo5m.yaml) | Criteo-5M | Token mixing for click prediction | `openrse run rankmixer` |
| [OneTrans](configs/tasks/onetrans_kuaisar.yaml) | KuaiSAR v2 | Multi-scenario click prediction | `openrse run onetrans` |

### Public validation results

The technical report uses one 13-step configuration and `deepseek-v4.1-flash-1017` across six tasks, with three runs per task and six research rounds after each baseline. **Mean best validation scores improved on all six tasks.** Each column averages the best score retained through that round in each run. The last two columns report the round-six mean ± standard deviation and the absolute gain over baseline.

| Task | Metric ↑ | Baseline | Best by R2 | Best by R4 | Best by R6 | Gain |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| TIGER | NDCG@10 | 0.0145 | 0.0178 | 0.0185 | **0.0185** ± 0.0015 | +0.0040 |
| HSTU | NDCG@10 | 0.0666 | 0.0679 | 0.0684 | **0.0689** ± 0.0019 | +0.0023 |
| IntSR | Macro NDCG@10 | 0.0388 | 0.0416 | 0.0479 | **0.0528** ± 0.0054 | +0.0140 |
| WuKong | AUC | 0.9624 | 0.9634 | 0.9638 | **0.9638** ± 0.0003 | +0.0014 |
| RankMixer | AUC | 0.7468 | 0.7496 | 0.7519 | **0.7595** ± 0.0041 | +0.0127 |
| OneTrans | AUC | 0.5455 | 0.5903 | 0.6188 | **0.6279** ± 0.0429 | +0.0824 |

> **Comparing with the paper** · The commands above load task-specific two-round examples. The study generates two proposals per round, uses model-based selection and retrains TIGER for two epochs with beam size 30. The TIGER example uses a fixed checkpoint. Changing `max_rounds` alone will not reproduce the study. Scores use public validation data, including the first 204,800 validation records for OneTrans. AutoRSE uses a separate hidden test set for its leaderboard.

<details>
<summary><strong>Where do time and tokens go?</strong></summary>

Steps 06–08 cover repository analysis, editing and verification. They account for **85.0% of tokens** and **64.7% of framework time** outside GPU training. Of the eight adaptations below, only RecRSI replaces a step in this group.

![Framework time, model calls and tokens by step.](assets/readme/step-budget.png)

The left panel tracks per-call context growth across 457 coding trajectories. The right compares token share with how often each step was customized.

![Coding context growth and step customization frequency.](assets/readme/profile.png)

</details>

## Paper examples

The [eight scripts](examples/) adapt research strategies to HSTU on Amazon Beauty. Each has its own method registry and reuses **7–11 of the 13 steps** without changes to the core package.

| Adaptation | Main change | Custom steps | Reused | NDCG@10 |
| --- | --- | --- | ---: | ---: |
| [TBye](examples/run_tbye.py) | Equal-budget screening and promotion | 03, 04 | 11/13 | 0.0680 |
| [VirtualMLE](examples/run_virtualmle.py) | Trial and session memory | 02, 12, 13 | 10/13 | 0.0693 |
| [RecHarness](examples/run_recharness.py) | Route proposals and evaluate groups | 03, 04, 11 | 10/13 | 0.0697 |
| [DualEvolve](examples/run_dualevolve.py) | Track research branches and update routing | 02, 05, 13 | 10/13 | 0.0670 |
| [EvoRec](examples/run_evorec.py) | Retrieve and refine reusable skills | 02, 03, 12, 13 | 9/13 | 0.0690 |
| [Self-EvolveRec](examples/run_self_evolverec.py) | Pair a model with its diagnostics | 02, 03, 09, 10, 13 | 8/13 | 0.0668 |
| [RecRSI](examples/run_recrsi.py) | Ground hypotheses in code and check the edit | 02–05, 07, 12 | 7/13 | 0.0697 |
| [E2E-SER (SERS)](examples/run_sers.py) | Rank specialist proposals using prior trials | 03–05, 09, 10, 13 | 7/13 | 0.0650 |

These adaptations were evaluated in a separate six-round HSTU study with a **0.0646** baseline. Scores describe the OpenRSE implementations. Check each script’s `TASK` before running it, as default round limits vary.

<details>
<summary><strong>Which research decisions do these strategies address?</strong></summary>

RecHarness chooses where to explore before generating proposals. TBye chooses which proposal to train after generation. The map groups strategies by decision and includes work beyond the eight runnable examples.

[![Research strategies from the literature grouped by the decisions they address across three phases.](assets/readme/strategies.png)](assets/readme/strategies.png)

</details>

**Start with [Try Before You Evolve](examples/run_tbye.py).** Follow `TbyeBatchGenerator` → `TbyeProbeSelector` → `TbyePromotionPolicy`. The selector carries the winning code and training parameters into a fresh training run. Only the formal score can promote the candidate.

```sh
python examples/run_tbye.py --check
```

`--check` validates the configuration offline. After configuring the API and training environment, omit it to launch. Edit `TASK` or pass `--model` to override the model ID.

## Repository map

```text
configs/tasks/             Six launch templates
examples/                  Standalone paper examples
src/openrse/
├── cli.py                 Commands and configuration overrides
├── orchestrator.py        Rounds, selection policy and stopping
├── contracts.py           Shared data types and budgets
├── methods.py             Method registry and policy interfaces
├── proposal/              Scope, knowledge, proposals, selection, planning
├── execution/             Source edits, checks, training and scoring
├── evolution/             Evidence, distillation and state updates
├── runtime/               Model calls, coding agents and job execution
├── tasks/                 Six adapters and shared AutoRSE support
├── store.py               SQLite state and recovery
└── ui/                    Workbench server, frontend and bundled page
docker/research/           Optional GPU image
```

Each phase has `flow.py` for ordering, `steps.py` for dispatch and validation, `interfaces.py` for typed inputs and outputs, and `methods/` for implementations.

- **New strategy** — Implement the [step interface](src/openrse/proposal/interfaces.py) and register it with [MethodRegistry](src/openrse/methods.py). Use `register_policy` for a new search policy.
- **New benchmark** — Implement [TaskAdapter](src/openrse/tasks/base.py) and expose its factory in the [`openrse.task_adapters` entry-point group](src/openrse/tasks/__init__.py).

### Inspect or resume

For a named task, start with `runs/<id>/acceptance.json`. Read `final/report.md` for the research outcome, `final/summary.json` for metrics and `rounds/` for individual plans, edits and evaluations. Replace `RUN_ID` below with the run directory name.

```sh
openrse inspect --run-dir runs/RUN_ID
openrse resume --run-dir runs/RUN_ID
```

Use `resume` for interrupted runs with the original code, configuration and environment. It preserves the recorded budget.

## License

OpenRSE code is licensed under [Apache 2.0](LICENSE). Upstream code, data and weights retain their [respective terms](THIRD_PARTY.md).
