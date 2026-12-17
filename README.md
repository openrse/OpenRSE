<h1 align="center">OpenRSE</h1>
<p align="center"><strong>An open framework for building and comparing Recommender Systems Engineer Agents</strong></p>

<p align="center">
  <strong>English</strong> · <a href="README_zh.md">简体中文</a>
</p>
<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#workbench">Web UI</a> ·
  <a href="#six-tasks">Tasks &amp; results</a> ·
  <a href="#framework">Framework</a> ·
  <a href="#paper-examples">Paper examples</a> ·
  <a href="#repository-map">Repository map</a>
</p>

![OpenRSE proposes an experiment, implements and evaluates it, then uses the evidence to guide the next round.](assets/readme/overview.png)

OpenRSE lets you study how an LLM agent improves a recommender. The agent proposes changes, edits source code, runs experiments and uses the results to guide its next decision.

**13 steps · 28 built-in research methods · 6 [AutoRSE](https://github.com/Ray-Tiann/AutoRSE) tasks · 8 [paper examples](#paper-examples)**

For example, [replace a model's judgment with short training trials](#change-a-method) to select a proposal. Keep the starting recommender and scoring protocol fixed, then compare the code, metrics and cost of each run.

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/workbench-en-dark.png">
  <img src="assets/readme/workbench-en-light.png" alt="IntSR round 2. All 13 steps completed. Macro NDCG@10 rose from 0.038878 through 0.040694 to 0.042876.">
</picture>

The pipeline and curve above use a recorded IntSR run. Macro NDCG@10 improved from **0.038878** to **0.042876**. Step 10 still marked the proposed explanation **inconclusive**.

<details>
<summary>Full screenshots from the previous UI</summary>

[Run overview and step inspector](assets/readme/workbench.png) · [Experiment setup, generated checks and comparison](assets/readme/workbench-tour.png)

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

In the technical report's six-task study, **each task produced a candidate above its own baseline**. Each row shows the baseline and two formal rounds. Bold marks the retained candidate. The gain uses unrounded scores.

| Task | Metric | Baseline | Round 1 | Round 2 | Best gain |
| --- | --- | ---: | ---: | ---: | ---: |
| TIGER | NDCG@10 | 0.017183 | **0.019286** | 0.017935 | +0.002103 |
| HSTU | NDCG@10 | 0.065510 | **0.065875** | 0.063410 | +0.000366 |
| IntSR | Macro NDCG@10 | 0.038878 | 0.040694 | **0.042876** | +0.003998 |
| WuKong | AUC | 0.961729 | **0.961987** | 0.961979 | +0.000257 |
| RankMixer | AUC | 0.748957 | 0.754015 | **0.759817** | +0.010859 |
| OneTrans | Click AUC | 0.537011 | **0.586252** | 0.469821 | +0.049241 |

These are offline **public validation** scores, separate from AutoRSE's hidden-test leaderboard. IntSR averages search and recommendation NDCG@10 equally. OneTrans uses the first 204,800 validation records. This December 2026 study used `deepseek-v4.1-flash` and one frozen source snapshot (`626df1c29aa1`, SHA-256 prefix). Reruns can differ.

<details>
<summary><strong>What did the six runs cost, and what did they verify?</strong></summary>

The study recorded **1,290 API attempts**, **49.37M tokens** and **527 minutes** summed across the six runs. Repository analysis, implementation and training with their checks accounted for 92.1% of tokens.

![Study profile showing wall time, context growth and the steps customized by the eight paper examples.](assets/readme/profile.png)

All 28 built-in research methods have execution records across the six tasks. The formal intent and mechanism checks recorded 13 passes, one failure and four checker errors. Coverage establishes which methods ran. It does not isolate the effect of each method.

</details>

## Framework

![The 13 steps in Proposal, Execution and Self-Evolution, with shared runtime services and optional short trials.](assets/readme/workflow.png)

| Phase | Steps | Built-ins | What the phase hands off |
| --- | --- | ---: | --- |
| [Proposal](src/openrse/proposal/methods/) | 01–05 | 13 | A plan with a hypothesis, edit targets, budget and checks |
| [Execution](src/openrse/execution/methods/) | 06–10 | 6 | Candidate code, validation metrics, check outcomes and analysis |
| [Self-Evolution](src/openrse/evolution/methods/) | 11–13 | 9 | Experience and strategy updates for subsequent rounds |

**Two things can change across rounds.** The default search policy keeps the best qualifying recommender. Separately, the agent can update memory, selection statistics, research rules or a proposal scorer. A losing candidate can still inform the next proposal.

![The recommender and the agent's research strategy evolve separately under the same scoring protocol.](assets/readme/evolution.png)

### Change a method

`methods` selects what each step does. `harnesses` selects how supported methods run, using structured model calls (`direct_llm`) or a bounded coding loop (`mini_swe`). Programmatic steps execute Python directly. Steps 02, 10, 11, 12 and 13 can combine multiple methods on the same input.

To screen two HSTU proposals with short trials, copy [hstu_beauty.yaml](configs/tasks/hstu_beauty.yaml) to `configs/tasks/hstu_probe.yaml`. Apply this diff to the copy, keeping the other entries intact.

```diff
@@ -2,3 +2,3 @@
 prepare_root: ../..
-proposal_count: 1
+proposal_count: 2
 run_root: ../../runs
@@ -18,2 +18,3 @@
   generate_proposals: evidence_reasoning
+  select_proposal: probe_screening
   build_plan: model_plan
@@ -25,3 +26,2 @@
   generate_proposals.evidence_reasoning: direct_llm
-  select_proposal.model_estimate: direct_llm
   build_plan.model_plan: direct_llm
```

Remove the old `model_estimate` backend because the new selector ranks measured scores in Python. Each HSTU probe defaults to at most [20 optimizer steps](src/openrse/tasks/autorse/execution.py). Only formal evaluation can promote a candidate. Preview the new configuration before spending compute.

```sh
openrse methods --config configs/tasks/hstu_beauty.yaml
openrse run --config configs/tasks/hstu_probe.yaml --plan
```

Remove `--plan` to launch. To compare selectors at equal candidate counts, also set `proposal_count: 2` in a separate copy of the original template.

## Paper examples

Eight standalone scripts adapt research strategies to HSTU on Amazon Beauty. Each registers its own extensions and reuses the remaining built-in steps. These methods are local to the script's registry. The six-task results above use the built-in workflows.

| Example | What to look for | Example | What to look for |
| --- | --- | --- | --- |
| [TBye](examples/run_tbye.py) | Equal-budget short trials | [RecHarness](examples/run_recharness.py) | Group trials and feedback routing |
| [RecRSI](examples/run_recrsi.py) | Source-grounded hypotheses | [DualEvolve](examples/run_dualevolve.py) | Lineages and rule updates |
| [EvoRec](examples/run_evorec.py) | Reusable research skills | [VirtualMLE](examples/run_virtualmle.py) | Trial and session memory |
| [SERS](examples/run_sers.py) | Specialist proposals and ranking | [Self-EvolveRec](examples/run_self_evolverec.py) | Model and diagnostic pairs |

Start with [Try Before You Evolve](examples/run_tbye.py). It extends proposal generation and selection, adds a promotion policy and reuses the other 11 steps. `--check` validates the configuration offline. Omit it for a live run. Edit `TASK` in the script or pass `--model` to override its model.

```sh
python examples/run_tbye.py --check
```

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

Each phase has `flow.py` for ordering, `steps.py` for dispatch and validation, `interfaces.py` for typed inputs and outputs, and `methods/` for implementations. Use [MethodRegistry](src/openrse/methods.py) for a new step method or search policy. A [task adapter](src/openrse/tasks/base.py) supplies data, execution and scoring for a new benchmark.

### Inspect or resume

For a named task, start with `runs/<id>/acceptance.json`. Read `final/report.md` for the research outcome, `final/summary.json` for metrics and `rounds/` for individual plans, edits and evaluations. Replace `RUN_ID` below with the run directory name.

```sh
openrse inspect --run-dir runs/RUN_ID
openrse resume --run-dir runs/RUN_ID
```

Use `resume` for interrupted runs with the original code, configuration and environment. It preserves the recorded budget.

## License

OpenRSE code is licensed under [Apache 2.0](LICENSE). Upstream code, data and weights retain their [respective terms](THIRD_PARTY.md).
