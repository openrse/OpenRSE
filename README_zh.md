<h1 align="center">OpenRSE</h1>
<p align="center"><strong>用于构建与比较推荐算法工程师智能体的开源框架</strong></p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>
<p align="center">
  <a href="#快速开始">快速开始</a> ·
  <a href="#工作台">工作台</a> ·
  <a href="#框架设计">框架设计</a> ·
  <a href="#替换一个方法">替换方法</a> ·
  <a href="#六项任务">任务与结果</a> ·
  <a href="#论文示例">论文示例</a> ·
  <a href="#代码目录">代码目录</a>
</p>

给定推荐任务、基线模型和评测指标，**推荐算法工程师智能体（RSE-Agent）** 会提出改进假设、修改推荐代码、执行实验，再依据结果规划下一轮研究。

![OpenRSE 从推荐任务出发，生成实验计划、实现并评测代码，再将经验用于下一轮研究。](assets/readme/overview.png)

**13 个步骤 · 28 个内置研究方法 · 6 项 [AutoRSE](https://github.com/Ray-Tiann/AutoRSE) 任务 · 8 个[论文方法适配示例](#论文示例)**

[六项任务的验证结果](#公开验证集结果)展示同一套研究方法在不同推荐模型上的表现。[八个论文示例](#论文示例)展示如何固定任务、替换研究方法，每个示例复用 13 步中的 7–11 步。

## 快速开始

### 无需 GPU 和 API Key 即可预览

准备 Python 3.10 及以上版本和 Git。克隆后在仓库根目录执行后续命令。

```sh
git clone https://github.com/openrse/OpenRSE.git
cd OpenRSE
python -m venv .venv
```

在 Bash 中执行 `source .venv/bin/activate`，在 PowerShell 中执行 `.\.venv\Scripts\Activate.ps1`，激活虚拟环境。

```sh
python -m pip install -e .
openrse run --plan
openrse run hstu --plan
```

第一条预览命令列出六项任务各步骤选用的方法。第二条展开 HSTU 的步骤、执行方式和预算。预览不会下载任务数据、调用模型或启动训练。

### 启动真实实验

准备 Bash、装有 CUDA 版 PyTorch 的训练环境，以及支持原生工具调用的 OpenAI 兼容 Chat Completions 接口。先在当前虚拟环境安装智能体依赖。

```sh
python -m pip install -e ".[agent]"
```

按平台展开下方说明，将示例解释器路径和 `https://provider.example/v1` 替换为自己的配置。只使用对应服务商签发的密钥。模板默认使用 `openai/deepseek-v4.1-flash`。若服务商提供的模型 ID 不同，请修改任务 YAML 中的 `model.model_name`。

<details>
<summary><strong>Linux / WSL2 · Bash</strong></summary>

将训练解释器指向已安装 CUDA 版 PyTorch 的环境。如果当前环境已经支持 CUDA，也可以共用同一个解释器。

```bash
export OPENRSE_TASK_PYTHON=/path/to/cuda-env/bin/python
"$OPENRSE_TASK_PYTHON" -m pip install ".[tasks]"
export OPENRSE_API_BASE=https://provider.example/v1
read -rsp 'API key: ' OPENRSE_API_KEY && echo
export OPENRSE_API_KEY
```

RankMixer 和 OneTrans 依赖 Linux 与 NCCL。在 WSL2 中请使用 Linux 路径和 Linux 的 Python 环境。

</details>

<details>
<summary><strong>Windows · PowerShell 与 Git Bash</strong></summary>

建议使用较短的目录，例如 `D:\OpenRSE`。根据实际安装位置修改 Git Bash 路径。`configure-api` 隐藏密钥输入，并通过 Windows DPAPI 为当前用户加密保存。

```powershell
$env:OPENRSE_TASK_PYTHON = 'D:\path\to\cuda-env\python.exe'
& $env:OPENRSE_TASK_PYTHON -m pip install ".[tasks]"
openrse configure-api --api-base https://provider.example/v1 --bash 'C:\Program Files\Git\bin\bash.exe'
```

TIGER、HSTU、WuKong 和 IntSR 可以在本机直接运行。RankMixer 和 OneTrans 需要支持 NVIDIA GPU 的 Linux Docker 引擎。首次运行这两项任务前，先构建一次镜像。

```powershell
docker build -t openrse-research:cu128 docker/research
```

</details>

**启动前先核对预算。** `check-api` 会发送模型请求，`run` 会占用 GPU 并可能产生 API 费用。服务商未返回价格时，账本会把费用记为未知。可通过 `--plan` 查看实际生效的 `budget`。[框架默认值](src/openrse/contracts.py) 为总计 2,000 次、每轮 1,000 次调用。TIGER 模板将总上限设为 1,000 次。本机模式下，智能体使用当前用户的权限执行命令。

```sh
openrse check-api --config configs/tasks/hstu_beauty.yaml
openrse run hstu
```

首次运行会下载[指定版本的源码和公共数据](THIRD_PARTY.md)，准备 Amazon Beauty 上的 HSTU 任务，测量基线后执行两轮研究。后续实验可复用已准备的资源。每次运行在 `runs/` 下创建独立目录。训练解释器优先使用 `--task-python`，其次是 `OPENRSE_TASK_PYTHON`，再依次查找 `.venv-gpu` 和当前 Python。

## 工作台

```sh
openrse ui --port 8517
```

在本机打开 [127.0.0.1:8517](http://127.0.0.1:8517)。工作台已预先构建，无需安装 Node.js。支持中英文切换、浅色和深色主题，拖动分隔线可调整两侧面板宽度。

1. **启动研究**。点击 **新建研究**，选择任务并填写目标。在 **研究方法** 中逐步配置方法和执行方式，再设置 **预算与模型**。点击 **预检配置** 检查参数，确认后点击 **启动实验**。
2. **追溯结果**。点击验证曲线上的数据点切换轮次，选中流程中的步骤，查看输出、输入、事件与产物。有短训记录时，点击 **显示短训** 即可查看。最佳分数只统计基线与正式实验。
3. **对比实验**。点击 **比较研究**，选择两次运行。评测协议、指标和优化方向一致时，工作台会叠加显示两条曲线。

[![工作台中的 IntSR 实验列表、13 步流程、验证曲线和结果详情。](assets/readme/workbench.png)](assets/readme/workbench.png)

图中为一次独立的 IntSR 运行。分数提升与假设验证分开记录，点击第 10 步可查看证据。

[查看实验配置、检查脚本和双实验对比](assets/readme/workbench-tour.png) · [浅色中文预览](assets/readme/workbench-zh-light.png) · [深色中文预览](assets/readme/workbench-zh-dark.png)

## 框架设计

每一步都有固定的输入输出接口。研究方法决定如何改进推荐系统，[任务适配器](src/openrse/tasks/base.py)负责声明可编辑文件、训练命令、验证集和评分协议。

![从确定研究范围到更新智能体能力，13 个步骤依次组成提议、执行、自进化三个阶段。](assets/readme/workflow.png)

| 阶段 | 步骤 | 方法数 | 主要决策与产出 |
| --- | --- | ---: | --- |
| [提议](src/openrse/proposal/methods/) | 01–05 | 13 | 确定约束，收集证据，生成并筛选假设，明确改动、预算和检查条件。 |
| [执行](src/openrse/execution/methods/) | 06–10 | 6 | 定位源码，实现并检查改动，执行实验，结合评分与检查结果判断假设。 |
| [自进化](src/openrse/evolution/methods/) | 11–13 | 9 | 从结果和执行过程选取证据，提炼经验，更新智能体的研究状态。 |

六份模板合计覆盖 **28 个不同的研究方法**，不含共享执行器、别名和 TIGER 专用的 `decoding_plan`。运行 `openrse run --plan` 可查看每个任务在各步骤选用的方法。

### 一轮结束后，什么会留到下一轮？

![绿色实线表示保留通过正式评测的最优推荐模型，虚线表示经验、规则和策略状态进入下一轮提议。](assets/readme/evolution.png)

- **推荐模型**。[默认搜索策略](src/openrse/orchestrator.py)要求候选通过正式评测，且相对当前最优版本的提升超过任务阈值，才会替换它。短训分数只用于筛选。
- **智能体**。第 13 步可保存经验、更新选择统计、记录研究规则或训练提案评分器。候选落选后，相关经验仍可指导下一轮提议。

**HSTU 案例**　第一轮训练日志出现 AMP 调度顺序警告。第二轮，智能体读回这条经验，优先修复调度顺序并调整早停耐心值，取得该次运行最大的单轮提升。第四轮改动使分数下降，系统保留了此前的最佳模型。

[查看 HSTU 与 TIGER 的六轮演进图](assets/readme/case-studies.jpg)

### 替换一个方法

`methods` 选择研究方法，`harnesses` 为支持的实例指定结构化模型调用（`direct_llm`）或有预算限制的代码智能体（`mini_swe`）。程序型方法直接执行 Python。第 **02、10、11、12、13** 步支持配置多个兼容方法，共用同一份输入，按顺序合并输出。

以 HSTU 第 04 步为例。`model_estimate` 让模型预估候选效果，`probe_screening` 先短训各候选，再将胜出的代码交给正式训练。比较时保持候选数、正式训练预算和评分协议一致。

<details>
<summary><strong>配置并预览两种 HSTU 筛选方法</strong></summary>

将 [hstu_beauty.yaml](configs/tasks/hstu_beauty.yaml) 复制为 `configs/tasks/hstu_estimate.local.yaml`。设置 `proposal_count: 2`，并在 `scenario` 下加入 `execution: {max_epochs: 50}`。再将这份文件复制为 `configs/tasks/hstu_probe.local.yaml`，仅对短训副本做以下修改。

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

短训筛选器用 Python 对实测分数排序，因此要删除原筛选器的模型调用配置。若未指定短训轮数或步数，HSTU [默认最多执行 20 次优化器更新](src/openrse/tasks/autorse/execution.py)。

```sh
openrse methods --config configs/tasks/hstu_beauty.yaml
openrse run --config configs/tasks/hstu_estimate.local.yaml --plan
openrse run --config configs/tasks/hstu_probe.local.yaml --plan
```

去掉任一运行命令的 `--plan` 即可启动对应实验。每次运行会独立生成候选。

</details>

## 六项任务

统一使用 `openrse run <任务名>` 启动。点击任务名可查看对应 YAML。原生 Windows 上两项依赖 NCCL 的任务分别用 `openrse run rankmixer --executor docker` 和 `openrse run onetrans --executor docker` 启动。

| 任务 | 数据集 | 研究场景 | 启动命令 |
| --- | --- | --- | --- |
| [TIGER](configs/tasks/tiger_beauty.yaml) | Amazon Beauty | 固定模型权重，改进解码 | `openrse run tiger` |
| [HSTU](configs/tasks/hstu_beauty.yaml) | Amazon Beauty | 序列推荐与全库排序 | `openrse run hstu` |
| [IntSR](configs/tasks/intsr_kindle.yaml) | Amazon Kindle | 搜索与推荐联合建模 | `openrse run intsr` |
| [WuKong](configs/tasks/wukong_movielenslatest.yaml) | MovieLens Latest | 点击率预估中的特征交互 | `openrse run wukong` |
| [RankMixer](configs/tasks/rankmixer_criteo5m.yaml) | Criteo-5M | 基于 Token 混合的点击率预估 | `openrse run rankmixer` |
| [OneTrans](configs/tasks/onetrans_kuaisar.yaml) | KuaiSAR v2 | 多场景点击率预估 | `openrse run onetrans` |

### 公开验证集结果

技术报告使用统一的 13 步配置和 `deepseek-v4.1-flash-1017`，每项任务运行三次，每次在基线后研究六轮。**六项任务的平均最佳验证分数均超过基线**。每列先取单次运行截至该轮的最佳分数，再对三次运行取均值。第六轮同时列出标准差和相对基线的绝对增量。

| 任务 | 指标 ↑ | 基线 | 截至第 2 轮 | 截至第 4 轮 | 截至第 6 轮 | 增量 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| TIGER | NDCG@10 | 0.0145 | 0.0178 | 0.0185 | **0.0185** ± 0.0015 | +0.0040 |
| HSTU | NDCG@10 | 0.0666 | 0.0679 | 0.0684 | **0.0689** ± 0.0019 | +0.0023 |
| IntSR | Macro NDCG@10 | 0.0388 | 0.0416 | 0.0479 | **0.0528** ± 0.0054 | +0.0140 |
| WuKong | AUC | 0.9624 | 0.9634 | 0.9638 | **0.9638** ± 0.0003 | +0.0014 |
| RankMixer | AUC | 0.7468 | 0.7496 | 0.7519 | **0.7595** ± 0.0041 | +0.0127 |
| OneTrans | AUC | 0.5455 | 0.5903 | 0.6188 | **0.6279** ± 0.0429 | +0.0824 |

> **如何对照论文**　上方命令使用各任务的两轮示例配置。论文每轮生成两个候选，由模型预估筛选，TIGER 重新训练 2 个 epoch（beam 为 30），而示例使用固定权重解码。仅调整 `max_rounds` 无法复现论文设置。所有分数来自公开验证集，AutoRSE 排行榜另用隐藏测试集。OneTrans 取验证集前 204,800 条记录。

<details>
<summary><strong>时间和 Token 花在哪里？</strong></summary>

第 06–08 步涵盖仓库分析、代码修改和验证，占 **85.0% 的 Token** 和 **64.7% 的框架耗时**（扣除 GPU 训练）。八个论文示例中，只有 RecRSI 替换了其中一步。

![各步骤的框架耗时、模型调用和 Token 占比。](assets/readme/step-budget.png)

下图左侧统计 457 条编码轨迹中单次调用的上下文增长，右侧对比各步骤的 Token 占比与方法替换次数。

![编码上下文增长与方法替换频次。](assets/readme/profile.png)

</details>

## 论文示例

[八个独立脚本](examples/)将论文中的研究策略适配到 Amazon Beauty 上的 HSTU。每个脚本使用独立的注册表，按需扩展方法和搜索策略，直接复用 13 步中的 **7–11 步**，无需修改框架核心代码。

| 适配示例 | 主要改动 | 定制步骤 | 复用步数 | NDCG@10 |
| --- | --- | --- | ---: | ---: |
| [TBye](examples/run_tbye.py) | 等预算短训筛选与晋升 | 03, 04 | 11/13 | 0.0680 |
| [VirtualMLE](examples/run_virtualmle.py) | 实验记忆与会话记忆 | 02, 12, 13 | 10/13 | 0.0693 |
| [RecHarness](examples/run_recharness.py) | 选择探索方向与分组评测 | 03, 04, 11 | 10/13 | 0.0697 |
| [DualEvolve](examples/run_dualevolve.py) | 跟踪研究分支并更新方向选择策略 | 02, 05, 13 | 10/13 | 0.0670 |
| [EvoRec](examples/run_evorec.py) | 检索与更新可复用技能 | 02, 03, 12, 13 | 9/13 | 0.0690 |
| [Self-EvolveRec](examples/run_self_evolverec.py) | 配对保留模型与诊断工具 | 02, 03, 09, 10, 13 | 8/13 | 0.0668 |
| [RecRSI](examples/run_recrsi.py) | 从源码提出机制假设并核对实现 | 02–05, 07, 12 | 7/13 | 0.0697 |
| [E2E-SER (SERS)](examples/run_sers.py) | 结合历史实验对专家提案排序 | 03–05, 09, 10, 13 | 7/13 | 0.0650 |

这组实验单独在 HSTU 上运行六轮，基线为 **0.0646**。表中分数反映 OpenRSE 对各论文策略的适配。脚本的默认轮数各异，运行前请核对 `TASK`。

<details>
<summary><strong>这些论文分别在解决哪些研究决策？</strong></summary>

RecHarness 在生成提案之前选择探索方向，TBye 在生成提案之后选择值得完整训练的候选。下图按研究决策归类，覆盖的文献范围比八个可运行示例更广。

[![按提议、执行和自进化三个阶段梳理文献中的研究决策与对应策略。](assets/readme/strategies.png)](assets/readme/strategies.png)

</details>

**建议从 [Try Before You Evolve](examples/run_tbye.py) 读起**。按 `TbyeBatchGenerator` → `TbyeProbeSelector` → `TbyePromotionPolicy` 查看候选生成、短训筛选与正式晋升。筛选器复用胜出候选的代码与训练参数，重新初始化权重训练。只有正式评测成绩能决定是否替换最优模型。

```sh
python examples/run_tbye.py --check
```

`--check` 只做离线配置检查。配置好 API 和训练环境后，去掉该参数即可启动真实实验。可以编辑脚本中的 `TASK`，或用 `--model` 覆盖模型 ID。

## 代码目录

```text
configs/tasks/             六份任务启动模板
examples/                  论文方法独立示例
src/openrse/
├── cli.py                 命令与配置覆盖
├── orchestrator.py        轮次调度、搜索策略与停止条件
├── contracts.py           共享数据类型与预算
├── methods.py             方法注册表与搜索策略接口
├── proposal/              范围、知识、生成、筛选与计划
├── execution/             源码修改、检查、训练与评测
├── evolution/             证据、经验整理与状态更新
├── runtime/               模型调用、代码智能体与任务执行
├── tasks/                 六项任务适配器与 AutoRSE 共享逻辑
├── store.py               SQLite 状态记录与恢复
└── ui/                    工作台服务、前端源码与构建产物
docker/research/           可选 GPU 镜像
```

三个阶段的目录结构一致。`flow.py` 编排步骤，`steps.py` 调用方法并校验结果，`interfaces.py` 定义输入和输出，`methods/` 存放具体实现。

- **新增策略**。实现对应的[步骤接口](src/openrse/proposal/interfaces.py)，通过 [MethodRegistry](src/openrse/methods.py) 注册新方法。新增搜索策略使用 `register_policy`。
- **新增任务**。实现 [TaskAdapter](src/openrse/tasks/base.py)，再通过 [`openrse.task_adapters` 入口组](src/openrse/tasks/__init__.py)注册适配器工厂。

### 查看与恢复实验

按任务名启动的实验可先查看 `runs/<id>/acceptance.json`。`final/report.md` 保存研究结论，`final/summary.json` 保存指标，`rounds/` 保留逐轮计划、源码改动与评测记录。将下方 `RUN_ID` 换成实际运行目录名。

```sh
openrse inspect --run-dir runs/RUN_ID
openrse resume --run-dir runs/RUN_ID
```

`resume` 用于恢复中断的实验，需要沿用原有代码、配置和执行环境。恢复时保留已消耗的预算记录。

## 许可证

OpenRSE 自有代码采用 [Apache 2.0](LICENSE)。上游代码、数据与权重遵循[各自的使用条款](THIRD_PARTY.md)。
