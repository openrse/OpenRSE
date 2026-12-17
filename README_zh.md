<h1 align="center">OpenRSE</h1>
<p align="center"><strong>构建与比较推荐算法工程师智能体的开源框架</strong></p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>
<p align="center">
  <a href="#快速开始">快速开始</a> ·
  <a href="#工作台">工作台</a> ·
  <a href="#六项任务">任务与结果</a> ·
  <a href="#框架设计">框架设计</a> ·
  <a href="#论文示例">论文示例</a> ·
  <a href="#代码目录">代码目录</a>
</p>

![OpenRSE 从推荐任务出发，提出实验计划，修改代码并评测，再用结果指导下一轮研究。](assets/readme/overview.png)

用 OpenRSE 可以研究大模型智能体如何改进推荐系统。智能体像推荐算法工程师一样提出假设、修改源码、执行实验，再依据结果决定下一轮研究方向。

**13 个步骤 · 28 个内置研究方法 · 6 项 [AutoRSE](https://github.com/Ray-Tiann/AutoRSE) 任务 · 8 个[论文示例](#论文示例)**

例如，可以[将模型预估换成短训筛选](#替换一个方法)，保持初始推荐模型和评分协议不变，比较两种方案带来的代码改动、指标和计算开销。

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/workbench-zh-dark.png">
  <img src="assets/readme/workbench-zh-light.png" alt="IntSR 第 2 轮的 13 个步骤全部完成。Macro NDCG@10 从 0.038878 经 0.040694 升至 0.042876。">
</picture>

上图用已归档的 IntSR 运行记录展示工作台的流程图和指标轨迹。Macro NDCG@10 从 **0.038878** 升至 **0.042876**，第 10 步对研究假设的判断仍为 **证据不足**。

<details>
<summary>查看上一版工作台的完整截图</summary>

[运行概览与步骤详情](assets/readme/workbench.png) · [实验配置、自动生成的检查脚本与双实验对比](assets/readme/workbench-tour.png)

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

技术报告记录的 2026 年 12 月这批实验中，**六项任务均有候选超过各自基线**。每项任务运行一次基线和两轮正式实验。粗体标出最终保留的候选，提升值按未舍入的原始分数计算。

| 任务 | 指标 | 基线 | 第一轮 | 第二轮 | 最佳提升 |
| --- | --- | ---: | ---: | ---: | ---: |
| TIGER | NDCG@10 | 0.017183 | **0.019286** | 0.017935 | +0.002103 |
| HSTU | NDCG@10 | 0.065510 | **0.065875** | 0.063410 | +0.000366 |
| IntSR | Macro NDCG@10 | 0.038878 | 0.040694 | **0.042876** | +0.003998 |
| WuKong | AUC | 0.961729 | **0.961987** | 0.961979 | +0.000257 |
| RankMixer | AUC | 0.748957 | 0.754015 | **0.759817** | +0.010859 |
| OneTrans | Click AUC | 0.537011 | **0.586252** | 0.469821 | +0.049241 |

表中为离线**公开验证集**成绩，与 AutoRSE 隐藏测试榜单分开统计。IntSR 对搜索和推荐的 NDCG@10 取等权平均。OneTrans 使用验证集前 204,800 条记录。六项实验使用同一份冻结源码（SHA-256 前缀 `626df1c29aa1`）和 `deepseek-v4.1-flash`，重跑结果可能不同。

<details>
<summary><strong>这批实验花了多少资源？验证了什么？</strong></summary>

六项任务合计发起 **1,290 次 API 请求**，消耗 **4,937 万个 Token**，累计耗时 **527 分钟**。第 06–08 步的仓库分析、代码实现、训练及相应检查占 Token 总量的 92.1%。

![实验耗时分布、多轮上下文增长，以及八个论文示例选择扩展的步骤。](assets/readme/profile.png)

六项任务合计留下了 28 个内置研究方法的执行记录。正式实验的意图与机制检查共 13 项通过、1 项未通过、4 项检查程序报错。覆盖记录可以确认方法执行过，单项方法的收益仍需对照实验判断。

</details>

## 框架设计

![提议、执行和自进化三阶段的 13 个步骤，以及共享运行服务与可选的短训筛选。](assets/readme/workflow.png)

| 阶段 | 步骤 | 内置方法数 | 交付内容 |
| --- | --- | ---: | --- |
| [提议](src/openrse/proposal/methods/) | 01–05 | 13 | 包含假设、修改目标、预算与检查条件的实验计划 |
| [执行](src/openrse/execution/methods/) | 06–10 | 6 | 候选代码、验证指标、检查结果与分析 |
| [自进化](src/openrse/evolution/methods/) | 11–13 | 9 | 下一轮可复用的经验与策略更新 |

**跨轮更新分为两层。** 推荐系统层由默认搜索策略保留符合条件的最优方案。研究方法层可以更新记忆、选择统计、研究规则或提案评分模型。即使某个候选落选，它的实验结果也能指导下一轮提议。

![推荐系统与研究方法分别更新，各轮候选均遵循同一评测协议。](assets/readme/evolution.png)

### 替换一个方法

`methods` 决定每个步骤使用的研究方法。`harnesses` 为支持的实例选择结构化模型调用（`direct_llm`）或有预算限制的代码探索循环（`mini_swe`）。程序型步骤直接执行 Python。第 02、10、11、12、13 步可以让多个方法处理相同的输入，再合并各自产出。

以 HSTU 为例，将 [hstu_beauty.yaml](configs/tasks/hstu_beauty.yaml) 复制为 `configs/tasks/hstu_probe.yaml`。按下面的差异修改副本，让两个候选先进行短训。其他配置保持不变。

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

新筛选器用 Python 排序实测分数，因此需要删除原来的 `model_estimate` 执行配置。HSTU 每个候选的短训默认上限为 [20 次优化器更新](src/openrse/tasks/autorse/execution.py)。只有正式评测成绩参与最优方案的更新。先检查新配置。

```sh
openrse methods --config configs/tasks/hstu_beauty.yaml
openrse run --config configs/tasks/hstu_probe.yaml --plan
```

去掉 `--plan` 就会运行实验。若要公平比较两种筛选方法，请再复制一份原模板作为对照，也将 `proposal_count` 设为 `2`。

## 论文示例

八个独立脚本将不同论文的研究策略适配到 HSTU / Amazon Beauty。每个脚本在自己的注册表中加入扩展，其余步骤复用内置实现。上面的六任务成绩来自内置流程。

| 示例 | 重点机制 | 示例 | 重点机制 |
| --- | --- | --- | --- |
| [TBye](examples/run_tbye.py) | 等预算短训筛选 | [RecHarness](examples/run_recharness.py) | 分组实验与反馈路由 |
| [RecRSI](examples/run_recrsi.py) | 从源码构建机制假设 | [DualEvolve](examples/run_dualevolve.py) | 研究分支与规则更新 |
| [EvoRec](examples/run_evorec.py) | 可复用研究技能 | [VirtualMLE](examples/run_virtualmle.py) | 实验与会话记忆 |
| [SERS](examples/run_sers.py) | 专家提案与排序 | [Self-EvolveRec](examples/run_self_evolverec.py) | 模型与诊断工具配对 |

建议从 [Try Before You Evolve](examples/run_tbye.py) 读起。它扩展方案生成和筛选，添加跨轮晋升策略，复用其余 11 步。`--check` 只做离线配置检查，去掉该参数会启动真实实验。可编辑脚本内的 `TASK`，或用 `--model` 覆盖模型。

```sh
python examples/run_tbye.py --check
```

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

三个阶段的目录结构一致。`flow.py` 编排步骤，`steps.py` 调用方法并校验结果，`interfaces.py` 定义输入和输出，`methods/` 存放具体实现。新增步骤方法或搜索策略可参考 [MethodRegistry](src/openrse/methods.py)。新增基准任务则通过[任务适配器](src/openrse/tasks/base.py)接入数据、执行与评分协议。

### 查看与恢复实验

按任务名启动的实验可先查看 `runs/<id>/acceptance.json`。`final/report.md` 保存研究结论，`final/summary.json` 保存指标，`rounds/` 保留逐轮计划、源码改动与评测记录。将下方 `RUN_ID` 换成实际运行目录名。

```sh
openrse inspect --run-dir runs/RUN_ID
openrse resume --run-dir runs/RUN_ID
```

`resume` 用于恢复中断的实验，需要沿用原有代码、配置和执行环境。恢复时保留已消耗的预算记录。

## 许可证

OpenRSE 自有代码采用 [Apache 2.0](LICENSE)。上游代码、数据与权重遵循[各自的使用条款](THIRD_PARTY.md)。
