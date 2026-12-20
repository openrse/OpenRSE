# SERS 与 Self-EvolveRec 在 OpenRSE 中的实现

两篇论文的核心机制都已在 HSTU–Beauty 上运行。成绩、命令和验证边界见[SERS 案例](05_SERS_按提案类型规划与两轮实跑.md)和[Self-EvolveRec 案例](03_Self-EvolveRec_direct_llm两轮实跑与补验.md)。

第 5 步新增 `sers_specialist_plan`。结构提案调用 `model_plan`，优化器与目标加权提案调用 `training_plan`。这是 OpenRSE 的实现选择。SERS 的论文机制、候选池和排名规则保持不变。见[新版规划案例](05_SERS_按提案类型规划与两轮实跑.md)。

| 论文（`paper_slug`） | 本次新增的任务配置与 `scenario.task_id` | 本次新增的跨轮策略（`search_policy`） |
|---|---|---|
| [Self-Evolving Recommendation System](https://arxiv.org/html/2602.10226v3#S4.SS2)（`sers`） | [hstu_sers.yaml](../configs/tasks/hstu_sers.yaml) · `hstu-sers` | `sers_journal_pool` 管理历史候选、正式名额、留任与退出。 |
| [Self-EvolveRec](https://arxiv.org/html/2602.12612v3#S3)（`self_evolverec`） | [hstu_self_evolverec.yaml](../configs/tasks/hstu_self_evolverec.yaml) · `hstu-self-evolverec` | `self_evolverec_pairs` 选父模型并取出配套的诊断工具和反馈。 |

## 13 步中的新增与复用

**新增 12 个步骤方法、2 个跨轮策略。** 两篇都沿用按正式验证成绩更新最佳模型的规则。

**新增** 指本次编写的方法。**新增适配** 指为 HSTU–Beauty 离线筛选编写的方法，也计入新增。复用指 OpenRSE 已有方法。

| 阶段与步骤 | SERS · 新增 6 个步骤方法 | Self-EvolveRec · 新增 6 个步骤方法 |
|---|---|---|
| 提议 1 · 限定改动范围 `resolve_scope` | 复用 `constrained` | 复用 `constrained` |
| 2 · 检索依据 `retrieve_knowledge` | 复用 `task_diagnostics`、`historical_experience` | **新增** `self_evolverec_retrieval`，根据父模型的 SIM、DIAG 反馈检索文献。 |
| 3 · 生成方案 `generate_proposals` | **新增** `sers_specialists`，按优化器、结构、训练目标分别提案。 | **新增** `self_evolverec_proposal`，根据反馈和文献提出改动及验证办法。 |
| 4 · 选择方案 `select_proposal` | **新增** `sers_journal_ranking`，按短训和历史成绩给新旧候选排名。 | 复用 `model_estimate` |
| 5 · 制定实施计划 `build_plan` | **新增** `sers_specialist_plan`，按提案类型复用两种规划器 | 复用 `model_plan` |
| 执行 6 · 分析代码仓库 `analyze_repository` | 复用 `default` | 复用 `default` |
| 7 · 改代码并检查 `implement_and_check` | 复用 `intent_verification` | 复用 `intent_verification` |
| 8 · 训练与机制检查 `run_training` | 复用 `mechanism_verification` | 复用 `mechanism_verification` |
| 9 · 评分 `evaluate` | **新增适配** `sers_inner_screen`，用训练留出集给短训候选评分。正式评分复用 `fixed_protocol`。 | **新增** `self_evolverec_diagnostic_evaluation`，根据实际代码改动确定本轮诊断规则。正式评分复用 `fixed_protocol`。 |
| 10 · 分析结果 `analyze_result` | **新增适配** `sers_screen_analysis`，区分短训证据和正式结果。正式分析复用 `effect_analysis`、`hypothesis_analysis`。 | 复用 `effect_analysis`。**新增** `self_evolverec_sim` 模拟用户反应。**新增** `self_evolverec_diag` 定量诊断模型，并结合 SIM 解释结果。 |
| 自进化 11 · 选取证据 `select_evidence` | 复用 `result_feedback`、`process_feedback` | 复用 `result_feedback`、`process_feedback` |
| 12 · 提炼经验 `distill_experience` | 复用 `facts_only` | 复用 `facts_only` |
| 13 · 更新记录 `apply_update` | 复用 `context_memory`。**新增** `sers_journal`，记录候选、入选理由和正式成绩。 | 复用 `context_memory`。**新增** `self_evolverec_pair_archive`，配对保存模型、工具和反馈。 |

## 实现文件与注册参数

**新增 11 个实现文件。** 其中 7 个直接提供方法或策略，路径相对 `src/openrse/`。

| 新增实现文件 | 对应步骤与实现类 | 注册能力与配置 |
|---|---|---|
| `proposal/methods/sers.py` | 3 · `SpecialistProposals`，4 · `JournalRanking`，5 · `SpecialistPlan` | 均为 `reason`，排名读取 `RankingOptions` |
| `execution/methods/sers.py` | 9 · `InnerScreen`，10 · `ScreenAnalysis` | 评分为 `program`，读取 `ScreenOptions`。分析为 `reason`，计入反馈预算。 |
| `evolution/methods/sers.py` | 13 · `JournalUpdater`，跨轮策略 `JournalPoolPolicy` | 更新为 `program`，策略单独注册 |
| `proposal/methods/self_evolverec.py` | 2 · `FeedbackRetrieval`，3 · `DirectionalProposal` | 均为 `reason` |
| `execution/methods/self_evolverec_design.py` | 9 · `DiagnosticEvaluation` | `reason`，通过 `PairOptions` 注册共享选项 |
| `execution/methods/self_evolverec.py` | 10 · `UserSimulation`（SIM）、`CheckpointDiagnosis`（DIAG） | 均为 `reason`，计入反馈预算 |
| `evolution/methods/self_evolverec.py` | 13 · `PairArchive`，跨轮策略 `PairSearchPolicy` | 更新为 `program`，策略单独注册 |

**另增 4 个辅助文件。** 两篇共用 `sequence_checkpoint.py` 和 `sequence_observer.py` 加载模型、计算观测值。Self-EvolveRec 用 `self_evolverec_metrics.py` 处理诊断表达式，用 `self_evolverec_literature.py` 检索文献。

**修改 3 个原有注册入口。** 各阶段的 `methods/__init__.py` 声明方法能力与校验器，用 `register_policy()` 注册跨轮策略。`services.method_config()` 读取已校验的配置。

**复用边界。** 没有论文级互斥规则。SERS 全池排名依赖短训评分凭据和对应搜索策略。当前配对校验器按注册名检查 SIM、DIAG、评估和归档方法，要求先 SIM 后 DIAG。换一个能提供同类数据的方法时，仍可能需要适配该校验器。源码路径从 `editable_files()` 和 `source_layout()` 获取。默认检查点观测要求兼容 `query`、`score_hidden` 等序列接口，换任务时要重新确认数据与模型接口。

原有代码仅在各模块的注册入口增加声明。方法专属参数放入 `method_configs`。代理从适配器获取可修改文件及受保护范围。检查点加载符号和样本数由 YAML 指定。没有修改主干调度、预算、契约、执行流程或任务文件。方法内嵌短提示与文献摘要，没有新增单独的知识或提示词资源。

## SERS 的短训筛选与正式实验

三个专门的代理分别研究优化器、模型结构和训练目标。目标代理只能对训练数据的限定视图做只读聚合查询。各新增候选按相同预算短训。评分插件从训练投影取出留出标签，向 CPU 预测进程隐藏标签。评分时先用全量商品分数计算负对数似然损失，再屏蔽已经出现过的商品，计算前十名的排序分数。

### 每轮一个正式名额

以论文 v3 第 4.2 节为准。示例仅设一个正式实验名额（K = 1）。`sers_journal_pool.prepare_round` 把合格历史候选的名额加到当轮清单长度中。第 3 步仍只生成 3 个新方案，同时附上冻结的旧提议。第 4 步只对新方案做常规短训，再让代理结合短训指标和历次正式结果，从全池选出第一名。短训失败或最近正式训练失败的候选不参与排名。若短训报告成功却缺少所配置的指标，则明确报错。

| 排名结果 | 本机离线处理 |
|---|---|
| 本轮新方案胜出 | 复用本轮短训代码，按主干正式协议训练 |
| 往轮方案首次胜出 | 核验原提议、父模型、协议、源码和产物。按当前父模型重建原代码，单独执行一次 `probe-<轮次>-review`。源码摘要、设置及检查通过后再正式训练 |
| 当前方案留任 | 核验并引用已有正式实验，不新建训练任务或分数 |
| 方案退出或重新入选 | 新候选正式测量成功后，原方案释放名额，保留记录。退出后再次入选通常走复核与正式训练。如果它恰为当前冠军，则核验并复用已有实验 |

复核共享当轮短训预算。代码代理根据当前父模型到原候选的差异重建源码。若代码无法精确还原或检查未通过，禁止晋升。原候选的记录不覆盖，复核和新测量另留出处。若没有可用的新方案，历史候选仍有资格入选。

**实验名额与历史最佳模型。** `settle_trial` 在反思前确定在选方案和退出名单，并沿用主干的冠军更新规则。低于冠军的候选可以占据当前名额，冠军保持不变。失败不会让原方案提前退出。`experiment-journal.json` 记录每轮的 `pool`、`selected`、`origin_round`、`action`、`reuse_formal`、`review` 与 `settlement`。

### 更换正式指标或短训指标

正式结果、基线和慢循环提示词读取同一组 `scenario.metric` 与 `scenario.direction`。实验日志保留每次正式成绩的指标名称和方向。`max` 表示越高越好，`min` 表示越低越好。更换指标时新建运行，避免混用旧成绩。

下表说明 HSTU 示例配置的分工。

| 用途 | 默认指标 | 如何调整 |
|---|---|---|
| 正式成绩、基线和冠军比较 | NDCG@10，越高越好 | 配置任务的 `metric` 和 `direction` |
| 优化器与结构代理的短训 | `inner_validation_nll`，越低越好 | 在 `method_configs.sers_journal_ranking` 里分别配置 `optimizer`、`architecture` |
| 训练目标代理的短训 | 根据任务的正式指标，在训练留出集上计算 | `reward: null` 跟随任务，也可显式指定其他适用的代理指标 |

以下片段仅适用于评分程序能返回 `auc` 和 `probe_loss` 的任务。

```yaml
scenario:
  metric: auc
  direction: max
method_configs:
  sers_journal_ranking:
    optimizer: {metric: probe_loss, direction: min}
    architecture: {metric: probe_loss, direction: min}
    reward: null
```

任一角色设为 `null` 都会跟随任务指标。框架要求每次评分返回任务主指标。成功的短训还必须提供对应角色的指标。组内排序按该角色的指标和方向执行，最终由代理综合历史证据选择候选。冠军仅根据正式成绩确定。

**评分程序的要求。** 排名方法允许主干注册表里其他声明 `probe_evaluation_view = "training_inner_holdout"` 的评分方法。程序必须使用训练期间留出的样本，并在短训产物中写入带有该视图名称、协议、短训类型及源码摘要的 `protocol.json`。排名前核验凭据和指标，复核时再次校验。凭据检查不能替代对评分实现和数据切分的审查。默认的序列评分程序仍需要序列历史、检查点和模型预测接口。换一类任务可能还要适配训练数据查询、推理和正式评测。仅修改指标名称无法让原任务自动算出 AUC。

**离线验证。** 用模拟响应和模拟成绩，分别以 AUC 最大化、Log Loss 最小化验证四轮选择、历史复核、留任、退出和冠军结算。早期固定规划器案例另用 9 份预测回算 Recall@10 与未命中率，保留原决策。详见[正式运行案例](02_HSTU-Beauty_两篇论文实跑汇总.md)。尚未在 AUC 或 Log Loss 任务上进行真实训练。

### 四轮离线测试案例

模型响应、训练和评分使用测试替身。候选清单校验、执行交接、源码和产物校验、冠军结算及经验更新使用框架实现。下表是指定决策的测试案例。

| 轮次 | 排名池 | 选中方案 | 新短训 | 额外复核短训 | 新正式训练 |
|---|---:|---|---:|---:|---:|
| 1 | 3 | 第 1 轮训练目标方案 | 3 | 0 | 1 |
| 2 | 6 | 第 1 轮结构方案首次胜出 | 3 | 1 | 1 |
| 3 | 9 | 结构方案留任 | 3 | 0 | 0 |
| 4 | 12 | 训练目标方案重新入选 | 3 | 1 | 1 |

### 待主干确认的留任接口

主干暂缺“选择成功，本轮无需新正式训练”的返回类型。插件用 `NoNewFormalTraining` 进入 `SearchPolicy.on_no_proposal`。经验更新需要同轮证据，因此取一份本轮真实短训结果，正式成绩仍指向旧记录。若本轮连一份短训结果都没有，控制器会停止。工作台可能将选择标为失败，汇总也可能显示 `partial`。只有同时看到 `reuse_formal` 指向已有实验、`settlement.active` 为选中方案且 `new_formal_measurement=false`，才表示该轮已完成复用结算。建议主干显式支持留任状态和原实验引用，统一处理展示、恢复与计数。

离线适配未接入线上流量。留任时不会获得新的线上指标，退出仅释放逻辑名额。该实验不验证奖励信号与真实参与度的相关性。

## Self-EvolveRec 的反馈与诊断更新

每个提案对应一个版本。`method_configs.self_evolverec.max_planned_files` 默认限 1 个主要文件，DIAG 可[跨文件](04_Self-EvolveRec_诊断更新与跨轮反馈验证.md#跨文件案例)检查实际改动。

1. 选父模型，用其 SIM、DIAG 和正式成绩检索文献、规划改动，再改码训练。
2. 为复用主干检查，诊断规则从训练前改为训练后、正式评分前按代码差异更新。用相同历史、负例和指标比较父子模型，保存 `sim.json`、`diag.json`。
3. `settle_trial` 按正式成绩更新冠军。`apply_update` 再归档模型、规则和反馈，失败不撤销晋升。`feedback_trace.json` 记录样本分组、实测值、理由、代码差异和新指标。

### 父模型怎么分组和抽样？

默认 `parent_policy: paper` 参考[作者配置](https://github.com/Sein-Kim/self_evolverec/blob/edeff0126f237483e2d30651b5179eaea0b0ad22/configs/config_baseline.yaml#L31-L38)与[抽样逻辑](https://github.com/Sein-Kim/self_evolverec/blob/edeff0126f237483e2d30651b5179eaea0b0ad22/database2.py#L654-L732)。用正式指标替代 `combined_score` 排名。

**按轮次分组。** 容量 25，每 8 轮换组。1–8 轮属 A，9–16 属 B，17–24 属 C，25 起回到 A。新版本归当前组，即使父模型来自别组。

| 概率 | 抽样范围 |
|---|---|
| 20% | 当前组 |
| 70% | 本组精英。若无，从全部精英（最多 5 个）中选 |
| 10% | 全部候选 |

`parent.json` 记录种子、组别、抽样方式、名单和结果，可重现。

**为什么还要迁移？** 各组可沿不同改法探索。全局抽样不改分组名单。例如，迁移把 A 组优秀版本也加入 B 组，B 组在本组抽样时也能选它，反馈也随之保留。

**为什么迁移只做离线测试？** 组内每完整归档一个新版本算一代。三组中最高代数每增 5 才迁移。实跑仅两轮，都在 A 组。第 2 轮三种名单相同，从精英池抽中第 1 轮模型并沿用其反馈。[离线测试](../tests/test_self_evolverec_parent_sampling.py)模拟多轮，检查迁移时机和模型引用，未验证迁移收益。

### 待主干确认的动态诊断接口

插件用 `CapabilityUpdate` 发布诊断规则和结果，从 `ResearchContext.capabilities` 读取父模型的诊断。主干 `segment_diagnostics` 仍用固定规则。

**请维护者确认**能否统一指标定义、所需数据和模型版本校验，供其他方法复用。

### 实现与验证范围

**DIAG 可用已有数据自动设计新指标**，比如衡量推荐商品有多相似。要看某层的注意力权重，还得先写代码采集。

**改完模型后，模拟用户更满意了吗？** 这次我们用 SIM 的反馈指导模型改动。[论文表 2](https://arxiv.org/html/2602.12612v3#S4.SS1)还用 Agent4Rec 和 PUB，让另一批没参与模型优化的模拟用户评价推荐结果。我们这次没做这一步，所以还不能判断满意度有没有提高。

## 验收与已有案例

### 新版离线检查

```bash
python -m pytest -q
openrse run --config configs/tasks/hstu_sers.yaml --plan
openrse doctor --config configs/tasks/hstu_sers.yaml
openrse run --config configs/tasks/hstu_self_evolverec.yaml --plan
openrse doctor --config configs/tasks/hstu_self_evolverec.yaml
```

**离线结果。** 57 项通过。新 wheel 安装到空目录，复用已有依赖环境。两份公开配置及两份实跑配置的 `--plan`、`doctor` 均通过，六份内置任务的 `--plan` 均通过。训练依赖另装时，给 `doctor` 加上 `--task-python "$TASK_PYTHON"`。仓库测试还模拟了经验提炼超时，两种策略均保留已晋升的冠军。见[新版核查](evidence/SERS_按提案类型规划与两轮实跑数据.json)和[前次核查](evidence/两篇论文_PR验收清单核查.json)。

测试覆盖原有 6 份和新增 2 份配置、新方法在两种代理模式下的调用与响应解析、异常候选、排序和损失、非法配置和诊断表达式、工具篡改、父模型选择及归档失败后冠军保留。测试使用模拟响应。主干此版本未提供指南列出的 `scripts/verify.py`，此项待维护者提供。

测试入口为 `tests/test_sers_self_evolverec.py` 和 `tests/test_self_evolverec_parent_sampling.py`。公开示例放在 `configs/tasks/`，工作台可按两个任务 ID 扫描。主干自动准备任务时可能按照数据集重设 ID。正式案例使用已准备好的任务清单，保留各自的任务 ID。
