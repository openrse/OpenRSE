# RecHarness / VirtualMLE 方法接入

基于 `PAPER_METHOD_GUIDELINES.md` 接入 6 个原子方法和 1 个 `SearchPolicy`。方法实现仅位于 Proposal / Evolution 的 `methods/`；训练与固定评测复用 Execution，原有 28 项基础实例与六份任务配置保留。

## 命名与运行入口

| paper_slug | 配置（相对仓库根目录） | scenario.task_id |
| --- | --- | --- |
| recharness | configs/tasks/hstu_recharness.yaml | hstu-recharness |
| virtualmle | configs/tasks/hstu_virtualmle.yaml | hstu-virtualmle |

```sh
python scripts/verify.py
python -m pytest -q
openrse run --config configs/tasks/hstu_recharness.yaml --plan
openrse doctor --config configs/tasks/hstu_recharness.yaml
openrse run --config configs/tasks/hstu_recharness.yaml
openrse run --config configs/tasks/hstu_virtualmle.yaml
```

按 README 安装框架、任务及 Agent 依赖，并配置自己的服务凭据与任务解释器。示例使用公开模型名 `openai/deepseek-v4.1-flash`，不携带服务商地址或凭据。配置位于工作台现有扫描目录，并由既有 `pyproject.toml` 的 `configs/tasks/*.yaml` 通配规则打包；无新增提示词或知识资源文件。

## 13 步复用与扩展

| 模块 / 步骤 | RecHarness | VirtualMLE |
| --- | --- | --- |
| Proposal / resolve_scope | 复用 open | 复用 open |
| Proposal / retrieve_knowledge | 复用 task_diagnostics + historical_experience | 新增 virtualmle_memory，继承 TaskDiagnostics |
| Proposal / generate_proposals | 新增 recharness_routed，继承 EvidenceReasoningGenerator | 复用 evidence_reasoning |
| Proposal / select_proposal | 新增 recharness_group | 复用 model_estimate |
| Proposal / build_plan | 复用 training_plan；结构方向改选 model_plan | 复用 training_plan |
| Execution / analyze_repository | 复用 default | 复用 default |
| Execution / implement_and_check | 复用 default | 复用 default |
| Execution / run_training | 复用 default | 复用 default |
| Execution / evaluate | 复用 default 固定协议评分 | 复用 default 固定协议评分 |
| Execution / analyze_result | 复用 effect_analysis | 复用 effect_analysis |
| Evolution / select_evidence | 新增 recharness_group_feedback，复用 DefaultEvidenceComposition | 复用 default |
| Evolution / distill_experience | 复用 reflective_summary | 新增 virtualmle_reflection |
| Evolution / apply_update | 复用 context_memory | 新增 virtualmle_memory |
| 跨轮搜索 | 新增 recharness SearchPolicy | 复用 default/greedy，也可与 recharness 混搭 |

新增类在对应 `methods/__init__.py` 自包含注册。4 个会调用 LLM 的方法均声明 `capability="reason"`，支持 `direct_llm` / `mini_swe`；反思方法声明 `budget_group="feedback"`。两个纯程序方法声明 `program`。类型化配置、参数与依赖检查随注册声明，不修改 AppConfig 顶层字段或核心控制流。

## RecHarness

参数位于 `method_configs.recharness`：`arms`、`stagnation_window`、`stagnation_threshold`、`retune_rounds`、`jump_margin`。各方向包含 `arm_id`、`instruction`、`domain`（training / model）与 `jump`。独立示例配置提供 optimization / regularization / objective 三个训练方向，每组选择两个，使后验能影响方向子集；与 training_plan 对齐。短训 Case 采用两个方向控制验收成本，类型默认值也提供这两个最小方向。

单独使用 `generate_proposals.recharness_routed` 时，可用同名 `method_configs` 键覆盖共享参数。生成器通过 `services.method_config()` 解析一次，采样与方向条件生成使用同一份设置。启用组选择与搜索策略时，仍要求三者配置一致，以保持冻结实验组的授权契约。

Thompson Sampling 使用每方向 Beta 后验，按任务 seed 与轮次冻结路由。在每个选定方向生成一个假设，同父本、同执行预算串行测量候选，失败候选也保留归因。候选归因存入 RunStore，未给 ProposalSpec 增添论文字段。胜者计划通过主干的 `selected_formal_plan` 通道复用，避免再次规划、实现或训练。

`RecHarnessSearchPolicy` 授权冻结的组内正式实验，在 `settle_trial()` 内原子发布方向奖励、分支状态与冠军更新。该阶段在 LLM 反思之前；反思失败或耗尽预算不会撤销已完成的晋升。结算可重放，已处理组不会再次增加后验。下一轮生成会读入最近组的实测反馈与实验摘要。

结构跳跃为可选机制：增加 `domain: model, jump: true` 的方向并选择 model_plan。当前支持一个结构方向和一个临时分支。停滞窗口成立、且剩余轮数足够调优时开放跳跃；临时父本可暂时弱于全局冠军，调优窗口结束后按 jump_margin 接受或回退。启用结构方向需安排足够轮次；默认两轮训练示例不声称覆盖完整跳跃过程。

路由、组选择和搜索策略共享数据契约，因此组选择要求 recharness 策略与路由生成器。普通记忆检索、反思和更新不要求按论文成套使用。训练资源限制包含 None 所代表的无限制，规划器不能悄悄缩减训练用户或增加步数上限。

若组选择尚未完成就发生执行/预算错误，控制器会停止并保留执行收据，不把未完成的组当作已结算组。冠军保护回归针对已测完整组之后的反思异常；组内部分完成时的跨步骤恢复行为仍遵循主干执行缓存与预算规则。

## VirtualMLE

参数位于 `method_configs.virtualmle`：`backbone`、`context_tags`、`short_window`、`long_memory_paths`。代码默认 backbone 为 generic，示例显式配置 hstu；不存在 adapter 名称限制。

检索先复用任务诊断，再提供当前 task/protocol 的短期轨迹与适用长期规则。长期规则仅在 backbone 相同、conditions 为当前 context_tags 子集时进入上下文。`long_memory_paths` 应使用用户提供的摘要文件绝对路径，或相对启动工作目录的路径；方法专属路径不由核心 YAML 加载器转换。

每轮反思保留冻结计划、真实指标、失败信息与证据 ID；最后一轮导出带来源任务、来源协议、适用条件和反例的认知摘要。生成 schema 约束允许的证据与标签；发布器再次验证来源，不允许反思改写测量成绩。写入使用主干暂存发布机制，重放不会重复发布轨迹。跨任务导入的是待验证的条件化经验，来源分数不作为目标任务成绩。

`virtualmle_reflection` 与记忆更新器之间需要匹配的类型契约；检索可以单独使用。RecHarness 策略可与 VirtualMLE 检索、反思、记忆更新一起选择，参见测试与机制 Case；无按论文名称写死的互斥。

`distill_experience` 可将 `facts_only` 或 `reflective_summary` 与 `virtualmle_reflection` 组合。选择 `apply_update: virtualmle_memory` 即可：该更新器保留 VirtualMLE 类型轨迹，并复用 `ContextMemoryUpdater` 保存组合产生的事实和普通记忆，合并返回两类能力的收据；两者在框架 `ApplyUpdateStep` 的同一暂存事务中发布，重试不会重复写入。无需再配置 `apply_update.context_memory`，该消费者不能直接接收 VirtualMLE 类型，预检会拒绝重复配置。框架上下文消费者不支持的额外 insight 类型仍明确报错，不会被丢弃。

## 验证与边界

单元测试覆盖正向组实验、失败归因、延迟接受/回退、幂等结算、发布中断、真实控制器中的反思异常/预算耗尽、配置拒绝、跨论文组合、来源校验和两种 harness 调用。离线测试中的模型/任务替身用于确定性测试，真实 API + GPU Case 单独记录于 `docs/cases/`。

这是论文核心研究机制的串行实现，不声称复现论文全部平台、跨数据集收益或完整成绩表。真实短预算 Case 验证新接入路径；历史全量实验继续对应旧控制器版本。

通用接口待补点：现有 `tasks/acceptance.py` 的命名任务收据计数仍按单个 `exp-<round>` / 修订实验推导作用域，尚未覆盖组候选 ID 和组内规划作用域。因此论文配置直接走标准研究运行，不设置 `acceptance.assigned`；机制覆盖由主干保存的方法输入/输出快照、单元测试和 Case 证据核对。主干 summary 也只汇总每轮最终交接的候选，完整组候选需读取插件 group 日志和 Case 表。如需命名验收与摘要统一覆盖组实验，应由主干扩展作用域及汇总契约，本 PR 不修改这些核心文件。六份原有命名任务配置的解析与计数规则保留。

本次[真实 API + GPU Case](cases/recharness_virtualmle.md)记录两轮、基线及四个候选的实测结果，以及上一轮记忆进入下一轮提案生成的输入证据。
