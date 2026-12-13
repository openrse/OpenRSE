# RecHarness + VirtualMLE 真实机制 Case

2026-12-05，在固定任务数据和完整验证集下运行两轮混搭研究。模型为 `openai/deepseek-v4.1-flash`；使用真实模型 API、mini-swe-agent 源码探索/实现，以及本机 CUDA 训练。

```sh
openrse run --config configs/tasks/hstu_recharness_virtualmle_case.yaml --task-python <CUDA-python> --run-dir runs/recharness-virtualmle-case
```

配置位于 [组合短训配置](../../configs/tasks/hstu_recharness_virtualmle_case.yaml)。每次训练最多 1 epoch / 20 optimizer steps，训练用户上限 512；验证集保持固定完整规模。本地绑定资产路径和任务解释器，实际执行限额由 typed execution 固定；提交配置已将短训说明文字与该限额对齐。

| 实验 | 状态 | NDCG@10 | 实际 optimizer steps | 训练用户 |
| --- | --- | --- | --- | --- |
| baseline | success | 0.0005960756953776407 | 2 | 512 |
| rh-001-optimization | success | 0.0006865609226731721 | 2 | 512 |
| rh-001-regularization | success | 0.0007493018792694982 | 2 | 512 |
| rh-002-optimization | success | 0.0006311517431254617 | 2 | 512 |
| rh-002-regularization | success | 0.0006526274626879601 | 2 | 512 |

步级事件：成功 43，失败 0，跳过 0。Agent 提交校验纠错 1 次，包含在原生执行流程中。

## 机制行为证据

- 两轮均在路由后执行同父正式候选组，胜者计划由 selected_formal_plan 复用；每个候选的真实结果、归因与控制参数见 JSON 的 groups / records。
- 共四个组候选加基线，五次原生训练均成功；主干 summary 当前只计入每轮最终交接的两个候选。完整组记录在本 Case 中单独列出，汇总与命名验收的组作用域缺口已在 PR 标明。
- 搜索策略完成两个组的后验结算与冠军判定；processed_groups 与 posterior 记录已处理组和方向后验。冠军在可能失败的 LLM 反思前结算，异常/预算耗尽保护另由真实控制器离线回归验证。
- 第一轮检索到 0 条短期轨迹；第二轮检索到 1 条，提案生成实际输入包含 1 条。对应方法输入 SHA 与输出由主干保存。
- 两轮反思保留来源与真实指标，会话结束导出 4 条带条件、证据与反例的认知规则；不将导入经验中的源任务成绩当作目标任务成绩。

真实 API 调用 213 次，记录 tokens 6322082。其中 167 次未获得完整费用信息，不能将 known_cost 当作总费用。

详细指标、GPU / Python / PyTorch 信息、任务协议、控制器哈希、Git blob、测量与训练收据 SHA，见 [机器可读证据](recharness_virtualmle.json)。原始运行目录、Agent 轨迹和 checkpoint 保留在本地供核对。

本次真实运行对应 JSON 中 `matching_method_code_commit` 指定的代码版本。后续参数覆盖及组合记忆修复由离线回归验证，未重新执行本次真实 API/GPU Case；上述指标和控制器哈希保留原始记录。

## 验证范围

本 Case 是真实短预算机制验收，不代表全训练规模收益或论文成绩表复现。结构跳跃未在该两方向训练 Case 中启用，延迟接受/回退由离线测试覆盖。测试还覆盖发布中断、反思异常和预算耗尽后已测冠军保留、跨论文组合与两种 harness。
