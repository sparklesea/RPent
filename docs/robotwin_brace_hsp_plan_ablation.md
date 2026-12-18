# RoboTwin 重规划对照与随机搜索

先按[主实验说明](../scripts/README.md#robotwin)准备服务、环境变量和记忆。
以下命令从仓库根目录执行，使用 Qwen3.8-27B（none）和 GPT-6 Astra（high）。
每张卡启动一个共享 LingBot 服务，默认每卡并发 5 局。

任务索引见[场景清单](../robots/robotwin/eval/demo_randomized.json)。
索引 0 用于探索，1 用于搜索。评测用 2、3，各重复两次，每个方法共 50 × 2 × 2 = 200 局。
重复轮次分目录保存，所有方法共用同一份任务记忆。

```bash
tw=scripts/ecc_robotwin
assets=(--assets-path "$ASSETS" --model-path "$LINGBOT")
endpoints=(--worker-base-url "$INFINI_BASE_URL" --senior-base-url "$RPENT_BASE_URL")
memory=(--qwen-memory-dir "$OUT/memory" --gpt-memory-source "$GPT_MEMORY")
```

## BRACE 和 HSP-Plan

这里的 BRACE 采用工具错误、运动停滞和周期检查三种触发条件，HSP-Plan 采用定时重规划。
这两个 RoboTwin 消融入口只实现了各自的部分机制。RoboCasa 的完整对照入口见[运行说明](../scripts/ecc_robocasa/README.md)。

两个对照都跳过规则搜索。Qwen 读取本地任务记忆，GPT 在规划时另读
`gpt-memory/<task>.md`。两者共享对话历史。GPT 只返回文字时，
Qwen 会立即根据它的建议调用工具，这次请求计入下一次周期检查。

| 入口 | 初始规划后的云端介入条件 | 默认预算 |
|---|---|---|
| [BRACE](../scripts/ecc_robotwin/rpent_brace.py) | 连续 4 次工具出错，或最近 4 帧末端相对首帧最大位移小于 1 cm，或已请求 Qwen 8 次。另允许复核 1 次放弃请求 | 进程 1200 秒，规划和工具各 1140 秒，留 60 秒清理 |
| [HSP-Plan](../scripts/ecc_robotwin/rpent_plan_timed.py) | 每过 600 秒，在下一次请求时重规划。设 `--replan-interval-s 0` 只做初始规划 | 进程、规划和工具均为 1200 秒 |

```bash
for repeat in 1 2; do
  for method in brace plan_timed; do
    python "$tw/run_${method}_eval.py" "$OUT/$method-$repeat" \
      "${memory[@]}" "${assets[@]}" "${endpoints[@]}" --entry-indexes 2,3
  done
done
```

两组都用环境的 `eval_success` 计算成功率。BRACE 另报 `clean_success`，
要求环境成功、进程正常退出且 `finish` 返回成功。通过 `escalation.jsonl` 的
`role` 和 `reason` 可区分定时重规划、周期检查与工具错误。

## 随机搜索

[随机入口](../scripts/ecc_robotwin/run_ecc_stage2_random.py)在规划开关、
K ∈ {8, 4} 和 N ∈ {4, 3, 2} 组成的 12 个配置中留出兜底项。
按随机种子、任务名和场景 seed 从其余 11 项中无放回抽取 5 项，
第 6 项固定为开启 GPT 规划、K=4、N=2。首次成功即停止，全部失败时采用兜底项。

主搜索和随机搜索都通过 `scripts/race_paper.sh` 启动，并使用相同的评测入口。
直接运行旧命令会保留默认的 20% 云端占比限制、停滞干预和放弃复核，
会同时改变搜索顺序和路由行为。

```bash
scripts/race_paper.sh python "$tw/run_ecc_stage2_random.py" \
  "$OUT/random-search" "$OUT/random-rules" "$OUT/memory" \
  "${assets[@]}" "${endpoints[@]}" --entry-index 1 --random-seed 0
for repeat in 1 2; do
  scripts/race_paper.sh python "$tw/run_collab_eval.py" "$OUT/random-test-$repeat" \
    "$OUT/random-rules" "$OUT/memory" "$GPT_MEMORY" \
    "${assets[@]}" "${endpoints[@]}" --entry-indexes 2,3
done
```

每项任务的规则文件记录 `routing`、`search_order`、`attempted_configs` 和
`history`。搜索成本可看 `average_configs_per_task` 和按脚本费率估算的 GPT 费用。
`solved_in_search` 仅表示搜索场景是否成功。比较最终成功率前，先确认两轮评测
`summary.json` 的 `pending_count` 均为 0，再按任务、索引和轮次配对。
