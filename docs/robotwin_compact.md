# RoboTwin Compact 工具接口

`robotwin_compact` 用于评测。它沿用 RoboTwin 的环境、LingBot、任务清单和成功判定，
把重复出现在工具参数里的路径和任务描述交给运行时填写。探索和记忆发布用 `robotwin`。

## 调用示例

```python
read_memory(ref="guide")
view_env_state()
read_memory(ref="task_info")
read_memory(ref="task_recipe")
lingbot_act(chunks=2)
```

`read_memory` 的可用引用由当前任务和记忆目录决定。

| ref | 来源 |
|---|---|
| `guide` | RoboTwin 指南。返回前会替换旧的工具说明 |
| `task_info` | `task-specific/<reference_tag>.json` |
| `task_recipe` | `task-specific/<reference_tag>_recipe.jsonl` |
| `memory_index` | `MEMORY.md` |
| 如 `grasp_and_hold` | `global/` 下同名的 Markdown 文件 |

引用可带 `global/` 前缀或 `.md` 后缀。未知引用会返回 `available_refs`，
已登记但无法读取的文件会返回错误。正文最长 40,000 个字符，截断处有标记。
旧配方中的路径和提示词只作参考。评测时以当前工具定义为准。

`lingbot_act` 只接受 `chunks`（1 到 3）。运行时使用本局完整任务描述，
每个 chunk 的 `use_length` 为 50。成功、环境终止或步数用尽时可能提前返回。
返回值省去 `prompt`、`agent_prompt_ignored` 和 `ignored_agent_prompt`。

Compact 隐藏 `read_text_file` 和 `list_dir`。API planner 仍可用 `read_image` 查看图像。
`write_text_file` 仍受记忆目录的只读限制。协同评测会单独从 GPT 记忆生成
`gpt-memory/` 下的说明，提供给云端模型。

## 与标准接口做配对评测

先按[实验入口](../scripts/README.md)准备规则、两份记忆、模型服务和环境变量。
在仓库根目录执行以下命令。先用 `--task-limit 1` 检查一项任务，再用完整清单。
每轮使用独立目录。同一目录内，已有环境判定的成功局和失败局都会保留，缺少判定的局会补跑。

```bash
for repeat in 1 2; do
  for variant in standard compact; do
    flags=()
    if [ "$variant" = compact ]; then flags+=(--compact); fi
    scripts/race_paper.sh python scripts/ecc_robotwin/run_collab_eval.py \
      "$OUT/$variant-$repeat" "$OUT/rules" "$OUT/memory" "$GPT_MEMORY" \
      --assets-path "$ASSETS" --model-path "$LINGBOT" \
      --worker-base-url "$INFINI_BASE_URL" --senior-base-url "$RPENT_BASE_URL" \
      --gpus 0,1 --workers-per-gpu 5 --entry-indexes 2,3 "${flags[@]}"
  done
done
```

- 两组共用规则、记忆快照、任务索引和超时。每组每轮 50 个任务 × 2 个索引，共 100 局。
  索引从 0 开始，各任务的 seed 见 [demo_randomized.json](../robots/robotwin/eval/demo_randomized.json)。
- `--timeout-s` 控制 planner 和工具预算，`--subprocess-timeout-s` 限制整个子进程。
  两者默认均为 1200 秒。后者包含启动耗时，可能先到期。
- 兼容命令 `run_compact_eval.py` 等价于 `run_collab_eval.py --compact`。
  单局可用 `run_compact_eval_episode.sh`，参数见[共享启动脚本](../scripts/ecc_robotwin/run_collab_eval_episode.sh)。

## 核对结果

批次目录含 `batch.json`、`status.json` 和 `summary.json`。
每局在 `<task>_entry<index>_s<seed>/` 下，按任务、索引、seed 和重复轮次配对。

1. 看 `result.json` 的 `worker_model`、`rule`、`tool_variant`。
   Compact 的标识是 `compact_memory_ref_chunks`。任务成功以 `states.json` 中的
   `episode_status.eval_success` 为准。缺失环境记录时先查 `stdout.log` 和超时标记。
2. 在 `transcript_*.json` 中检查 `read_memory` 的短引用和 `lingbot_act` 的参数。
   单独统计 Qwen 的输入与输出 token，说明是否只计算两组都成功的局。
3. 在 `escalation.jsonl` 中核对首次 `plan`。开启云端规划后，成功读到记忆并观察环境
   即可触发。标准接口使用 `read_text_file`，Compact 使用 `read_memory`。
   两组都有第六次请求的兜底。旧实现只识别前者，可能推迟 Compact 的首次规划。

## 旧版单轮记录

以下数值来自旧版 Qwen3.6-27B 的 100 局记录，使用索引 2、3 和 1200 秒超时。
该批次早于首次规划触发条件的修正。另一轮 Compact 成功 50 局。
这些记录不能单独说明接口变化对成功率或延迟的影响。

| 指标 | K8/K4 对照 | Compact | 变化 |
|---|---:|---:|---:|
| 成功数 | 57/100 | 56/100 | -1 |
| 成功率 | 57.0% | 56.0% | -1.0 pp |
| 成功 episode 平均 GPT 调用 | 0.684 | 0.482 | -29.5% |
| 成功 episode 平均耗时 | 408.3 s | 382.2 s | -6.4% |
| timeout | 41 | 30 | -11 |
| GPT 调用总数 | 172 | 129 | -25.0% |

同一任务、索引和 seed 下，两组都成功 47 局，仅 Compact 成功 9 局，
仅对照成功 10 局，两组都失败 34 局。下表只统计共同成功的 47 对中 Qwen 的用量。

| 指标 | K8/K4 对照 | Compact | 变化 |
|---|---:|---:|---:|
| 输出 token / episode | 1337.5 | 974.7 | -27.1% |
| 输出 token / turn | 176.1 | 125.2 | -28.9% |
| 输入 token / episode | 132920.5 | 118575.9 | -10.8% |
| 输出 token 中位数 / episode | 1141 | 914 | -19.9% |

## 代码位置

- [工具注册、引用解析与动作](../robots/robotwin_compact/toolkit.py)
- [提示词](../robots/robotwin_compact/prompts.py)和[模式限制](../robots/robotwin_compact/robot_spec.py)
- [规划触发](../rpent/planner/escalation.py)和[协同评测](../scripts/ecc_robotwin/run_collab_eval.py)
