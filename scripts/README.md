# APXInf-RACE simulation runs

The [paper](https://arxiv.org/pdf/2612.20788#page=7) uses a six-rule search (T1),
shared VLA servers (T2) and a shorter RoboTwin tool interface (T3).
The scripts call memory exploration Stage 1 and rule search Stage 2.
Evaluation uses the rules from Stage 2.

| Benchmark | Search | Evaluation | K | GPT-6 Astra effort |
|---|---|---|---|---|
| LIBERO-Pro | seed 0 | seed 1 × 3 | 6, 3 | low |
| RoboCasa365 | seed 11 | seeds 1, 2 × 2 | 12, 6 | high |
| RoboTwin | entry 1 | entries 2, 3 × 2 | 8, 4 | high |

For each K, try worker planning followed by cloud planning with error threshold N = 4.
Then keep cloud planning and the shorter K and try N = 3 and 2. Stop at the first
success and use the last rule if all six fail. K counts worker requests, including
a worker acting immediately after a text-only senior reply.

Run from the repository root with the robot dependencies installed. Use absolute paths.
Export `INFINI_BASE_URL`, `INFINI_API_KEY`, `RPENT_BASE_URL` and `RPENT_API_KEY` in the
calling shell for LIBERO-Pro and RoboTwin. RoboTwin uses explicit endpoint flags first and otherwise reads these variables.
Set `OUT` to a fresh directory for each benchmark, model, routing policy and memory snapshot.
Use the same directory only to resume the same settings.

`scripts/race_paper.sh` sets the worker to `openai-chat:qwen3.8-27b` for one command.
It isolates the three routing controls by disabling stall and give-up interventions
and setting the senior share limit to 1. This is an explicit interpretation of the
routing equations. The model server determines the actual weights and precision.
The scripts cannot establish the settings of historical runs.

Evaluation summaries contain a `paper` section. Table II averages cloud calls,
cloud USD and end-to-end seconds over successful episodes. Table III includes
failures. Success rate uses the full evaluation set. Missing measurements or
incomplete batches produce null averages. For LIBERO-Pro and RoboTwin the
estimated USD rates per million GPT-6 tokens are 10 for uncached input, 1 for
cached input and 50 for output, matching the RoboCasa pricing defaults.
RoboTwin search summaries report `cloud_usd` and cumulative `worker_elapsed_s`.
Random search also reports the original provider estimate as `provider_cost_usd`.

## LIBERO-Pro

Start the shared VLA and SAM3 services on localhost ports 51157 and 56897.
Set `PI05_CHECKPOINT_PATH` and `SAM3_CHECKPOINT_PATH`. Point `MEMORY_DIR` at the
frozen local corpus used for both search and evaluation. An optional
`scripts/ecc/run_ecc_stage1.sh` run also uses seed 0, so record the corpus source.

```bash
export MEMORY_DIR RULES_DIR="$OUT/rules"
scripts/race_paper.sh python scripts/ecc/run_ecc_stage2.py \
  "$OUT/search" "$RULES_DIR" "$MEMORY_DIR"
RUNNER_SCRIPT=run_ecc_rules.sh scripts/race_paper.sh \
  python scripts/ecc/run_escalation_batch80.py "$OUT/test" --seeds 1 --repeats 3
```

For the previous search defaults, call `run_ecc_stage2.py` directly with `--legacy`
(K = 12, 6, seed 2, Qwen3.6). Run evaluation directly too, so the worker comes
from the saved rule. Older rules without a worker field default to Qwen3.6.

For [LIBERO-Pro fast mode](https://arxiv.org/pdf/2612.20788#page=9), set
`RACE_A3B_MODEL` to the served Qwen3.6-35B-A3B ID including provider prefix.
The following evaluation reads the same frozen rules and overrides K only for
the two long (`libero_10_*`) and two goal suites. It leaves the rule files intact.

```bash
export RACE_A3B_MODEL
RUNNER_SCRIPT=run_ecc_rules.sh scripts/race_paper.sh --libero-fast \
  python scripts/ecc/run_escalation_batch80.py "$OUT/test-fast" --seeds 1 --repeats 3
```

The summary counts only the selected cells. A launch that never reached turn 1
stays pending after retries and returns a nonzero batch exit code. Started failures
remain in the denominator. For older correction runs, the standalone rule launcher
still reads `CORR_DIR`. Use a fresh directory when earlier results lack policy metadata.

## RoboTwin

Set `GPT_MEMORY` to the source corpus containing `task-specific/<task>_s0.json`
and its recipe, `ASSETS` to the RoboTwin assets and `LINGBOT` to the model directory.
Entry numbers are zero-based indexes into each task's manifest. Entry 0 is reserved
for exploration. The next three entries supply the search and two evaluation scenes.

```bash
tw=scripts/ecc_robotwin
assets=(--assets-path "$ASSETS" --model-path "$LINGBOT")
endpoints=(--worker-base-url "$INFINI_BASE_URL" --senior-base-url "$RPENT_BASE_URL")
scripts/race_paper.sh python "$tw/run_ecc_stage1.py" "$OUT/explore" "$OUT/memory" \
  --source-memory "$GPT_MEMORY" --base-url "$INFINI_BASE_URL" "${assets[@]}"
scripts/race_paper.sh python "$tw/run_ecc_stage2.py" "$OUT/search" "$OUT/rules" \
  "$OUT/memory" "${assets[@]}" "${endpoints[@]}" --entry-index 1
for repeat in 1 2; do
  scripts/race_paper.sh python "$tw/run_collab_eval.py" "$OUT/test-$repeat" \
    "$OUT/rules" "$OUT/memory" "$GPT_MEMORY" "${assets[@]}" "${endpoints[@]}" \
    --entry-indexes 2,3
done
```

Use [the paired Compact commands](../docs/robotwin_compact.md) for the tool ablation.
The old Qwen3.8 and Compact commands delegate to the common runners. Random search
requires a separate rules directory when old rules lack worker metadata.
For solo evaluation, the HF profile reads the repository's `memory/robotwin`
directory. Use `--memory-profile local` for a custom Stage 1 corpus.

[Replanning and random search](../docs/robotwin_brace_hsp_plan_ablation.md)
use the same task split. Search shares the conversation between models. Evaluation
also renders a separate GPT memory for the senior.

The LIBERO-Pro and RoboTwin rule launchers reject a matching search and evaluation
seed for the same task. A warning means a legacy rule lacks that seed. New RoboTwin
rules also record the routing controls and reject a mismatch at evaluation.
RoboTwin retries only episodes without a Boolean environment outcome, retaining
the previous attempt in `.attempts/`. Check `pending_count` in `summary.json`
before computing success rates. An incomplete batch exits with a nonzero status.

## RoboCasa365

Copy [config.example.toml](ecc_robocasa/config.example.toml) outside the checkout.
Append the output of `python scripts/ecc_robocasa/final_test.py example-config` once.
Set the paths, credentials, endpoints and frozen product locations as described in
the [RoboCasa guide](ecc_robocasa/README.md). The example selects `s2_rules` and
uses one RLDX server per GPU with FIFO and queue-wait accounting. Only the RoboCasa
runner enables these two instrumentation switches. Start with a dry run.

```bash
python scripts/ecc_robocasa/stage1.py plan --config "$ECC_RC_CONFIG" --run-id s1_full
```
