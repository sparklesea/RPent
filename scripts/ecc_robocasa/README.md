# APXInf-RACE on RoboCasa365 Target50

Run from this checkout's root on Linux. The default evaluation runs 50 tasks on
seeds 1 and 2, twice each, for 200 episodes per method. The [experiment guide](../README.md)
lists the search order and the corresponding LIBERO-Pro and RoboTwin settings.

## Prepare the machine

Follow the [RoboCasa setup](../../docs/source-en/rst_source/usage/robocasa.rst)
for Python 3.10, CUDA, the RLDX checkpoint, simulator assets and the Hugging Face
cache. Install this checkout in the environment used by both the runner and
`rpent`. Install `tomli` for Python 3.10. The simulator uses Mesa software EGL
and the shared RLDX server uses the GPU. The bundled [device probe](llvmpipe_index.sh)
uses the Mesa vendor JSON from the config.

Start with a local cloud memory corpus containing `global/GLOBAL_MEMORY.md` and
`task-specific/`. To try the public corpus, download it to a fresh directory.

```bash
hf download RLinf/RPent-memory --repo-type dataset \
  --include 'robocasa/**' --local-dir "$HOME/target50-memory"
```

Record the dataset revision. The latest public memory may differ from the
paper's starting snapshot. Keep the source corpus and model endpoints fixed
across experiments.

## Configure one run

Create a private configuration once. The template starts one server on GPU 0
with one episode at a time.

```bash
d=scripts/ecc_robocasa
export ECC_RC_CONFIG="$HOME/race.toml"
cp "$d/config.example.toml" "$ECC_RC_CONFIG"
python "$d/final_test.py" example-config >> "$ECC_RC_CONFIG"
```

- Replace the paths in [the template](config.example.toml). Set `code_dir` to
  this checkout, `venv` to the active environment and `cloud_corpus` to the
  directory containing `global/`. Set `torch_cuda_arch_list` for your GPU.
- Put `WORKER_API_KEY`, `SENIOR_BASE_URL` and `SENIOR_API_KEY` in the private
  shell file named by `credentials.file`. Set `worker.base_url` in the TOML.
  Stage 1 and Qwen-only runs need just the worker key and URL. GPT-only
  runs need only the senior key and URL. Put any `SYS_VLA_*` options and
  `SYS_COUNTER_FIX` in `[episode.env]` to include them in the run configuration.
- Set `stage2.s1_product` and `final_test.products.s1` to the same
  `<runs_dir>/s1_full/product`. Set `final_test.products.s2` to
  `<runs_dir>/s2_full/product`.
- For shared inference, increase the endpoint's `slots` and `scheduler.max_slots`
  together within GPU memory limits. Keep FIFO and queue accounting enabled.
  Review `[pricing]` defaults in [common.py](common.py) and the launch cost
  ceilings. The estimates use token counts and configured prices.

## Explore, search and evaluate

Set `RUNS` to the same absolute path as `paths.runs_dir`. Each `plan` previews a
stage. Each `run --go` can make paid requests. Run the blocks in order and
check that each `verify` reports `"ok": true` before continuing.

```bash
RUNS=/path/to/robocasa/ecc
python "$d/stage1.py" plan --run-id s1_full
python "$d/stage1.py" run --run-id s1_full --go
python "$d/stage1.py" verify "$RUNS/s1_full/product"
```

Stage 1 explores seed 0 with Qwen. A solved task replaces its cloud memory
only when the audit and recipe are available. Other tasks retain their
original memory. The runner assembles and freezes the corpus after the last
task. To check a partial run, use `python "$d/stage1.py" assemble --run-id s1_full`.
Add `--out` with a new directory to keep a copy.

```bash
python "$d/stage2.py" plan --run-id s2_full
python "$d/stage2.py" run --run-id s2_full --go
python "$d/stage2.py" verify "$RUNS/s2_full/product"
```

Stage 2 uses seed 11. The first valid success selects the rule. Six valid
failures select the last rule. An infrastructure or rendering failure uses
a separate retry budget. Inspect blocked tasks with
`python "$d/stage2.py" status --run-id s2_full --tasks-table`.

```bash
python "$d/final_test.py" plan --run-id eval
python "$d/final_test.py" run --run-id eval --go
python "$d/final_test.py" score --run-id eval --json "$RUNS/eval/score.json"
```

To resume, repeat the run command with the same inputs and token prices.
If the run directory contains `STOP`, read the reason and resolve it before
removing the file. Use a new run ID for a new experiment.

Scoring also works on partial runs. Before
reporting results, check that `episodes_final == episodes_total` and inspect
each arm's `invalid`, `evidence_mismatch` and `scored` counts.

The `paper` section reports successful-episode averages for Table II and
all-episode averages for Table III. The cost columns in the operational report
also include local usage. Use the cloud-only amounts in `paper` for comparison.

## Fast mode

To reuse the same search product, add the following arm to the TOML, put
`"fast"` in `final_test.run_arms` and choose a new run ID. Set the model ID
to your Qwen3.6-35B-A3B-NVFP4 deployment on the worker endpoint.

```toml
[final_test.arms.fast]
planner = "hybrid"
memory = "s1"
rule = "s2"
fast_mode = true
fast_worker_model = "openai-chat:qwen3.6-35b-a3b"
```

The worker follows the selected rule even when only the last rung succeeded.
Six valid failures select GPT-6 alone. Resolve blocked searches before running.

## Compare methods

Set `final_test.run_arms` to the names to evaluate together. Every selected
method runs on the same tasks, seeds and repeats. The template defines
`s2_rules`, `base_hybrid`, `qwen_only` and `gpt6_plan_k12` and includes a
commented `gpt6_only` example. Additional arms use the same TOML format.

| Planner | Additional settings with `memory = "s1"` |
|---|---|
| `hsp_plan` | None |
| `brace` | Optional latency budget `slo_ms` |
| `cope` | Choose `gate_retry = "wrapper"` or `"none"` |
| `routellm` | Absolute `router_spec` path and the file's `router_spec_sha256` |

For RouteLLM, use [routellm_calibrate.py](routellm_calibrate.py) with
`contexts`, `score` and `summary` on the Stage 2 run. Select the threshold
before evaluation. Sampling uses the final valid attempt of each Stage 2
episode. Rebuild old samples and scores together.
The JSON spec needs `decision` set to `llm_router_v1`,
the calibrated integer `tau` and the `prompt_sha256` returned by
`rpent.planner.routellm.router_template_sha256()`.
