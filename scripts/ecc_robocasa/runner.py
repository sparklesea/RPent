# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared lifecycle for exploration, rule search and evaluation."""

from __future__ import annotations

import argparse
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from scripts.ecc_robocasa import common as C

#: Environment names never inherited from the operator's shell by an episode.
SCRUB_PREFIXES = ("ECC_RC_", "RPENT_", "ABL_", "RLDX_", "OPENAI_", "MUJOCO_", "VLA_")
SCRUB_NAMES = (
    "PYTHONPATH",
    "CUDA_VISIBLE_DEVICES",
    "PYOPENGL_PLATFORM",
    "__EGL_VENDOR_LIBRARY_FILENAMES",
    "LP_NUM_THREADS",
    "HF_HOME",
    "HF_HUB_CACHE",
    "ROBOCASA_ASSETS_PATH",
    "MEMORY_CORPUS",
    "RC_GPU",
)


def torch_lib(cfg: Mapping[str, Any]) -> str:
    if cfg["paths"].get("torch_lib"):
        return cfg["paths"]["torch_lib"]
    venv = Path(cfg["paths"]["venv"])
    found = sorted(venv.glob("lib/python3*/site-packages/torch/lib"))
    return (
        str(found[0]) if found else str(venv / "lib/python3.10/site-packages/torch/lib")
    )


def base_env(
    cfg: Mapping[str, Any], parent: Mapping[str, str] | None = None
) -> dict[str, str]:
    """The runner's environment minus stale experiment variables, plus the episode extras."""
    env = {
        k: v
        for k, v in dict(os.environ if parent is None else parent).items()
        if not k.startswith(SCRUB_PREFIXES) and k not in SCRUB_NAMES
    }
    env.update({str(k): str(v) for k, v in cfg["episode"]["env"].items()})
    paths = cfg["paths"]
    if paths.get("venv"):
        env["PATH"] = f"{paths['venv']}/bin:{env.get('PATH', '/usr/bin:/bin')}"
    env.update(
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        PYTHONDONTWRITEBYTECODE="1",
        RC_RENDER="cpu",
        RC_LP_THREADS=str(cfg["episode"]["lp_threads"]),
        ECC_RC_CODE_DIR=str(paths.get("code_dir") or ""),
        ECC_RC_VENV=str(paths.get("venv") or ""),
        ECC_RC_ALLOWED_GPUS=" ".join(str(g) for g in cfg["gpus"]["allowed"]),
        ECC_RC_ASSETS=str(paths.get("assets") or ""),
        ECC_RC_HF_HOME=str(paths.get("hf_home") or ""),
        ECC_RC_CKPT=str(paths.get("rldx_checkpoint") or ""),
        ECC_RC_CUDA_LIB=str(paths["cuda_lib"]),
        ECC_RC_TORCH_LIB=torch_lib(cfg) if paths.get("venv") else "",
        ECC_RC_TORCH_ARCH=str(cfg["episode"]["torch_cuda_arch_list"]),
    )
    return env


def launch_env(
    cfg: Mapping[str, Any],
    endpoint: C.Endpoint,
    n: int,
    parent: Mapping[str, str] | None,
) -> dict[str, str]:
    cred, worker, senior = cfg["credentials"], cfg["worker"], cfg["senior"]
    env = base_env(cfg, parent)
    env.update(
        RC_GPU=str(endpoint.gpu),
        VLA_ENDPOINT=endpoint.url,
        ECC_RC_TRY=str(n),
        ECC_RC_CRED_FILE=str(cred.get("file") or ""),
        ECC_RC_WORKER_KEY_VAR=str(cred.get("worker_key_var") or ""),
        ECC_RC_SENIOR_BASE_URL_VAR=str(cred.get("senior_base_url_var") or ""),
        ECC_RC_SENIOR_KEY_VAR=str(cred.get("senior_key_var") or ""),
        ECC_RC_WORKER_BASE_URL=str(worker.get("base_url") or ""),
        ECC_RC_WORKER_MODEL=str(worker["model"]),
        ECC_RC_WORKER_EFFORT=str(worker["reasoning_effort"]),
        ECC_RC_SENIOR_MODEL=str(senior["model"]),
        ECC_RC_SENIOR_EFFORT=str(senior["reasoning_effort"]),
        ECC_RC_MAX_SHARE=str(senior["max_share"]),
        ECC_RC_MAX_TURNS=str(cfg["episode"]["max_turns"]),
        ECC_RC_LLVMPIPE_SCRIPT=str(cfg["paths"].get("llvmpipe_index_script") or ""),
        ECC_RC_MESA_EGL_VENDOR=str(cfg["paths"]["mesa_egl_vendor_json"]),
    )
    return env


def select_tasks(
    cfg: Mapping[str, Any], args: argparse.Namespace, section: str
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    all_tasks = C.load_target50(cfg["paths"]["code_dir"])
    wanted = [
        t for t in (args.tasks.split(",") if args.tasks else cfg[section]["tasks"]) if t
    ]
    known = {task for _, task in all_tasks}
    unknown = [t for t in wanted if t not in known]
    if unknown:
        raise SystemExit(f"unknown tasks: {unknown}")
    tasks = [row for row in all_tasks if not wanted or row[1] in wanted]
    if args.limit:
        tasks = tasks[: args.limit]
    return tasks, all_tasks


def run_layout(cfg: Mapping[str, Any], args: argparse.Namespace) -> C.RunLayout:
    if getattr(args, "run_root", None):
        return C.RunLayout(Path(args.run_root).resolve())
    if not args.run_id:
        raise SystemExit("pass --run-id (or --run-root)")
    return C.RunLayout(
        Path(cfg["paths"]["runs_dir"]).resolve() / C.safe_name(args.run_id)
    )


def runner_origin(code_dir: str | Path) -> dict[str, Any]:
    """Where this runner imported ``rpent`` and the RoboCasa memory code from (publishing uses them)."""
    import robots.robocasa.memory as memory
    import rpent

    root = os.path.realpath(str(code_dir)) + os.sep
    found = {
        "rpent": os.path.realpath(rpent.__file__),
        "robots.robocasa.memory": os.path.realpath(memory.__file__),
    }
    return {"ok": all(v.startswith(root) for v in found.values()), **found}


def episode_origin(cfg: Mapping[str, Any]) -> dict[str, Any]:
    root = cfg["paths"]["code_dir"]
    env = {**base_env(cfg), "PYTHONPATH": root, "RPENT_REPO_ROOT": root}
    return C.import_origin(C.python_for(cfg), root, env)


def checked_origins(cfg: Mapping[str, Any]) -> dict[str, Any]:
    origin = episode_origin(cfg)
    if not origin.get("ok"):
        raise SystemExit(
            f"episode processes would not import rpent/robots from the code dir: {origin}"
        )
    mine = runner_origin(cfg["paths"]["code_dir"])
    if not mine["ok"]:
        raise SystemExit(f"the runner does not import from the code dir: {mine}")
    return {"import_origin": origin, "runner_import_origin": mine}


def require_runtime(cfg: Mapping[str, Any], *extra: str) -> None:
    C.require(
        cfg,
        "paths.code_dir",
        "paths.venv",
        *extra,
        "paths.runs_dir",
        "paths.assets",
        "paths.hf_home",
        "paths.rldx_checkpoint",
        "paths.llvmpipe_index_script",
        "credentials.file",
        "credentials.worker_key_var",
        "credentials.senior_base_url_var",
        "credentials.senior_key_var",
        "worker.base_url",
        "gpus.allowed",
    )
    if not Path(cfg["credentials"]["file"]).is_file():
        raise SystemExit("credentials file missing")
    try:
        import numpy  # noqa: F401
        import PIL  # noqa: F401
    except ImportError:
        raise SystemExit(
            "run the runner with the venv's Python: the render-noise check needs numpy and Pillow"
        )


def print_resources(
    cfg: Mapping[str, Any], args: argparse.Namespace, ceiling: int
) -> None:
    sched = cfg["scheduler"]
    max_slots = min(args.max_slots or sched["max_slots"], sched["max_slots"])
    print(
        f"  slots    max {max_slots}; stagger {sched['launch_stagger_s']} s; launch ceiling {ceiling}; "
        f"infra breaker {sched['infra_breaker']}; cost ceiling "
        f"{'$%.0f' % sched['cost_ceiling_usd'] if sched['cost_ceiling_usd'] else 'off'}"
    )
    try:
        usage = C.gpu_usage(cfg)
    except Exception as exc:  # noqa: BLE001 - dry run reports and goes on
        usage = None
        print(f"  GPUs     query failed: {exc}")
    for ep in C.endpoints_from_config(cfg):
        free = C.gpu_free(cfg, ep.gpu, usage)[1] if usage is not None else "not checked"
        print(f"  endpoint {ep.name}: port {ep.port}, {ep.slots} slots; {free}")
    cred = Path(cfg["credentials"].get("file") or "")
    if cred.name:
        info = (
            f"exists, mode {oct(cred.stat().st_mode & 0o777)}"
            if cred.is_file()
            else "MISSING"
        )
        print(f"  credentials file {cred} ({info}; never read by the runner)")
    if cfg["paths"].get("venv"):
        origin = episode_origin(cfg)
        print(
            f"  episode imports: {'OK' if origin.get('ok') else 'NOT FROM THE CODE DIR'} {origin}"
        )
    mine = runner_origin(cfg["paths"]["code_dir"])
    print(
        f"  runner imports:  {'OK' if mine['ok'] else 'NOT FROM THE CODE DIR'} {mine}"
    )


def print_launch(cfg: Mapping[str, Any], stage: C.Stage, job: C.Job) -> None:
    eps = C.endpoints_from_config(cfg)
    argv, env = stage.launch(job, 1, eps[0] if eps else C.Endpoint("gpuN", -1, 0, 0))
    print(f"  first launch: {' '.join(argv)}")
    for k in sorted(env):
        if k.startswith(("ECC_RC_", "RC_", "VLA_")) or k in cfg["episode"]["env"]:
            print(f"    {k}={env[k]}")


def save_new(
    cfg: Mapping[str, Any], layout: C.RunLayout, manifest: Mapping[str, Any]
) -> None:
    C.atomic_write_json(
        layout.root / "config.snapshot.json",
        {k: v for k, v in cfg.items() if k != "_path"},
    )
    C.atomic_write_json(layout.manifest, manifest)


def resume(
    layout: C.RunLayout,
    manifest: dict[str, Any],
    code: Mapping[str, Any],
    allow_code_change: bool,
    problems: list[str],
) -> None:
    changed = code["tree_sha256"] != manifest["code"]["tree_sha256"]
    if changed and not allow_code_change:
        problems.append(
            "code differs from the run's manifest (pass --allow-code-change to accept and record it)"
        )
    if problems:
        raise SystemExit("refusing to resume: " + "; ".join(problems))
    if changed:
        manifest["history"].append(
            {"at": C.now_iso(), "event": "code_changed", "code": code}
        )
    manifest["history"].append(
        {"at": C.now_iso(), "event": "resumed", "pid": os.getpid()}
    )
    C.atomic_write_json(layout.manifest, manifest)


def resume_search(
    layout: C.RunLayout, fresh: Mapping[str, Any], allow_code_change: bool
) -> dict[str, Any]:
    manifest = C.read_json(layout.manifest)
    if manifest.get("stage") != fresh["stage"]:
        raise SystemExit(f"{layout.root} is not a {fresh['stage']} run")
    problems = []
    if manifest["experiment_sha256"] != fresh["experiment_sha256"]:
        problems.append("experiment settings differ from the run's manifest")
    if [t["task"] for t in manifest["tasks"]] != [t["task"] for t in fresh["tasks"]]:
        problems.append("task list differs from the run's manifest")
    if fresh["stage"] == "s1":
        if (
            manifest["cloud_corpus"]["tree_sha256"]
            != fresh["cloud_corpus"]["tree_sha256"]
        ):
            problems.append("cloud corpus differs from the run's manifest")
    elif (
        manifest["s1_product"]["corpus_tree_sha256"]
        != fresh["s1_product"]["corpus_tree_sha256"]
    ):
        problems.append("stage-1 corpus differs from the run's manifest")
    resume(layout, manifest, fresh["code"], allow_code_change, problems)
    return manifest


def run(
    stage: C.Stage,
    args: argparse.Namespace,
    settings: Mapping[str, Any],
    scheduler_type: type[C.Scheduler] = C.Scheduler,
    pool_type: type[C.ServerPool] = C.ServerPool,
) -> str:
    """Restore finished records, run pending jobs and release only idle servers."""
    cfg, layout = stage.cfg, stage.layout
    servers = pool_type(
        cfg, layout, base_env(cfg), lambda row: C.append_jsonl(layout.progress, row)
    )
    scheduler = scheduler_type(
        cfg,
        layout,
        stage,
        servers,
        infra_retries=settings["infra_retries"],
        render_retries=settings["render_retries"],
        max_slots=args.max_slots,
    )
    count = (
        {"jobs": len(scheduler.jobs)}
        if stage.name == "final_test"
        else {"tasks": len({j.task for j in scheduler.jobs.values()})}
    )
    C.append_jsonl(
        layout.progress,
        {
            "event": "start",
            "pid": os.getpid(),
            **count,
            "max_slots": scheduler.max_slots,
        },
    )
    if args.concurrency:
        C.atomic_write_text(layout.concurrency, f"{args.concurrency}\n")
    scheduler.restore_records()
    folder = stage.cells_dir
    folder.mkdir(parents=True, exist_ok=True)
    states = scheduler.all_states()
    pending = any(not state["final"] for state in states.values())
    result = "no_endpoint" if pending else "done"
    try:
        up = servers.ensure(force_gpus=args.force_gpu or ()) if pending else []
        print(
            f"endpoints up: {[(ep.name, ep.url, ep.slots) for ep in up]}; "
            f"down: {[(ep.name, ep.note) for ep in servers.endpoints if not ep.up]}",
            flush=True,
        )
        waiting = (
            pending
            and not up
            and settings.get("share_own_gpus")
            and servers.restart_after
        )
        if waiting:
            print(
                f"no endpoint up yet: waiting for GPU room (a refused server is tried again every "
                f"{cfg['servers']['retry_busy_s']} s, at most {cfg['servers']['max_refusals']} times)",
                flush=True,
            )
        if up or scheduler.running(states) or waiting:
            # A running episode must not be able to list its siblings.
            folder.chmod(0o311)
            result = scheduler.run()
    finally:
        still = scheduler.running(scheduler.all_states())
        if not still:
            folder.chmod(0o755)
            if cfg["servers"]["stop_on_exit"]:
                servers.stop_all()
        C.append_jsonl(
            layout.progress, {"event": "end", "result": result, "running": len(still)}
        )
    print(f"runner finished: {result}", flush=True)
    return result


def stop(stage: C.Stage, now: bool) -> int:
    cfg, layout = stage.cfg, stage.layout
    C.write_stop(layout, "operator", now=now)
    print(f"wrote {layout.stop}: no new launches; the runner drains and exits")
    jobs = [job.job_id for job in stage.jobs()]
    if now:
        killed = C.kill_running(
            layout, jobs, grace_s=float(cfg["scheduler"]["kill_grace_s"])
        )
        print(
            f"stopped {killed} running cell(s); they are relaunched (not counted) on the next --go"
        )
    if C.lock_holder(layout) is not None:
        return 0
    for jid in jobs:
        tries = (C.read_json(layout.job_state(jid)) or {}).get("tries") or []
        if (
            tries
            and tries[-1].get("status") in ("launching", "running")
            and C.pid_alive(tries[-1].get("pid"))
        ):
            return 0
    C.ServerPool(
        cfg, layout, {}, lambda row: C.append_jsonl(layout.progress, row)
    ).stop_all()
    print("no runner and no running cell: stopped this run's RLDX servers")
    return 0


def common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", help="TOML/JSON config path (or ECC_RC_CONFIG)")
    p.add_argument("--run-id", help="run directory name under paths.runs_dir")
    p.add_argument("--run-root", help="explicit run directory")


def commands(ap: argparse.ArgumentParser, section: str) -> argparse._SubParsersAction:
    """Install the CLI shared by search and evaluation."""
    sub = ap.add_subparsers(dest="cmd")
    for name in ("plan", "run"):
        p = sub.add_parser(name, help="preview settings or launch with run --go")
        common_args(p)
        p.add_argument(
            "--tasks",
            help=f"comma-separated Target50 tasks (default {section}.tasks or all 50)",
        )
        p.add_argument("--limit", type=int, default=0, help="first N tasks only")
        p.add_argument(
            "--max-slots", type=int, default=0, help="lower the concurrency ceiling"
        )
        p.add_argument(
            "--force-gpu",
            type=int,
            action="append",
            help="skip the free memory check on this GPU",
        )
        p.add_argument(
            "--concurrency", type=int, default=0, help="set the initial live slot limit"
        )
        p.add_argument("--go", action="store_true", help="launch when used with run")
        p.add_argument(
            "--allow-code-change", action="store_true", help="resume after code changes"
        )
        if section == "final_test":
            p.add_argument("--arms", help="comma-separated arm names")
            p.add_argument("--seeds", help="comma-separated held-out seeds")
            p.add_argument(
                "--repeats", type=int, default=0, help="episodes per task, seed and arm"
            )
        else:
            p.add_argument(
                "--no-freeze",
                action="store_true",
                help="skip automatic product creation",
            )
    p = sub.add_parser("status", help="show progress, retries and cost")
    common_args(p)
    if section != "final_test":
        p.add_argument(
            "--tasks-table", action="store_true", help="print one line per task"
        )
    p = sub.add_parser("stop", help="stop launching and drain active jobs")
    common_args(p)
    p.add_argument("--now", action="store_true", help="also stop running episodes")
    return sub


def parse_args(
    ap: argparse.ArgumentParser, argv: list[str] | None
) -> argparse.Namespace:
    args = ap.parse_args(argv)
    if args.cmd is None:
        args = ap.parse_args(["plan"])
    if args.cmd == "plan":
        args.go = False
        args.cmd = "run"
    return args


def status_states(stage: C.Stage) -> dict[str, dict[str, Any]]:
    states = {}
    for job in stage.jobs():
        state = C.job_state(stage.layout, job)
        if state["tries"] and state["tries"][-1].get("status") in (
            "launching",
            "running",
        ):
            last = state["tries"][-1]
            last["alive"] = C.pid_alive(last.get("pid"))
        states[job.job_id] = state
    return states


def status_lines(
    stage: C.Stage, states: Mapping[str, Any], settings: Mapping[str, Any]
) -> list[str]:
    cfg, layout = stage.cfg, stage.layout
    holder = C.lock_holder(layout)
    stop = C.read_json(layout.stop) if layout.stop.exists() else None
    lines = [
        f"runner: {'pid %s' % holder if holder else 'not running'}; stop file: {stop.get('reason') if stop else 'absent'}"
    ]
    load: dict[str, int] = {}
    for s in states.values():
        if s["tries"] and s["tries"][-1].get("status") == "running":
            name = s["tries"][-1].get("endpoint")
            load[name] = load.get(name, 0) + 1
    shown = []
    for ep in C.endpoints_from_config(cfg):
        info = C.read_json(layout.servers_dir / f"{ep.name}.json", {}) or {}
        alive = bool(
            info.get("pid") and C.pid_alive(info["pid"]) and not info.get("stopped_at")
        )
        shown.append(
            f"{ep.name} {'up' if alive else 'down'} {load.get(ep.name, 0)}/{ep.slots}"
        )
    lines.append("endpoints: " + (", ".join(shown) or "none configured"))
    total = (
        len(states)
        if stage.name == "final_test"
        else len({s["task"] for s in states.values()})
    )
    ceiling = C.launch_ceiling(
        cfg["scheduler"],
        stage.budget_launches(),
        total,
        settings["infra_retries"],
        settings["render_retries"],
    )
    lines.append(f"launches: {C.counted_launches(states)} of ceiling {ceiling}")
    stale = sum(
        1
        for s in states.values()
        if s["tries"] and s["tries"][-1].get("alive") is False
    )
    if stale:
        lines.append(
            f"NOTE: {stale} job(s) marked running have no live process; the next --go scores them"
        )
    return lines
