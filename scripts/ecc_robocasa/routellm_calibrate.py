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

"""Calibrate RouteLLM on non-test turns from a Stage 2 run.

Use contexts to sample turns across episodes, score to query the worker,
and summary to compare thresholds. Freeze the chosen tau before evaluation.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pydantic_ai.messages import (  # noqa: E402
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from rpent.planner import routellm as R  # noqa: E402

#: Seeds the final test scores: never read here.
TEST_SEEDS = (1, 2, 3)
#: The design's sample cap.
MAX_TURNS = 400
#: List price, USD per million tokens (``common.DEFAULTS["pricing"]``, the worker's).
WORKER_INPUT_PER_MTOK = 3 / 7.1
WORKER_OUTPUT_PER_MTOK = 18 / 7.1
#: Errors that stop the calibration at once (credentials or quota).
STOP_ERROR = re.compile(r"status_code: 40[123]|\b40[123]\b|insufficient_quota", re.I)
TRANSCRIPT = re.compile(
    r"^transcript_(?P<task>[A-Za-z0-9]+)_(?P<split>[a-z_]+)_s(?P<seed>\d+)\.json$"
)


# -- contexts -----------------------------------------------------------------------------------


def transcript_messages(messages: Sequence[Mapping[str, Any]]) -> list[ModelMessage]:
    """An episode transcript (``api_loop``'s messages) as the conversation's model messages.

    A ``user`` message is a request with its text, an ``assistant`` message a
    response with its text and tool calls, a ``tool`` message a request with
    one tool return (the transcript's text, which is the return's content as
    :func:`rpent.planner.routellm.result_text` renders it). Images and thinking
    are not in the transcript, and the router does not see them.
    """
    out: list[ModelMessage] = []
    for message in messages:
        role = message.get("role")
        if role == "user":
            out.append(
                ModelRequest(parts=[UserPromptPart(str(message.get("content") or ""))])
            )
        elif role == "assistant":
            parts: list[Any] = []
            for block in message.get("content") or []:
                if block.get("type") == "text":
                    parts.append(TextPart(block.get("text") or ""))
                elif block.get("type") == "tool_use":
                    parts.append(
                        ToolCallPart(
                            tool_name=block.get("name") or "",
                            args=block.get("input") or {},
                            tool_call_id=block.get("id") or "",
                        )
                    )
            out.append(ModelResponse(parts=parts))
        elif role == "tool":
            out.append(
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name=message.get("name") or "",
                            content=message.get("content") or "",
                            tool_call_id=message.get("tool_call_id") or "",
                        )
                    ]
                )
            )
        else:
            raise ValueError(f"unknown transcript role {role!r}")
    return out


def episode_contexts(
    messages: Sequence[Mapping[str, Any]], fallback_task: str
) -> list[dict[str, Any]]:
    """The router's view and message before every assistant turn after the first.

    Before the agent's request ``r`` (r >= 2) the conversation holds everything
    before the transcript's ``r``-th assistant message, and ``r - 1`` turns
    have been made: the live router's ``turns``.
    """
    converted = transcript_messages(messages)
    starts = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    out = []
    for turn, index in enumerate(starts):
        if turn == 0:
            continue  # request 1: no router call
        view = R.router_view(converted[:index], fallback_task)
        text = R.router_message(turns=turn, **view)
        out.append(
            {
                "turn": turn,
                "request": turn + 1,
                "message": text,
                "message_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "view": {
                    "task": view["task"],
                    "task_from": "task_language"
                    if view["task"] != fallback_task
                    else "task_name",
                    "action": view["action"],
                    "result_chars": len(view["result"]),
                    "result_cut": len(view["result"]) > R.ROUTER_RESULT_CHARS,
                },
            }
        )
    return out


def episode_requests(escalation: Path) -> int | None:
    """The agent's request count in an ``escalation.jsonl``: its highest worker or senior ``request``."""
    try:
        lines = escalation.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    best = None
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row.get("request"), int) and row.get("role") in (
            "worker",
            "senior",
        ):
            best = row["request"] if best is None else max(best, row["request"])
    return best


def round_robin(counts: Mapping[str, int], n: int, seed: str) -> list[tuple[str, int]]:
    """``n`` (episode, turn index) picks, uniform over episodes: one per episode per round.

    The episode order and each episode's turn order are shuffled with one
    ``random.Random(seed)``; a round visits the episodes in that order and takes
    each one's next turn, skipping exhausted episodes, until ``n`` are taken.
    """
    rng = random.Random(seed)
    episodes = sorted(k for k, c in counts.items() if c > 0)
    rng.shuffle(episodes)
    orders = {}
    for key in episodes:
        order = list(range(counts[key]))
        rng.shuffle(order)
        orders[key] = order
    picks: list[tuple[str, int]] = []
    depth = 0
    while len(picks) < n and any(len(orders[k]) > depth for k in episodes):
        for key in episodes:
            if len(picks) >= n:
                break
            if len(orders[key]) > depth:
                picks.append((key, orders[key][depth]))
        depth += 1
    return picks


def cmd_contexts(args: argparse.Namespace) -> int:
    run = Path(args.run).resolve()
    if args.seed in TEST_SEEDS:
        raise SystemExit(
            f"seed {args.seed} is a test seed: the calibration reads non-test seeds only"
        )
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest.get("stage") != "s2" or manifest.get("seed") != args.seed:
        raise SystemExit("calibration requires the Stage 2 run for this search seed")
    if not 1 <= args.n <= MAX_TURNS:
        raise SystemExit(f"--n must be 1..{MAX_TURNS} (the design's cap)")
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists: the sample is written once")
    files = []
    for record in sorted((run / "tasks").glob("*/*/episode.json")):
        result = json.loads(record.read_text())
        if result.get("final_class") != "valid":
            continue
        if (
            result.get("task") != record.parent.parent.name
            or result.get("seed") != args.seed
        ):
            raise SystemExit(f"{record}: task or seed mismatch")
        attempt = record.parent / f"try{result['final_try']}"
        transcripts = list(attempt.glob(f"transcript_*_s{args.seed}.json"))
        if len(transcripts) != 1:
            raise SystemExit(f"{attempt}: expected one final transcript")
        files.extend(transcripts)
    if not files:
        raise SystemExit(f"no seed-{args.seed} transcripts under {run}/tasks")
    episodes: dict[str, dict[str, Any]] = {}
    requests_all: list[int] = []
    for path in files:
        match = TRANSCRIPT.match(path.name)
        if match is None or int(match["seed"]) != args.seed:
            raise SystemExit(f"{path.name}: not a seed-{args.seed} transcript name")
        doc = json.loads(path.read_text(encoding="utf-8"))
        if (
            doc.get("seed") != args.seed
            or doc.get("task_name") != match["task"]
            or match["task"] != path.parents[2].name
        ):
            raise SystemExit(
                f"{path}: the transcript says seed {doc.get('seed')!r}, task {doc.get('task_name')!r}"
            )
        rel = path.relative_to(run).as_posix()
        requests = episode_requests(path.parent / "escalation.jsonl")
        if requests is None:
            raise SystemExit(
                f"{path.parent}: no escalation.jsonl requests (the calibration logs' requests per episode)"
            )
        requests_all.append(requests)
        contexts = episode_contexts(doc["messages"], doc["task_name"])
        episodes[rel] = {
            "task": doc["task_name"],
            "split": doc.get("split"),
            "model": doc.get("model"),
            "requests": requests,
            "assistant_turns": sum(
                1 for m in doc["messages"] if m.get("role") == "assistant"
            ),
            "contexts": contexts,
        }
    picks = round_robin(
        {k: len(v["contexts"]) for k, v in episodes.items()},
        args.n,
        f"routellm-calibration:{args.sample_seed}",
    )
    rows = []
    for k, (episode, index) in enumerate(picks, start=1):
        ep = episodes[episode]
        ctx = ep["contexts"][index]
        rows.append(
            {
                "id": k,
                "episode": episode,
                "task": ep["task"],
                "split": ep["split"],
                "episode_requests": ep["requests"],
                **ctx,
            }
        )
    with_turns = [e for e in episodes.values() if e["contexts"]]
    meta = {
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run": str(run),
        "seed": args.seed,
        "sample_seed": args.sample_seed,
        "n": len(rows),
        "router_template_sha256": R.router_template_sha256(),
        "code": str(REPO_ROOT),
        "episodes": len(episodes),
        "episodes_with_turns": len(with_turns),
        "episodes_without_turns": len(episodes) - len(with_turns),
        "routable_turns": sum(len(e["contexts"]) for e in episodes.values()),
        "turns_per_episode_in_sample": dict(
            sorted(Counter(Counter(e for e, _ in picks).values()).items())
        ),
        "worker_models": dict(Counter(e["model"] for e in episodes.values())),
        "requests_per_episode": {
            "all_episodes": _stats(requests_all),
            "episodes_with_turns": _stats([e["requests"] for e in with_turns]),
        },
        "per_episode": {
            k: {kk: v[kk] for kk in ("task", "split", "requests", "assistant_turns")}
            | {"turns": len(v["contexts"])}
            for k, v in sorted(episodes.items())
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    Path(f"{out}.meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"{len(rows)} turns from {len(with_turns)} of {len(episodes)} seed-{args.seed} episodes "
        f"({meta['routable_turns']} routable turns); requests/episode {meta['requests_per_episode']['all_episodes']['mean']:.2f} "
        f"over all {len(episodes)}; {out}"
    )
    return 0


def _stats(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "sum": sum(values),
    }


# -- score --------------------------------------------------------------------------------------


class _NoSenior:
    """The calibration's senior: never called (only router calls are made)."""

    model_name = "none (calibration: router calls only)"

    async def request(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("the calibration makes router calls only")


def build_router(model_id: str, base_url: str, key_var: str) -> Any:
    """A router wrapper on the harness's worker (as ``build_planner`` and ``escalation_from_env`` build it)."""
    key = os.environ.get(key_var)
    if not key:
        raise SystemExit(
            f"{key_var} is not set (source the credentials file by path first)"
        )
    os.environ["OPENAI_API_KEY"] = key
    os.environ["OPENAI_BASE_URL"] = base_url
    import rpent
    from rpent.planner.base import build_api_model
    from rpent.planner.escalation import worker_settings_for
    from rpent.planner.prompt_cache import prompt_cache_from_env
    from rpent.planner.retry import retry_from_env

    origin = os.path.realpath(rpent.__file__)
    if not origin.startswith(str(REPO_ROOT) + os.sep):
        raise SystemExit(f"rpent resolves to {origin}, not this code copy {REPO_ROOT}")
    worker = retry_from_env(prompt_cache_from_env(build_api_model(model_id, None)))

    async def score_only(ctx: R.RouterContext) -> R.RouterDecision:
        raise RuntimeError("Calibration scores contexts without routing requests")

    return _CalibrationRouter(
        worker,
        _NoSenior(),  # type: ignore[arg-type]
        decide=score_only,
        decision="calibration",
        spec_sha256=None,
        worker_settings=worker_settings_for(worker, "none"),
        log_path=None,
        decision_config={"prompt_sha256": R.router_template_sha256()},
    )


class _CalibrationRouter(R.RouterModel):
    """The router wrapper, with its rows kept in memory (the calibration writes them with the turn)."""

    rows: list[dict[str, Any]]

    def _log(self, row: dict[str, Any]) -> None:
        self.__dict__.setdefault("rows", []).append(row)


def _cost(row: Mapping[str, Any]) -> float:
    return (
        (row.get("input_tokens") or 0) * WORKER_INPUT_PER_MTOK
        + (row.get("output_tokens") or 0) * WORKER_OUTPUT_PER_MTOK
    ) / 1e6


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def checked_scores(contexts, scores, model=None):
    """Sample IDs restart at one for each calibration."""
    index = {ctx["id"]: ctx for ctx in contexts}
    if len(index) != len(contexts):
        raise ValueError("duplicate calibration sample ID")
    for ctx in contexts:
        if ctx["message_sha256"] != hashlib.sha256(ctx["message"].encode()).hexdigest():
            raise ValueError("calibration message changed")
    done = {}
    for row in scores:
        key = row["id"]
        model = model or row.get("model")
        if (
            key in done
            or key not in index
            or not model
            or row.get("model") != model
            or (
                row.get("parse") == R.ROUTER_ERROR
                and STOP_ERROR.search(row.get("error") or "")
            )
            or any(
                v.get("status") == 200 and not v.get("thinking_off")
                for v in row.get("http") or []
            )
            or row.get("prompt_sha256") != R.router_template_sha256()
            or any(
                row.get(k) != index[key][k]
                for k in ("episode", "task", "turn", "message_sha256")
            )
        ):
            raise ValueError(
                f"stale or duplicate score for sample {key}. Use a new scores file."
            )
        done[key] = row
    return done


async def _score(args: argparse.Namespace) -> int:
    contexts = _read_jsonl(Path(args.contexts))
    if not contexts or len(contexts) > MAX_TURNS:
        raise SystemExit(f"{args.contexts}: {len(contexts)} turns (1..{MAX_TURNS})")
    out = Path(args.out)
    meta = json.loads(Path(f"{args.contexts}.meta.json").read_text())
    if meta.get("router_template_sha256") != R.router_template_sha256():
        raise ValueError("rebuild calibration contexts with the current template")
    done = checked_scores(contexts, _read_jsonl(out), args.model)
    spent = sum(_cost(r.get("row") or {}) for r in done.values())
    todo = [c for c in contexts if c["id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    if not todo:
        return 0
    router = build_router(args.model, args.base_url, args.key_var)
    config = router.rows.pop(0)["config"]
    if config["prompt_sha256"] != R.router_template_sha256():
        raise SystemExit("the router template changed under the calibration")
    print(
        f"scoring {len(todo)} of {len(contexts)} turns ({len(done)} done, ${spent:.4f} so far); worker "
        f"{config['worker']}; settings {router.worker_settings}",
        flush=True,
    )
    status = 0
    for ctx in todo:
        bound = (
            len(ctx["message"]) * WORKER_INPUT_PER_MTOK
            + R.ROUTER_MAX_TOKENS * WORKER_OUTPUT_PER_MTOK
        ) / 1e6
        if spent + bound > args.max_usd:
            print(
                f"stop: the next call could pass --max-usd {args.max_usd} (${spent:.4f} spent)",
                flush=True,
            )
            status = 5
            break
        router.task = ctx["task"]
        rc = R.RouterContext(
            router,
            [],
            None,
            R.ModelRequestParameters(allow_text_output=True),
            ctx["request"],
        )
        info = await R.router_score(rc, ctx["message"])
        rows = router.rows
        router.rows = []
        row = rows[-1] if rows else {}
        spent += _cost(row)
        record = {
            "id": ctx["id"],
            "task": ctx["task"],
            "model": args.model,
            "prompt_sha256": config["prompt_sha256"],
            "episode": ctx["episode"],
            "turn": ctx["turn"],
            "message_sha256": ctx["message_sha256"],
            "score": info["score"],
            "parse": info["parse"],
            "reply": info["reply"],
            "error": info.get("error"),
            "row": row,
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        print(
            f"#{ctx['id']} {ctx['episode'].split('/')[1]} turn {ctx['turn']}: score {info['score']} ({info['parse']}) "
            f"reply {info['reply']!r} "
            f"{row.get('latency_s')} s ${spent:.4f}",
            flush=True,
        )
        if info["parse"] == R.ROUTER_ERROR and STOP_ERROR.search(
            info.get("error") or ""
        ):
            print(
                f"stop: a credentials or quota error: {info['error'][:300]}", flush=True
            )
            status = 3
            break
        with out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(
        f"spent ${spent:.4f} at list price; {len(_read_jsonl(out))} of {len(contexts)} turns scored",
        flush=True,
    )
    return status


def cmd_score(args: argparse.Namespace) -> int:
    return asyncio.run(_score(args))


# -- summary ------------------------------------------------------------------------------------


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """The 95% Wilson interval of a proportion ``k / n``."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarize(
    contexts: Sequence[Mapping[str, Any]],
    scores: Iterable[Mapping[str, Any]],
    meta: Mapping[str, Any],
    targets: Sequence[float],
) -> dict[str, Any]:
    """The histogram and the per-tau shares and implied calls (no tau chosen)."""
    if meta.get("router_template_sha256") != R.router_template_sha256():
        raise ValueError("calibration template mismatch")
    by_id = checked_scores(contexts, scores)
    rows = [by_id[c["id"]] for c in contexts if c["id"] in by_id]
    n = len(rows)
    hist = Counter(r["score"] for r in rows)
    parse = Counter(r["parse"] for r in rows)
    requests = meta["requests_per_episode"]["all_episodes"]["mean"]
    routable = requests - 1  # request 1 always goes to the worker
    by_episode: dict[str, list[int]] = {}
    for c in contexts:
        if c["id"] in by_id:
            by_episode.setdefault(c["episode"], []).append(by_id[c["id"]]["score"])
    ep_requests = {k: v["requests"] for k, v in meta["per_episode"].items()}
    taus = []
    for tau in R.ROUTER_TAUS:
        k = sum(1 for r in rows if r["score"] >= tau)
        share = k / n if n else math.nan
        low, high = wilson(k, n)
        # Per episode: its sampled share times its own routable requests (episodes with turns only).
        per_ep = [
            sum(s >= tau for s in v) / len(v) * (ep_requests[e] - 1)
            for e, v in by_episode.items()
        ]
        taus.append(
            {
                "tau": tau,
                "routed": k,
                "share": share,
                "share_ci95": [low, high],
                "implied_gpt6_calls_per_episode": share * routable,
                "implied_ci95": [low * routable, high * routable],
                "implied_episode_weighted": statistics.mean(per_ep)
                if per_ep
                else math.nan,
                "arithmetic": f"{k}/{n} = {share:.4f}; x ({requests:.3f} - 1) = {share * routable:.3f} calls/ep",
            }
        )
    rows_tokens = [r.get("row") or {} for r in rows]
    latencies = [
        x["latency_s"]
        for x in rows_tokens
        if isinstance(x.get("latency_s"), (int, float))
    ]
    return {
        "n": n,
        "of": len(contexts),
        "histogram": {str(s): hist.get(s, 0) for s in range(1, 6)},
        "parse": dict(parse),
        "counted_as_1": {
            "unparsable": parse.get(R.UNPARSABLE, 0),
            "error": parse.get(R.ROUTER_ERROR, 0),
        },
        "requests_per_episode": requests,
        "routable_requests_per_episode": routable,
        "taus": taus,
        "targets": [
            {
                "gpt6_calls_per_episode": t,
                "share_of_routable": t / routable,
                "share_of_all_requests": t / requests,
            }
            for t in targets
        ],
        "router_latency_s": _stats(latencies)
        | (
            {"p95": sorted(latencies)[int(0.95 * (len(latencies) - 1))]}
            if latencies
            else {}
        ),
        "tokens": {
            "input": _stats([x.get("input_tokens") or 0 for x in rows_tokens]),
            "output": _stats([x.get("output_tokens") or 0 for x in rows_tokens]),
        },
        "usd_list_price": sum(_cost(x) for x in rows_tokens),
        "tau_chosen": None,
        "router_template_sha256": meta.get("router_template_sha256"),
        "contexts": {
            k: meta[k]
            for k in (
                "run",
                "seed",
                "sample_seed",
                "episodes",
                "episodes_with_turns",
                "routable_turns",
                "turns_per_episode_in_sample",
                "worker_models",
            )
        },
    }


def cmd_summary(args: argparse.Namespace) -> int:
    contexts = _read_jsonl(Path(args.contexts))
    meta = json.loads(Path(f"{args.contexts}.meta.json").read_text(encoding="utf-8"))
    doc = summarize(
        contexts,
        _read_jsonl(Path(args.scores)),
        meta,
        [float(t) for t in args.targets.split(",") if t],
    )
    Path(args.out).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(
        f"{doc['n']} of {doc['of']} turns scored; histogram {doc['histogram']}; counted as 1 {doc['counted_as_1']}; "
        f"requests/ep {doc['requests_per_episode']:.3f}"
    )
    for t in doc["taus"]:
        print(
            f"  tau {t['tau']}: share {t['share']:.4f} [{t['share_ci95'][0]:.3f}, {t['share_ci95'][1]:.3f}], "
            f"implied {t['implied_gpt6_calls_per_episode']:.2f} GPT-6 calls/ep (episode-weighted "
            f"{t['implied_episode_weighted']:.2f})"
        )
    for t in doc["targets"]:
        print(
            f"  target {t['gpt6_calls_per_episode']} calls/ep = share {t['share_of_routable']:.4f} of routable requests"
        )
    print(f"  ${doc['usd_list_price']:.4f}; no tau chosen; {args.out}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("contexts", help="build and sample the router's inputs")
    c.add_argument(
        "--run", required=True, help="a Stage-2 search run root (its tasks/ folder)"
    )
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--n", type=int, default=MAX_TURNS)
    c.add_argument("--sample-seed", type=int, default=0)
    c.add_argument("--out", required=True)
    s = sub.add_parser("score", help="one router call per sampled turn")
    s.add_argument("--contexts", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--base-url", required=True)
    s.add_argument("--key-var", default="INFINI_API_KEY")
    s.add_argument("--max-usd", type=float, default=10.0)
    s.add_argument(
        "--limit",
        type=int,
        default=0,
        help="score at most this many of the unscored turns",
    )
    m = sub.add_parser("summary", help="the histogram and the per-tau table")
    m.add_argument("--contexts", required=True)
    m.add_argument("--scores", required=True)
    m.add_argument("--targets", default="3.96,9.4")
    m.add_argument("--out", required=True)
    args = p.parse_args(argv)
    return {"contexts": cmd_contexts, "score": cmd_score, "summary": cmd_summary}[
        args.cmd
    ](args)


if __name__ == "__main__":
    sys.exit(main())
