"""Run a planned set of eval runs across several days of free-tier quota.

    uv run python -m eval.experiment rec2            # start or resume, stop on the quota
    uv run python -m eval.experiment rec2 --status   # progress only, no LLM calls

Why: the old vs new schema summary test (200 held-out questions, each arm
twice) needs about 1M tokens; Groq's free tier gives 200K
a day. This script remembers which run belongs to which arm
(eval/data/experiments/<name>.json), so each call just continues where the last
one stopped. Every finished question is already saved by run_eval, so stopping
on the quota loses nothing.

The arms run in a fixed, interleaved order (A, B, A, B), so if the provider
changes something over the days, both arms are affected the same way.
"""

import argparse
import json
import re
import subprocess
import sys

from eval import store
from eval.dataset import SAMPLE_DIR

EXPERIMENTS = {
    # name: list of (config, split). Same model, prompts and settings for every arm:
    # the only difference between explorer and explorer_profiled is the schema text.
    "rec2": [("explorer", "tune"), ("explorer_profiled", "tune"),
             ("explorer", "test"), ("explorer_profiled", "test"),
             ("explorer", "test"), ("explorer_profiled", "test")],
}
STATE_DIR = SAMPLE_DIR / "experiments"


def _state_path(name: str):
    return STATE_DIR / f"{name}.json"


def load_state(name: str) -> list[str | None]:
    path = _state_path(name)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["run_ids"]
    return [None] * len(EXPERIMENTS[name])


def save_state(name: str, run_ids: list[str | None]) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    arms = [{"config": c, "split": s} for c, s in EXPERIMENTS[name]]
    _state_path(name).write_text(json.dumps({"arms": arms, "run_ids": run_ids}, indent=2), encoding="utf-8")


def progress(name: str) -> list[str]:
    lines = []
    for (config, split), run_id in zip(EXPERIMENTS[name], load_state(name)):
        run = store.get_run(run_id) if run_id else None
        done = len(store.done_question_ids(run_id)) if run else 0
        planned = run["n_questions"] if run else "?"
        lines.append(f"{config:<18} {split:<5} {run_id or 'not started':<13} {done}/{planned}")
    return lines


def _is_complete(run_id: str) -> bool:
    run = store.get_run(run_id)
    return run is not None and len(store.done_question_ids(run_id)) >= run["n_questions"]


def advance(name: str) -> bool:
    """Run arms in order until one stops on the quota. Returns True when all are complete."""
    run_ids = load_state(name)
    for i, (config, split) in enumerate(EXPERIMENTS[name]):
        if run_ids[i] and _is_complete(run_ids[i]):
            continue
        args = ["--resume", run_ids[i]] if run_ids[i] else ["--config", config, "--split", split]
        result = subprocess.run([sys.executable, "-m", "eval.run_eval", *args],
                                capture_output=True, text=True, encoding="utf-8", errors="replace")
        found = re.search(r"(?:--resume|Run id:) ([0-9a-f]{12})", result.stdout)
        if run_ids[i] is None and found:
            run_ids[i] = found.group(1)
            save_state(name, run_ids)
        if result.returncode != 0 or "Stopped:" in result.stdout or not run_ids[i] \
                or not _is_complete(run_ids[i]):
            print(result.stdout[-500:] + result.stderr[-500:])
            return False  # quota (or an error): try again later
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Start or resume a planned set of eval runs")
    parser.add_argument("name", choices=sorted(EXPERIMENTS))
    parser.add_argument("--status", action="store_true", help="only print progress")
    parser.add_argument("--seed", nargs="*", metavar="RUN_ID",
                        help="record already-started run ids for the first arms, in order")
    args = parser.parse_args()
    if args.seed:
        run_ids = load_state(args.name)
        for i, run_id in enumerate(args.seed):
            run_ids[i] = run_id
        save_state(args.name, run_ids)
    finished = True if args.status else advance(args.name)
    print("\n".join(progress(args.name)))
    print("ALL DONE" if finished and not args.status else "")


if __name__ == "__main__":
    main()
