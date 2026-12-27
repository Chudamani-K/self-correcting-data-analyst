"""Paired comparison of two eval runs on the same questions.

    uv run python -m eval.compare RUN_A RUN_B
    uv run python -m eval.compare RUN_A RUN_B --metric any_column_order --exclude-audited

Why paired? Two runs on the SAME questions mostly agree. Only the questions
where they disagree ("discordant pairs") say anything about which is better:
  b = right in A, wrong in B        c = wrong in A, right in B
If A and B were equally good, each disagreement would be a coin flip, so
b vs c should look like fair coin tosses. McNemar's exact test gives the
probability of a split at least this lopsided by chance (two-sided p-value).

A change counts as a gain only when p is small (< 0.05) on the held-out split
and it is bigger than the run-to-run noise of one config.
"""

import argparse
from math import comb

from eval import store
from eval.scores import audited_ids


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: binomial test of min(b, c) out of b + c at p = 0.5."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired(a: dict[int, bool], b: dict[int, bool], exclude: set[int] = frozenset()) -> dict:
    """Counts over the questions both runs answered (minus excluded ones)."""
    common = sorted((a.keys() & b.keys()) - exclude)
    only_a = [q for q in common if a[q] and not b[q]]
    only_b = [q for q in common if b[q] and not a[q]]
    return {
        "n": len(common),
        "both_right": sum(a[q] and b[q] for q in common),
        "only_a": only_a,
        "only_b": only_b,
        "both_wrong": sum(not a[q] and not b[q] for q in common),
        "acc_a": round(100 * sum(a[q] for q in common) / len(common), 1) if common else None,
        "acc_b": round(100 * sum(b[q] for q in common) / len(common), 1) if common else None,
        "p_value": mcnemar_exact_p(len(only_a), len(only_b)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired comparison of two eval runs")
    parser.add_argument("run_a")
    parser.add_argument("run_b")
    parser.add_argument("--metric", default="strict", choices=["strict", "any_column_order"])
    parser.add_argument("--exclude-audited", action="store_true",
                        help="leave out questions flagged in eval/data/gold_audit.json")
    args = parser.parse_args()

    runs = [store.get_run(args.run_a), store.get_run(args.run_b)]
    if None in runs:
        raise SystemExit("Unknown run id")
    sets = {store.question_set(run) for run in runs}
    if len(sets) > 1:
        print(f"Warning: the runs use different question sets {sorted(sets)}; only shared questions count.")
    exclude = audited_ids(store.question_set(runs[0])) if args.exclude_audited else set()

    result = paired(store.per_question(args.run_a, args.metric), store.per_question(args.run_b, args.metric),
                    exclude)
    if not result["n"]:
        raise SystemExit(f"No shared questions scored with metric {args.metric!r} (run eval.rescore first?)")
    a, b = (f"{r['config']} {r['run_id']}" for r in runs)
    print(f"Metric: {args.metric}{', excluding audited' if exclude else ''}; {result['n']} shared questions")
    print(f"  A = {a}: {result['acc_a']}%")
    print(f"  B = {b}: {result['acc_b']}%")
    print(f"  both right {result['both_right']}, both wrong {result['both_wrong']}")
    print(f"  only A right: {len(result['only_a'])} {result['only_a']}")
    print(f"  only B right: {len(result['only_b'])} {result['only_b']}")
    print(f"  McNemar exact p = {result['p_value']:.3f}"
          + ("  (could easily be chance)" if result["p_value"] >= 0.05 else "  (unlikely to be chance)"))


if __name__ == "__main__":
    main()
