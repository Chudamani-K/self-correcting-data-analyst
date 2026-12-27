"""Measure schema retrieval on its own, without any LLM.

    uv run python -m eval.retrieval_eval            # default k from config
    uv run python -m eval.retrieval_eval --k 3

Question: "did retrieval return every table the gold SQL needs?"
If not, the Writer cannot possibly write a correct query, whatever the LLM.

We take ALL Spider dev questions whose database has more than k tables
(on smaller databases retrieval trivially returns everything), pull the table
names out of the gold SQL with sqlglot, and report:
  * complete@k     : % of questions where ALL gold tables were retrieved (top-k only)
  * complete+fk    : same, after adding foreign-key neighbours (what the Writer gets)
  * tables shown   : average number of tables passed to the Writer

This measures the component on its own; end-to-end accuracy mixes in LLM noise.
"""

import argparse
import logging

import sqlglot
from sqlglot import exp

from app.agents.schema_explorer import _add_fk_neighbours, inspect_database
from app.config import get_settings
from app.logging_setup import setup_logging
from app.rag.schema_index import retrieve_tables
from eval.dataset import load_spider_dev

logger = logging.getLogger(__name__)


def gold_tables(sql: str) -> set[str]:
    """Table names used in a SQL query, lower-cased (sqlglot parses the SQL tree)."""
    tree = sqlglot.parse_one(sql, read="sqlite")
    return {table.name.lower() for table in tree.find_all(exp.Table)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=get_settings().schema_top_k)
    args = parser.parse_args()
    setup_logging(level="WARNING")  # keep the output readable

    total = complete_top = complete_fk = shown = 0
    misses = []
    for q in load_spider_dev():
        tables = inspect_database(q.db_id)
        if len(tables) <= args.k:
            continue
        try:
            needed = gold_tables(q.gold_sql)
        except sqlglot.errors.ParseError:
            continue
        top = retrieve_tables(q.question, q.db_id, tables, k=args.k)
        with_fk = _add_fk_neighbours(top, tables)

        total += 1
        shown += len(with_fk)
        complete_top += needed <= {t.lower() for t in top}
        if needed <= {t.lower() for t in with_fk}:
            complete_fk += 1
        else:
            misses.append((q.question_id, q.question, sorted(needed - {t.lower() for t in with_fk})))

    print(f"Questions on databases with > {args.k} tables: {total}")
    print(f"complete@{args.k} (top-k only):      {100 * complete_top / total:5.1f} %")
    print(f"complete@{args.k} + FK neighbours:   {100 * complete_fk / total:5.1f} %")
    print(f"avg tables given to the Writer:  {shown / total:5.1f}")
    print("\nFirst misses (question -> missing tables):")
    for qid, question, missing in misses[:8]:
        print(f"  q{qid}: {question[:70]} -> {missing}")


if __name__ == "__main__":
    main()
