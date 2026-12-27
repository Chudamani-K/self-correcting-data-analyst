"""The extra metric, the gold audit, the fresh splits and the paired test.
No LLM, no network. The re-scoring tests use a temporary app database."""

import json

import pytest

from eval.compare import mcnemar_exact_p, paired
from eval.dataset import SPLIT_SIZES, load_sample, load_split, split_path
from eval.metrics import results_match, results_match_any_column_order
from eval.scores import AUDIT_PATH, audited_ids


# ----------------------------------------------------------------------------- metric
def test_swapped_columns_match_only_with_the_new_metric():
    gold, pred = [("USA", "Julia")], [("Julia", "USA")]  # the q459 case
    assert not results_match(gold, pred, "SELECT country_code, first_name ...")
    assert results_match_any_column_order(gold, pred, "SELECT country_code, first_name ...")


def test_any_column_order_still_needs_the_same_rows():
    assert not results_match_any_column_order([("a", 1)], [(2, "a")], "SELECT x, y FROM t")
    assert not results_match_any_column_order([("a", 1)], [("a", 1, "extra")], "SELECT x, y FROM t")
    assert not results_match_any_column_order([("a",), ("a",)], [("a",)], "SELECT x FROM t")  # duplicates count


def test_any_column_order_keeps_row_order_when_gold_sorts():
    gold, pred = [(1, "a"), (2, "b")], [("b", 2), ("a", 1)]
    assert not results_match_any_column_order(gold, pred, "SELECT n, s FROM t ORDER BY n")
    assert results_match_any_column_order(gold, pred, "SELECT n, s FROM t")


def test_wide_results_use_column_signatures():
    gold = [tuple(range(8)), tuple(range(10, 18))]
    pred = [tuple(reversed(row)) for row in gold]  # 8 columns: too many to try every order
    assert results_match_any_column_order(gold, pred, "SELECT * FROM t")


# ----------------------------------------------------------------------------- gold audit
def test_audit_covers_only_the_reviewed_sample():
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    sample_ids = {q.question_id for q in load_sample(50)}
    flagged = [item["question_id"] for item in audit["questions"]]
    assert len(flagged) == len(set(flagged)), "a question is listed twice"
    assert set(flagged) <= sample_ids
    assert all(item["verdict"] in {"gold_defect", "ambiguous"} and item["reason"] for item in audit["questions"])
    assert audited_ids("sample_50") == set(flagged)
    assert audited_ids("test") == set()  # the fresh splits are never audited


# ----------------------------------------------------------------------------- splits
needs_splits = pytest.mark.skipif(not all(split_path(n).exists() for n in SPLIT_SIZES),
                                  reason="splits not created yet (run eval.run_eval --split tune once)")


@needs_splits
def test_splits_are_disjoint_from_each_other_and_from_the_seen_sample():
    tune, test = ({q.question_id for q in load_split(n)} for n in ("tune", "test"))
    seen = {q.question_id for q in load_sample(50)}
    assert len(tune) == SPLIT_SIZES["tune"] and len(test) == SPLIT_SIZES["test"]
    assert not tune & test and not tune & seen and not test & seen


# ----------------------------------------------------------------------------- paired test
def test_mcnemar_known_values():
    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(1, 5) == pytest.approx(0.21875)   # 2 * 7/64
    assert mcnemar_exact_p(0, 6) == pytest.approx(0.03125)   # 2 * 1/64
    assert mcnemar_exact_p(5, 1) == mcnemar_exact_p(1, 5)    # symmetric


def test_paired_counts_and_exclusion():
    a = {1: True, 2: True, 3: False, 4: False, 5: True}
    b = {1: True, 2: False, 3: True, 4: False, 6: True}       # q5/q6 not shared
    result = paired(a, b)
    assert result["n"] == 4 and result["both_right"] == 1 and result["both_wrong"] == 1
    assert result["only_a"] == [2] and result["only_b"] == [3]
    assert paired(a, b, exclude={2, 3})["n"] == 2


# ----------------------------------------------------------------------------- old results untouched
def test_rescoring_writes_a_separate_table_and_keeps_the_stored_score(tmp_path, monkeypatch):
    from eval import store
    from eval.rescore import rescore_run

    from types import SimpleNamespace
    monkeypatch.setattr(store, "get_settings", lambda: SimpleNamespace(app_db_path=tmp_path / "app.sqlite"))
    store.start_run("r1", "baseline", "test-model", 1, "sample_50")
    gold = "SELECT Name, ArtistId FROM Artist WHERE ArtistId = 1"
    store.save_result("r1", store.QuestionResult(
        question_id=459, db_id="chinook", question="q", gold_sql=gold,
        pred_sql="SELECT ArtistId, Name FROM Artist WHERE ArtistId = 1",  # same answer, columns swapped
        correct=False, category="wrong_result", latency_s=0, input_tokens=0, output_tokens=0, cost_usd=0))

    assert rescore_run("r1") == 1
    assert rescore_run("r1") == 0  # already done: nothing recomputed
    assert store.per_question("r1", "strict") == {459: False}          # stored score unchanged
    assert store.per_question("r1", "any_column_order") == {459: True}
    assert store.question_set(store.get_run("r1")) == "sample_50"


def test_runs_from_before_the_splits_count_as_the_original_sample():
    from eval import store
    assert store.question_set({"question_set": None, "n_questions": 50}) == "sample_50"
