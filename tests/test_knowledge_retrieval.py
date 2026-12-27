"""Config 4: few-shot examples and glossary retrieval.

These use Chroma with the local embedding model (no LLM, no network once the
model is downloaded). The leakage tests guard the Spider eval while few-shot
retrieval is on.
"""

import json

import pytest

from app.agents.writer import KNOWLEDGE_RULES
from app.config import get_settings
from app.rag.examples import normalise, retrieve_examples, spider_train_examples
from app.rag.glossary import glossary_to_prompt, retrieve_glossary

SPIDER = get_settings().spider_dir
needs_spider_train = pytest.mark.skipif(not (SPIDER / "train_spider.json").exists(),
                                        reason="run scripts.download_data first")


@needs_spider_train
def test_spider_train_and_dev_use_different_databases():
    train = json.loads((SPIDER / "train_spider.json").read_text(encoding="utf-8"))
    dev = json.loads((SPIDER / "dev.json").read_text(encoding="utf-8"))
    assert not {t["db_id"] for t in train} & {d["db_id"] for d in dev}


@needs_spider_train
def test_no_dev_question_text_is_in_the_example_pool():
    dev = json.loads((SPIDER / "dev.json").read_text(encoding="utf-8"))
    dev_questions = {normalise(d["question"]) for d in dev}
    assert not any(normalise(e["question"]) in dev_questions for e in spider_train_examples())


@needs_spider_train
def test_spider_questions_get_examples_from_other_databases_only():
    examples = retrieve_examples("How many singers do we have?", "concert_singer")
    assert len(examples) == 3
    assert all(e["source"] == "spider_train" and e["db_id"] != "concert_singer" for e in examples)


def test_chinook_questions_get_curated_chinook_examples():
    examples = retrieve_examples("How many active customers do we have?", "chinook")
    assert all(e["source"] == "curated" and e["db_id"] == "chinook" for e in examples)
    assert any("active customers" in e["question"].lower() for e in examples)


def test_glossary_finds_the_business_term():
    entries = retrieve_glossary("How many active customers do we have?", "chinook")
    assert entries and entries[0][0].startswith("active customer:")


def test_glossary_stays_quiet_for_unrelated_questions():
    assert retrieve_glossary("List all albums by AC/DC", "chinook") == []
    assert glossary_to_prompt([]) == ""


def test_databases_without_a_glossary_get_nothing():
    assert retrieve_glossary("What is the total revenue?", "concert_singer") == []


def test_writer_prompt_puts_knowledge_before_the_question(monkeypatch):
    """The Writer must see the glossary + examples, and the question must stay last."""
    from app.agents import writer

    seen = {}

    def fake_invoke(schema, messages):
        seen["user"] = messages[-1].content
        raise RuntimeError("stop here")  # we only want the prompt

    monkeypatch.setattr(writer, "invoke_structured", fake_invoke)
    try:
        writer.write_sql("How many active customers?", "Table Customer(...)", attempts=[],
                         knowledge_text="Business glossary:\n- active customer: ...")
    except RuntimeError:
        pass
    user = seen["user"]
    assert user.index("Business glossary") < user.index(KNOWLEDGE_RULES) < user.index("Question:")
