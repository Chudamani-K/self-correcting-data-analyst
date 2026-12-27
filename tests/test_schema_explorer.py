"""Schema Explorer tests (local only: SQLite + local embeddings, no LLM)."""

from app.agents.schema_explorer import _add_fk_neighbours, explore, inspect_database
from app.schemas import ColumnInfo, ForeignKey, TableInfo
from eval.retrieval_eval import gold_tables


def _table(name: str, fks: list[str] = ()) -> TableInfo:
    return TableInfo(name=name, row_count=1, columns=[ColumnInfo(name="id")],
                     foreign_keys=[ForeignKey(column="x", ref_table=t, ref_column="id") for t in fks])


def test_inspect_reads_keys_and_examples():
    tables = {t.name: t for t in inspect_database("chinook")}
    invoice = tables["Invoice"]
    assert any(fk.ref_table == "Customer" for fk in invoice.foreign_keys)
    assert any(col.primary_key for col in invoice.columns)
    assert all(col.examples for col in invoice.columns if col.name == "BillingCountry")


def test_small_schema_is_shown_in_full():
    summary = explore("How many pets are there?", "pets_1")
    assert not summary.retrieved
    assert len(summary.tables) == summary.total_tables


def test_fk_neighbours_add_bridge_table():
    # orders <- order_items -> products: retrieving orders + products must bring order_items.
    tables = (_table("orders"), _table("products"), _table("order_items", ["orders", "products"]),
              _table("unrelated"))
    assert _add_fk_neighbours(["orders", "products"], tables) == ["orders", "products", "order_items"]


def test_forced_retrieval_filters_by_database():
    summary = explore("Which genre has the most tracks?", "chinook", force_retrieval=True)
    names = {t.name for t in summary.tables}
    assert summary.retrieved and {"Genre", "Track"} <= names


def test_gold_tables_parsed_with_sqlglot():
    sql = "SELECT T1.name FROM singer AS T1 JOIN concert AS T2 ON T1.id = T2.singer_id"
    assert gold_tables(sql) == {"singer", "concert"}
