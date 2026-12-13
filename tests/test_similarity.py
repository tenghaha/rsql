"""Similarity measures pinned to the paper's Figure 2 example."""

from __future__ import annotations

from rsql.linking.items import items_from_sql
from rsql.similarity import jaccard, ngram_jaccard, sql_tokens, token_ngrams

# The exact pair printed in Figure 2 of arXiv:2503.23157v2.
GOLD = (
    "SELECT sname FROM satscores WHERE cname='Contra Costa' AND sname is NOT NULL "
    "ORDER BY NumTstTakr DESC LIMIT 1"
)
GEN = (
    "SELECT school FROM satscores WHERE cname='Contra Costa' AND sname is NOT NULL "
    "ORDER BY NumTstTakr DESC LIMIT 1"
)


def test_tokenizer_keeps_quoted_literal_whole():
    tokens = sql_tokens(GOLD)
    assert len(tokens) == 19
    assert "'contra costa'" in tokens
    assert tokens[0] == "select"


def test_bigram_jaccard_reproduces_paper_0_8():
    # 18 bigrams each, two of them differ -> 16 / 20 = 0.8, exactly the figure's value
    assert len(token_ngrams(sql_tokens(GOLD), 2)) == 18
    assert ngram_jaccard(GEN, GOLD, n=2, unit="token") == 0.8


def test_schema_items_definition():
    gold = items_from_sql(GOLD)
    gen = items_from_sql(GEN)
    assert gold.tables == {"satscores"}
    assert gen.tables == {"satscores"}
    assert gold.columns == {"sname", "cname", "numtsttakr"}
    assert gen.columns == {"school", "sname", "cname", "numtsttakr"}


def test_schema_jaccard_on_figure_pair():
    """4 shared of 5 union -> 0.8.

    The figure prints 0.6, which would require the generated query's set to be missing an
    item it demonstrably uses (its ``AND sname is NOT NULL`` predicate). No symmetric
    definition we can construct reproduces 0.6 from the printed queries, so this project
    follows the definition stated in the text ("the set of used schema items") and records
    the discrepancy in docs/03-rewards.md.
    """
    gold = items_from_sql(GOLD).items
    gen = items_from_sql(GEN).items
    assert len(gold) == 4 and len(gen) == 5
    assert len(gold & gen) == 4
    assert abs(ngram_jaccard(GEN, GOLD) - 0.8) < 1e-9


def test_jaccard_edge_cases():
    assert jaccard(set(), set()) == 1.0
    assert jaccard({"a"}, set()) == 0.0
    assert jaccard({"a", "b"}, {"a", "b"}) == 1.0
    assert jaccard({"a", "b"}, {"b", "c"}) == 1 / 3


def test_short_sequences_fall_back_to_unigrams():
    assert ngram_jaccard("SELECT 1", "SELECT 1") == 1.0
    assert ngram_jaccard("SELECT", "SELECT") == 1.0
    assert ngram_jaccard("SELECT", "DELETE") == 0.0


def test_char_unit_is_available_for_ablation():
    value = ngram_jaccard(GEN, GOLD, n=2, unit="char")
    assert 0.0 < value < 1.0
