"""Pure similarity measures shared by the rewards and the offline judge proxy.

Nothing here imports torch or touches the network, which matters twice:

* reward 4/5 and the mock judge must agree on the exact same numbers, so the definition
  lives in one place;
* the paper's Figure 2 fixes both numbers for one example pair (0.6 schema Jaccard,
  0.8 bigram Jaccard), and ``tests/test_similarity.py`` pins them.
"""

from __future__ import annotations

import re

__all__ = ["sql_tokens", "token_ngrams", "jaccard", "ngram_jaccard", "schema_jaccard"]

# A word (identifiers, keywords, numbers), a quoted string literal, an operator, or a
# single punctuation character. The quoted-literal branch must come first so that
# 'Contra Costa' stays one token -- that is what makes the paper's 0.8 example reproducible.
_TOKEN_RE = re.compile(
    r"'(?:[^']|'')*'"          # 'literal'
    r'|"(?:[^"]|"")*"'          # "literal"
    r"|[A-Za-z_][A-Za-z0-9_$.]*"  # identifier / keyword
    r"|<>|<=|>=|!=|=|<|>|\+|-|\*|/|,|\(|\)|;|\."  # operators / punctuation
    r"|\S"
)


def sql_tokens(sql: str) -> list[str]:
    """Lower-cased token list of a SQL string."""
    if not sql:
        return []
    return [token.lower() for token in _TOKEN_RE.findall(sql)]


def token_ngrams(tokens: list[str], n: int = 2) -> set[tuple]:
    """Set of n-grams; sequences shorter than ``n`` fall back to unigrams."""
    if not tokens:
        return set()
    if len(tokens) < n:
        return {(token,) for token in tokens}
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def char_ngrams(text: str, n: int = 2) -> set[str]:
    text = re.sub(r"\s+", " ", (text or "").strip().lower())
    if len(text) < n:
        return {text} if text else set()
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def jaccard(left: set, right: set) -> float:
    """``|A & B| / |A | B|``; two empty sets count as a perfect match."""
    if not left and not right:
        return 1.0
    union = left | right
    if not union:
        return 1.0
    return len(left & right) / len(union)


def ngram_jaccard(pred_sql: str, gold_sql: str, n: int = 2, unit: str = "token") -> float:
    """Reward 5: Jaccard over n-grams of the candidate and gold SQL.

    ``unit="token"`` (default, and the only reading consistent with the paper's 0.8
    example) uses word/operator tokens; ``unit="char"`` is available for ablation.
    """
    if unit == "char":
        return jaccard(char_ngrams(pred_sql, n), char_ngrams(gold_sql, n))
    left = token_ngrams(sql_tokens(pred_sql), n)
    right = token_ngrams(sql_tokens(gold_sql), n)
    return jaccard(left, right)


def schema_jaccard(pred_items: set[str], gold_items: set[str]) -> float:
    """Reward 4: Jaccard over ``{table} U {table.column}`` schema items."""
    return jaccard(set(pred_items), set(gold_items))
