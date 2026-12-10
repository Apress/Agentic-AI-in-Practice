# sql_rewards.py
import re, sqlite3
from collections import Counter

# Same schema, different rows: a query must be right on all
# of them (a "test suite" of databases), not just on one.
DB_PATHS = [f"file:campus_v{i}.db?mode=ro" for i in (1, 2, 3)]
SQL_RE = re.compile(r"<sql>(.*?)</sql>", re.S | re.I)

def extract_sql(text: str) -> str | None:
    m = SQL_RE.search(text)
    return m.group(1).strip() if m else None

def run(sql: str, db: str, max_steps: int = 2_000_000):
    con = sqlite3.connect(db, uri=True)
    # abort runaway queries after ~max_steps VM instructions
    con.set_progress_handler(lambda: 1, max_steps)
    try:
        return Counter(map(tuple, con.execute(sql).fetchall()))
    finally:
        con.close()

def _text(c) -> str:                # standard or chat format
    return c if isinstance(c, str) else c[-1]["content"]

def matches(sql: str, gold: str) -> bool:
    return all(run(sql, db) == run(gold, db) for db in DB_PATHS)

def execution_reward(prompts, completions, gold_sql,
                     **kwargs) -> list[float]:
    """1.0 if results equal the gold results on every DB."""
    out = []
    for comp, gold in zip(completions, gold_sql):
        sql = extract_sql(_text(comp))
        if sql is None or not sql.lower().startswith("select"):
            out.append(0.0)
            continue
        try:
            out.append(1.0 if matches(sql, gold) else 0.0)
        except sqlite3.Error:
            out.append(0.0)
    return out

def format_reward(prompts, completions,
                  **kwargs) -> list[float]:
    """Small bonus for exactly one well-formed <sql> block."""
    return [0.1 if len(SQL_RE.findall(_text(c))) == 1 else 0.0
            for c in completions]

def length_penalty(prompts, completions,
                   **kwargs) -> list[float]:
    """Bounded penalty for rambling (max -0.1)."""
    return [-min(len(_text(c)) / 20000, 0.1)
            for c in completions]
