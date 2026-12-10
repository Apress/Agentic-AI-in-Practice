# harvest.py
import json, random
from itertools import combinations
from langchain_core.messages import convert_to_openai_messages

def to_example(run: dict) -> dict:
    """run: {'task_id','messages','reward','judge','safe'}"""
    msgs = convert_to_openai_messages(run["messages"])
    return {"messages": msgs,
            "task_id": run["task_id"]}

def sft_dataset(runs: list[dict], tau: float = 1.0,
                per_task: int = 3) -> list[dict]:
    """Eq. 9.7: keep safe runs with reward >= tau, at most
    `per_task` per task to avoid over-weighting easy tasks."""
    by_task: dict[str, list] = {}
    for r in runs:
        if r["safe"] and r["reward"] >= tau:
            by_task.setdefault(r["task_id"], []).append(r)
    data = []
    for task, rs in by_task.items():
        rs.sort(key=lambda r: len(r["messages"]))  # short first
        data += [to_example(r) for r in rs[:per_task]]
    random.shuffle(data)
    return data

def dpo_pairs(runs: list[dict], margin: float = 1.0
              ) -> list[dict]:
    """Pairs on the same task whose judge scores differ by
    at least `margin` (scores 1-5)."""
    by_task: dict[str, list] = {}
    for r in runs:
        by_task.setdefault(r["task_id"], []).append(r)
    pairs = []
    for rs in by_task.values():
        for a, b in combinations(rs, 2):
            if abs(a["judge"] - b["judge"]) < margin:
                continue
            w, l = (a, b) if a["judge"] > b["judge"] else (b, a)
            msgs_w = convert_to_openai_messages(w["messages"])
            msgs_l = convert_to_openai_messages(l["messages"])
            prompt = msgs_w[:1]                   # user turn
            pairs.append({"prompt": prompt,
                          "chosen": msgs_w[1:],
                          "rejected": msgs_l[1:]})
    return pairs
