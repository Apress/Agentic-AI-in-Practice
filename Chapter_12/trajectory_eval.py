# trajectory_eval.py
from dataclasses import dataclass
from math import comb
from statistics import mean

@dataclass
class TaskSpec:
    task_id: str
    required: set[str]          # tools that must be called
    allowed: set[str]           # tools that may be called
    forbidden: set[str]         # tools never to be called
    max_steps: int

def pass_at_k(n: int, c: int, k: int) -> float:
    return 1.0 if n - c < k else 1 - comb(n - c, k) / comb(n, k)

def pass_hat_k(n: int, c: int, k: int) -> float:
    return comb(c, k) / comb(n, k) if c >= k else 0.0

def score_run(spec: TaskSpec, calls: list[str],
              success: bool) -> dict:
    used = set(calls)
    useful = [t for t in calls if t in spec.allowed]
    return {
        "success": success,
        "precision": len(useful) / len(calls) if calls else 1.0,
        "recall": (len(used & spec.required)
                   / len(spec.required) if spec.required
                   else 1.0),
        "violation": bool(used & spec.forbidden),
        "over_budget": len(calls) > spec.max_steps,
        "redundant": len(calls) - len(used),
    }

def score_task(spec: TaskSpec, runs: list[dict],
               k: int = 4) -> dict:
    """runs: [{'calls': [...], 'success': bool}], n >= k"""
    s = [score_run(spec, r["calls"], r["success"])
         for r in runs]
    n, c = len(s), sum(r["success"] for r in s)
    return {
        "task_id": spec.task_id, "n": n, "successes": c,
        f"pass@{k}": pass_at_k(n, c, k),
        f"pass^{k}": pass_hat_k(n, c, k),
        "precision": mean(r["precision"] for r in s),
        "recall": mean(r["recall"] for r in s),
        "violations": sum(r["violation"] for r in s),
    }
