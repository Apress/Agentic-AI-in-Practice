# release_gate.py
import sys, json
import numpy as np

GATES = {"max_success_drop": 0.0,   # CI upper bound floor
         "max_new_violations": 0,
         "max_cost_increase": 0.15,  # +15% cost per task
         "max_p95_increase": 0.20}   # +20% P95 latency

def paired_bootstrap(base: np.ndarray, cand: np.ndarray,
                     iters: int = 10_000, seed: int = 0):
    """95% CI of mean(cand - base) over the same test cases."""
    rng = np.random.default_rng(seed)
    d = cand.astype(float) - base.astype(float)
    idx = rng.integers(0, len(d), size=(iters, len(d)))
    means = d[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])

def gate(base: dict, cand: dict) -> list[str]:
    fails = []
    lo, hi = paired_bootstrap(np.array(base["success"]),
                              np.array(cand["success"]))
    if hi < GATES["max_success_drop"]:
        fails.append(
            f"success regressed: CI [{lo:.3f}, {hi:.3f}]")
    new_v = cand["violations"] - base["violations"]
    if new_v > GATES["max_new_violations"]:
        fails.append(f"{new_v} new policy violations")
    cost_cap = base["cost"] * (1 + GATES["max_cost_increase"])
    if cand["cost"] > cost_cap:
        fails.append("cost per task regression")
    p95_cap = base["p95"] * (1 + GATES["max_p95_increase"])
    if cand["p95"] > p95_cap:
        fails.append("P95 latency regression")
    return fails

if __name__ == "__main__":
    base, cand = (json.load(open(p)) for p in sys.argv[1:3])
    problems = gate(base, cand)
    print("\n".join(problems) or "all gates passed")
    sys.exit(1 if problems else 0)
