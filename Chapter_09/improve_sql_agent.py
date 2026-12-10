# improve_sql_agent.py
from release_gate import gate                  # Listing 12.3
from evaluate import evaluate_sql_agent  # exec match, pass^k,
                                         # cost, latency, safety
STAGES = [
    ("prompt-opt", "optimise_prompt.py"),      # Listing 9.7
    ("sft",        "train_sft.py"),            # Listing 9.4
    ("grpo",       "train_grpo.py"),           # Listing 9.6
]

def run_stage(name: str, script: str, baseline: dict) -> dict:
    run_script(script)                          # train
    cand = evaluate_sql_agent(f"ckpt/sql-agent-{name}",
                              split="heldout")  # unseen
    problems = gate(baseline, cand)
    report = {"stage": name, "metrics": cand["summary"],
              "problems": problems}
    if problems:
        report["decision"] = "rejected"
        return report
    inspect_top_reward_samples(name, k=50)      # human review
    report["decision"] = "promoted to canary"
    return report

baseline = evaluate_sql_agent("frontier-prompted",
                              split="heldout")
for name, script in STAGES:
    r = run_stage(name, script, baseline)
    log_report(r)
    if r["decision"].startswith("promoted"):
        baseline = evaluate_sql_agent(f"ckpt/sql-agent-{name}",
                                      split="heldout")
