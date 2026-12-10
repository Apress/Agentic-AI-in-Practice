# optimise_prompt.py
import dspy
from sql_rewards import matches

dspy.configure(lm=dspy.LM("openai/gpt-4o-mini", temperature=0))

class TextToSQL(dspy.Signature):
    """Write one SQLite SELECT query answering the question."""
    schema: str = dspy.InputField()
    question: str = dspy.InputField()
    sql: str = dspy.OutputField(desc="a single SQLite query")

program = dspy.ChainOfThought(TextToSQL)

def exec_match(example, pred, trace=None) -> float:
    try:
        return float(matches(pred.sql, example.gold_sql))
    except Exception:
        return 0.0

trainset = [dspy.Example(schema=s, question=q, gold_sql=g)
            .with_inputs("schema", "question")
            for s, q, g in load_tasks("sql_tasks.jsonl")]

opt = dspy.MIPROv2(metric=exec_match, auto="light")
compiled = opt.compile(program, trainset=trainset[:200],
                       valset=trainset[200:300])
compiled.save("sql_program.json")
