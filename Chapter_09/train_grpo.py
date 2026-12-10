# train_grpo.py
from datasets import load_dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer
from sql_rewards import (execution_reward, format_reward,
                         length_penalty)

SYSTEM = ("Given the schema, write one SQLite query that "
          "answers the question. Reply as <sql>...</sql>.")

def to_prompt(ex):
    return {"prompt": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content":
            f"Schema:\n{ex['schema']}\n\nQ: {ex['question']}"}]}

# columns: schema, question, gold_sql (gold_sql -> reward kwarg)
train = load_dataset("json", data_files="sql_tasks.jsonl",
                     split="train").map(to_prompt)

args = GRPOConfig(
    output_dir="ckpt/sql-agent-grpo",
    num_generations=8,             # G in Eq. 9.5
    max_completion_length=512,
    temperature=0.9,
    beta=0.04,                     # KL penalty in Eq. 9.1
    learning_rate=1e-6,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=4,
    reward_weights=[1.0, 1.0, 1.0],
    bf16=True, report_to="none")

trainer = GRPOTrainer(
    model="ckpt/sql-agent-sft-merged",
    reward_funcs=[execution_reward, format_reward,
                  length_penalty],
    args=args, train_dataset=train,
    peft_config=LoraConfig(r=16, lora_alpha=32,
                           target_modules="all-linear",
                           task_type="CAUSAL_LM"))
trainer.train()
