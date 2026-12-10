# train_dpo.py
from datasets import Dataset
from peft import AutoPeftModelForCausalLM
from trl import DPOConfig, DPOTrainer
from harvest import dpo_pairs

pairs = Dataset.from_list(dpo_pairs(load_runs(...), margin=1.5))
model = AutoPeftModelForCausalLM.from_pretrained(
    "ckpt/sql-agent-sft", is_trainable=True)

args = DPOConfig(
    output_dir="ckpt/sql-agent-dpo",
    beta=0.1,                    # strength of KL anchoring
    learning_rate=5e-6,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=16,
    num_train_epochs=1,
    bf16=True, report_to="none")

DPOTrainer(model=model, args=args,
           train_dataset=pairs).train()
