# train_sft.py
from datasets import Dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer
from harvest import sft_dataset

runs = load_runs("traces/2026-q3.jsonl")     # Listing 9.2
train = Dataset.from_list(sft_dataset(runs, tau=1.0))

lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                  target_modules="all-linear",
                  task_type="CAUSAL_LM")

args = SFTConfig(
    output_dir="ckpt/sql-agent-sft",
    num_train_epochs=2,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=8,
    learning_rate=1e-4,
    max_length=4096,
    assistant_only_loss=True,     # learn the agent's turns only
    bf16=True,
    logging_steps=10,
    report_to="none")

trainer = SFTTrainer(model="Qwen/Qwen2.5-7B-Instruct",
                     args=args, train_dataset=train,
                     peft_config=lora)
trainer.train()
trainer.save_model()              # writes the LoRA adapter
