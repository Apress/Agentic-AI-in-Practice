vllm serve Qwen/Qwen2.5-7B-Instruct \
  --enable-lora \
  --lora-modules sql-sft=ckpt/sql-agent-sft \
                 sql-grpo=ckpt/sql-agent-grpo \
  --max-lora-rank 16 --port 8000
# Clients: ChatOpenAI(base_url="http://host:8000/v1",
#                     model="sql-grpo", api_key="...")
