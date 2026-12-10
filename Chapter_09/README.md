# Chapter 9: Reinforcement Learning and Self-Improving Agents

| Listing | File | Description |
|---|---|---|
| Listing 9.1 | `sql_rewards.py` | Verifiable rewards for text-to-SQL: execution match, format, and a bounded efficiency penalty |
| Listing 9.2 | `harvest.py` | Harvesting training data from agent traces: successful trajectories for SFT and ranked pairs for DPO |
| Listing 9.3 | `distill.py` | Verified distillation: sample several teacher attempts per task and keep only those that pass the verifier |
| Listing 9.4 | `train_sft.py` | Supervised fine-tuning on successful agent trajectories with LoRA, training on assistant turns only |
| Listing 9.5 | `train_dpo.py` | Direct Preference Optimisation on judge-ranked trajectory pairs, starting from the SFT adapter |
| Listing 9.6 | `train_grpo.py` | GRPO with verifiable SQL rewards: group sampling, weighted rewards, and KL regularisation |
| Listing 9.7 | `optimise_prompt.py` | Optimising a text-to-SQL program with DSPy using the same execution metric as the RL reward |
| Listing 9.8 | `serve_lora_adapters.sh` | Serving a base model with two LoRA adapters behind an OpenAI-compatible endpoint |
| Listing 9.9 | `variant_router.py` | Thompson-sampling router over gated variants, with a guard-rail minimum share for the baseline |
| Listing 9.10 | `improve_sql_agent.py` | Staged improvement pipeline: prompt optimisation, SFT, GRPO, each behind the same release gate |

## Requirements

```bash
pip install -r requirements.txt
```

`serve_lora_adapters.sh` needs [vLLM](https://docs.vllm.ai) and a GPU; the training scripts need a CUDA GPU.

## Modules not included

These listings import modules that belong to your own application or to earlier chapters:

- `evaluate` (your evaluation harness from Chapter 12)
- `release_gate` — provided in `Chapter_12/release_gate.py`; copy it alongside
