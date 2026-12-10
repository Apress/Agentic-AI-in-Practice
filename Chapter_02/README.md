# Chapter 2: Building Your First Agent with LangChain

| Listing | File | Description |
|---|---|---|
| Listing 2.1 | `production_chain.py` | Production LCEL chain: provider fallback, retry logic, and async streaming |
| Listing 2.2 | `production_tools.py` | Production tool: Pydantic validation, rate limiting, and structured audit logging |
| Listing 2.3 | `sandboxed_exec.py` | Sandboxed Python executor with timeout and output limits |
| Listing 2.4 | `langsmith.env` | LangSmith environment configuration |
| Listing 2.5 | `langsmith_observability.py` | LangSmith tracing with regression evaluation pipeline |
| Listing 2.6 | `hybrid_memory.py` | Production hybrid memory: summary buffer with Redis persistence and entity tracking |
| Listing 2.7 | `production_agent.py` | Production ReAct agent: tiered LLM, full hardening, and cost tracking |
| Listing 2.8 | `resilience.py` | Circuit breaker with exponential backoff for production resilience |
| Listing 2.9 | `security.py` | Production prompt injection detection and hardened system prompt |
| Listing 2.10 | `parallel_execution.py` | Parallel tool execution reduces latency from sum to max of individual tool latencies |
| Listing 2.11 | `research_assistant_api.py` | Production Research Assistant: FastAPI service with full observability and error handling |

## Requirements

```bash
pip install -r requirements.txt
```

`langsmith.env` holds the LangSmith environment variables; replace the key with your own.

Chapters 1–3 were written against LangChain 0.2/0.3 (`AgentExecutor`, `langchain.memory`); pin `langchain<1.0` to run them unchanged.
