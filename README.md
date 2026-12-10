# Agentic AI in Practice — Source Code (Chapters 4–12)

Dr. G. Dileep Kumar · Apress

Every code listing in the book is provided here as a separate file, organised by chapter. Each chapter folder has a `README.md` that maps listing numbers to files and a `requirements.txt`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.11+
pip install -r Chapter_04/requirements.txt          # per chapter
export OPENAI_API_KEY=...        # and ANTHROPIC_API_KEY where used
```

## Notes

- Files are exactly as printed in the book. Several listings are deliberately partial (they extend an earlier listing or call application-specific helpers such as a data-access layer); the first line of such a file says what it extends, and each chapter README lists any modules that are not included.
- The first line of each listing names its file, and files in the same chapter import from one another by these names (for example `from vision_extract import image_message`).
- Model names (e.g. `gpt-4o`, `gpt-4o-mini`, `claude-3-5-sonnet-20241022`) and speech model names change over time; substitute the current models of your provider.
- Chapter 9 training scripts (TRL, PEFT) need a CUDA GPU.
- Sample outputs shown in the book (traces, reports, JSON cards) are not code and are not included.

## Chapters

| Chapter | Title | Files |
|---|---|---|
| 4 | Stateful Agent Workflows with LangGraph | 12 |
| 5 | Building Tools and MCP Servers | 12 |
| 6 | Memory and Planning in Agents | 10 |
| 7 | Causal Reasoning for Agents | 11 |
| 8 | Multi-Agent Systems | 11 |
| 9 | Reinforcement Learning and Self-Improving Agents | 10 |
| 10 | Multimodal and Computer-Use Agents | 11 |
| 11 | Real-World Applications | 9 |
| 12 | Evaluation, Safety, and Scaling | 8 |
