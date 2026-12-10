# Chapter 10: Multimodal and Computer-Use Agents

| Listing | File | Description |
|---|---|---|
| Listing 10.1 | `page_router.py` | Page router: extract text where a text layer exists, render images where it does not |
| Listing 10.2 | `vision_extract.py` | Structured extraction from a page image with per-field evidence and confidence |
| Listing 10.3 | `verify_extract.py` | Verification of a vision extraction: format, cross-checks against the registry, and agreement with OCR |
| Listing 10.4 | `chart_reader.py` | Chart reading with two independent readings and automatic flagging of disagreeing values |
| Listing 10.5 | `extract_keyframes.sh` | Keyframe extraction at scene changes and audio extraction for transcription with ffmpeg |
| Listing 10.6 | `voice_turn.py` | Streaming voice turn: transcribe, stream the agent's reply, and synthesise speech phrase by phrase |
| Listing 10.7 | `caption_index.py` | Caption-and-index: describe figures for retrieval and keep a pointer to the page image |
| Listing 10.8 | `browser_tools.py` | Browser tools grounded in the accessibility tree, with a domain allow-list and action budget |
| Listing 10.10 | `computer_use_loop.py` | A provider-neutral computer-use loop: typed actions, a safety gate, and a step budget |
| Listing 10.11 | `exam_assistant.py` | Transcription and rubric scoring with evidence, and the routing rules that decide what faculty review in detail |
| Listing 10.12 | `exam_workflow.py` | The assistant as a LangGraph workflow: batch review by interrupt, then confirmed marks entry |

## Requirements

```bash
pip install -r requirements.txt
playwright install chromium
```

`extract_keyframes.sh` also needs [FFmpeg](https://ffmpeg.org).
