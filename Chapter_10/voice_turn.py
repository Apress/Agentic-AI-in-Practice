# voice_turn.py
import re
from openai import AsyncOpenAI

client = AsyncOpenAI()
PHRASE_END = re.compile(r"[.!?;:]\s")

async def voice_turn(audio_path: str, agent, speak) -> str:
    with open(audio_path, "rb") as f:
        stt = await client.audio.transcriptions.create(
            model="gpt-4o-mini-transcribe", file=f)
    user_text = stt.text
    buffer, reply = "", ""
    async for chunk, meta in agent.astream(
            {"messages": [("user", user_text)]},
            stream_mode="messages"):
        if meta.get("langgraph_node") != "agent":
            continue
        buffer += chunk.content
        reply += chunk.content
        while (m := PHRASE_END.search(buffer)):
            phrase, buffer = buffer[:m.end()], buffer[m.end():]
            await speak(phrase)          # TTS + playback, async
    if buffer.strip():
        await speak(buffer)
    return reply

async def speak_openai(text: str, play) -> None:
    tts = client.audio.speech.with_streaming_response
    async with tts.create(model="gpt-4o-mini-tts",
                          voice="alloy", input=text,
                          response_format="pcm") as resp:
        async for audio in resp.iter_bytes():
            await play(audio)
