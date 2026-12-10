# tool_selection_eval.py
from collections import Counter
from langchain_openai import ChatOpenAI

def evaluate_selection(tools: list, cases: list[dict],
                       model: str = "gpt-4o-mini") -> dict:
    """cases: [{'request': str, 'tool': str|None,
                'args': {name: expected}}]"""
    llm = ChatOpenAI(model=model, temperature=0) \
              .bind_tools(tools)
    pairs, arg_ok = Counter(), []
    for c in cases:
        calls = llm.invoke(c["request"]).tool_calls
        got = calls[0]["name"] if calls else None
        pairs[(c["tool"], got)] += 1
        if got == c["tool"] and calls:
            args = calls[0]["args"]
            want = c.get("args", {})
            arg_ok.append(all(args.get(k) == v
                              for k, v in want.items()))
    correct = sum(n for (t, g), n in pairs.items() if t == g)
    off = {(t, g): n for (t, g), n in pairs.items() if t != g}
    worst = max(off, key=off.get) if off else None
    return {"selection_acc": correct / len(cases),
            "arg_acc": sum(arg_ok) / max(len(arg_ok), 1),
            "most_confused": worst}
