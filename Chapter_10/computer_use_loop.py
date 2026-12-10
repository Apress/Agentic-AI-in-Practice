# computer_use_loop.py
import logging
from typing import Literal
from pydantic import BaseModel

class Action(BaseModel):
    kind: Literal["click", "type", "key", "scroll",
                  "wait", "done", "ask_human"]
    x: int | None = None
    y: int | None = None
    text: str | None = None
    reason: str                        # for the audit log

SENSITIVE = ("pay", "submit", "send", "delete", "confirm",
             "transfer", "purchase")

log = logging.getLogger("audit")

def audit(step: int, a: Action) -> None:
    log.info("cua_action", extra={"step": step,
                                  **a.model_dump()})

def is_sensitive(a: Action) -> bool:
    words = f"{a.reason} {a.text or ''}".lower()
    return any(w in words for w in SENSITIVE)

async def run_task(task: str, vm, decide, ask_human,
                   max_steps: int = 40) -> str:
    history: list[str] = []
    for step in range(max_steps):
        shot = await vm.screenshot()            # PNG bytes
        a: Action = await decide(task, shot, history[-8:])
        audit(step, a)
        if a.kind == "done":
            return a.reason
        if a.kind == "ask_human" or is_sensitive(a):
            if not await ask_human(task, shot, a):
                return "stopped: human declined"
        await vm.perform(a)                     # mouse/keyboard
        await vm.wait_until_stable()
        history.append(f"{a.kind} {a.x},{a.y} {a.text or ''}"
                       f" -- {a.reason}")
    return "stopped: step budget exhausted"
