# chart_reader.py
from pydantic import BaseModel
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from vision_extract import image_message

class Point(BaseModel):
    series: str
    x: str
    y: float

class ChartData(BaseModel):
    title: str
    y_unit: str
    points: list[Point]

READERS = [
    ChatOpenAI(model="gpt-4o", temperature=0),
    ChatAnthropic(model="claude-3-5-sonnet-20241022",
                  temperature=0),
]
ASK = ("Read every data point in this chart. Use the axis "
       "labels exactly as printed. If a value lies between "
       "gridlines, estimate it and do not round to a gridline.")

def read_chart(png_b64: str, tol: float = 0.05) -> dict:
    a, b = (m.with_structured_output(ChartData)
            .invoke([image_message(png_b64, ASK)])
            for m in READERS)
    vb = {(p.series, p.x): p.y for p in b.points}
    agreed, flagged = [], []
    for p in a.points:
        other = vb.get((p.series, p.x))
        scale = max(abs(p.y), 1e-9)
        close = (other is not None
                 and abs(p.y - other) / scale <= tol)
        if close:
            agreed.append(p)
        else:
            flagged.append({"series": p.series, "x": p.x,
                            "a": p.y, "b": other})
    seen_a = {(p.series, p.x) for p in a.points}
    for (series, x), y in vb.items():      # read only by b
        if (series, x) not in seen_a:
            flagged.append({"series": series, "x": x,
                            "a": None, "b": y})
    return {"title": a.title, "unit": a.y_unit,
            "agreed": agreed, "flagged": flagged}
