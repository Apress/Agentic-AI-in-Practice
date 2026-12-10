from dataclasses import dataclass
from langchain_core.prompts import ChatPromptTemplate


@dataclass(frozen=True)
class PromptSpec:
    name: str
    version: str
    system: str
    human: str = "{input}"

    def build(self) -> ChatPromptTemplate:
        return ChatPromptTemplate.from_messages(
            [("system", self.system), ("human", self.human)]
        )


REGISTRY: dict[str, PromptSpec] = {}


def register(spec: PromptSpec) -> PromptSpec:
    REGISTRY[f"{spec.name}@{spec.version}"] = spec
    return spec


def get(name: str, version: str, required: set[str]) -> ChatPromptTemplate:
    template = REGISTRY[f"{name}@{version}"].build()
    missing = required - set(template.input_variables)
    if missing:
        raise ValueError(f"{name}@{version} lacks variables: {missing}")
    return template


register(PromptSpec(
    name="router",
    version="1.2.0",
    system=("Classify the request into one route: {routes}. "
            'Return JSON: {{"route": "<name>"}}'),
))

prompt = get("router", "1.2.0", required={"routes", "input"})
messages = prompt.format_messages(
    routes="billing, technical, fallback",
    input="My invoice is wrong",
)
for m in messages:
    print(f"{m.type}: {m.content}")
