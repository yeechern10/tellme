"""A scripted chat model for the chat agent tests: plays AIMessages (with tool calls) in order and records
every message list it was given, so tests can check what the model saw."""

from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from pydantic import Field


class ScriptedChatModel(GenericFakeChatModel):
    received: list = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):  # the script decides which tools to call
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any):
        self.received.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def scripted(*steps) -> ScriptedChatModel:
    """Each step is reply text (str) or a tool call: (name, args) or a list of them."""
    messages = []
    for i, step in enumerate(steps):
        if isinstance(step, str):
            messages.append(AIMessage(content=step))
        else:
            calls = step if isinstance(step, list) else [step]
            messages.append(AIMessage(content="", tool_calls=[{"id": f"call_{i}_{j}", "name": name, "args": args}
                                                              for j, (name, args) in enumerate(calls)]))
    return ScriptedChatModel(messages=iter(messages))
