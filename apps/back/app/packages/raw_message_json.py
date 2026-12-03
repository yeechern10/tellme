import json
import re

def raw_message_json(raw) -> str:
    """Text JSON from a structured-output raw message.

    include_raw returns an AIMessage. Passing that object to
    model_validate_json raises a json_type error.
    """
    if raw is None:
        return ""

    content = getattr(raw, "content", raw)
    if content is None:
        content = ""
    elif isinstance(content, list):
        chunks = []
        for block in content:
            if isinstance(block, str):
                chunks.append(block)
            elif isinstance(block, dict):
                chunks.append(str(block.get("text") or block.get("content") or ""))
            else:
                text = getattr(block, "text", None)
                if text:
                    chunks.append(str(text))
        content = "".join(chunks)
    if not isinstance(content, str):
        content = str(content)

    # Function-calling output may store structured JSON in tool-call arguments
    # instead of assistant content.
    if not content.strip():
        tool_calls = getattr(raw, "tool_calls", None) or []
        if tool_calls and isinstance(tool_calls[0], dict):
            args = tool_calls[0].get("args")
            if isinstance(args, dict):
                return json.dumps(args, ensure_ascii=False)
            if isinstance(args, str) and args.strip():
                return args.strip()

        additional_kwargs = getattr(raw, "additional_kwargs", {}) or {}
        provider_tool_calls = additional_kwargs.get("tool_calls", [])
        if provider_tool_calls and isinstance(provider_tool_calls[0], dict):
            function = provider_tool_calls[0].get("function") or {}
            arguments = function.get("arguments")
            if isinstance(arguments, str) and arguments.strip():
                return arguments.strip()

    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()
    return text
