"""OpenAI adapter. No network call at import time; no automatic retry."""
import json
import logging
import time

from config import OPENAI_API_KEY, OPENAI_MODEL

logger = logging.getLogger(__name__)
_client = None


def _get_client():
    global _client
    if _client is None:
        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is not set. Configure it locally and restart.")
        from openai import OpenAI
        _client = OpenAI(api_key=OPENAI_API_KEY, max_retries=0, timeout=60.0)
    return _client


def classify_openai(user_message, system_prompt, tool_schema, validate, model=OPENAI_MODEL):
    """Use forced, strict function calling; normalize to the existing result contract."""
    from openai import OpenAIError
    start = time.perf_counter()
    client = _get_client()
    usage = None

    def row(category, confidence, reason):
        return {
            "category": category, "confidence": confidence, "reason": reason,
            "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "latency_seconds": round(time.perf_counter() - start, 3),
        }

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system_prompt},
                      {"role": "user", "content": user_message}],
            tools=[{"type": "function", "function": {
                "name": tool_schema["name"], "description": tool_schema["description"],
                "parameters": tool_schema["input_schema"], "strict": True}}],
            tool_choice={"type": "function", "function": {"name": tool_schema["name"]}},
            parallel_tool_calls=False, max_completion_tokens=512,
            store=False,
        )
    except OpenAIError as exc:
        logger.warning("OpenAI request failed: %s", type(exc).__name__)
        return row("error", 0.0, f"OpenAI API error ({type(exc).__name__}).")
    usage = response.usage
    try:
        choice = response.choices[0]
        message = choice.message
        calls = message.tool_calls or []
        # A live response returned "stop" with a complete named function call.
        # Require the actual call and validated arguments, not just its finish label.
        if (choice.finish_reason not in ("tool_calls", "stop") or getattr(message, "refusal", None)
                or len(calls) != 1 or getattr(calls[0], "type", None) != "function"
                or calls[0].function.name != tool_schema["name"]):
            raise ValueError("Expected one complete classification function call.")
        result = validate(json.loads(calls[0].function.arguments))
    except (ValueError, TypeError, KeyError, AttributeError, IndexError):
        return row("error", 0.0, "OpenAI function output was incomplete or invalid.")
    return row(*result)
