import json
import logging
import math
import socket
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def generate_rewards(base_url, model, messages, temperature, sample_count, max_tokens,
                     timeout_seconds=1200):
    """Request reward candidates from a local chat-completions server."""
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("llm_timeout_seconds must be finite and positive")
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    responses = []
    usage = dict.fromkeys(("prompt_tokens", "completion_tokens", "total_tokens"), 0)

    while len(responses) < sample_count:
        count = 1
        request = Request(
            endpoint,
            data=json.dumps({
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "n": count,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        logging.info("Requesting Qwen candidate %s/%s (max_tokens=%s, read timeout=%ss)",
                     len(responses) + 1, sample_count, max_tokens, timeout_seconds)
        try:
            with urlopen(request, timeout=timeout_seconds) as reply:
                result = json.load(reply)
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Model server at {endpoint} returned HTTP {exc.code}: {detail}") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise RuntimeError(
                f"Qwen candidate {len(responses) + 1}/{sample_count} at {endpoint} timed out "
                f"after {timeout_seconds}s waiting for a response. Inspect the vLLM server log; "
                "if generation is still progressing, increase llm_timeout_seconds or lower "
                "llm_max_tokens. This does not indicate an Isaac Gym training failure."
            ) from exc
        except URLError as exc:
            raise RuntimeError(f"Request to {model} at {endpoint} failed: {exc}") from exc

        choices = result["choices"]
        if len(choices) != count or any(not choice["message"].get("content") for choice in choices):
            raise RuntimeError(f"Expected {count} nonempty completions from {model} at {endpoint}")
        responses.extend(choices)
        for key in usage:
            usage[key] += (result.get("usage") or {}).get(key, 0)

    return responses, usage
