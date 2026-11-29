"""TAMU AI Chat transport and structured response validation."""

import json
import os
import subprocess


API_KEY_ENV = "TAMU_CHAT_API_KEY"
DEFAULT_MODEL = "protected.gpt-5.4-mini"
_COMPLETIONS_URL = "https://chat-api.tamu.ai/openai/chat/completions"


class APIError(Exception):
    """The gateway or transport could not complete a request."""


class TamuClient:
    def __init__(self, key: str, *, timeout: int = 90):
        if not key or any(ord(char) < 32 or ord(char) == 127 for char in key):
            raise ValueError("The TAMU API key must be a nonempty single line")
        self._key = key
        self.timeout = timeout

    def complete(self, body: dict) -> dict:
        # Supply credentials through stdin and restrict curl to the fixed HTTPS endpoint.
        authorization = json.dumps(f"Authorization: Bearer {self._key}")
        data = json.dumps(json.dumps(body, ensure_ascii=False), ensure_ascii=False)
        config = f"header = {authorization}\ndata-binary = {data}\n"
        command = [
            "curl", "--disable", "-sS", "--config", "-", "--proto", "=https",
            "--max-time", str(self.timeout), "--header", "Accept: application/json",
            "--header", "Content-Type: application/json",
            "--write-out", "\n%{http_code}\n%{redirect_url}\n%header{cf-mitigated}",
            _COMPLETIONS_URL,
        ]
        env = {name: value for name, value in os.environ.items() if name != API_KEY_ENV}
        try:
            result = subprocess.run(
                command, input=config.encode("utf-8"), capture_output=True,
                timeout=self.timeout + 5, env=env,
            )
        except FileNotFoundError as error:
            raise APIError("TAMU training augmentation requires curl on your PATH") from error
        except (OSError, subprocess.TimeoutExpired) as error:
            raise APIError("TAMU AI Chat transport failed") from error
        if result.returncode:
            raise APIError(f"TAMU AI Chat transport failed (curl exit {result.returncode})")

        parts = result.stdout.rsplit(b"\n", 3)
        if len(parts) != 4 or not parts[1].isdigit() or parts[1] == b"000":
            raise APIError("TAMU AI Chat returned no HTTP status")
        raw, code, redirect, mitigation = parts
        status = int(code)
        if mitigation == b"challenge" or b"cloudflareaccess.com" in redirect.lower():
            raise APIError(f"TAMU AI Chat requires Cloudflare sign-in (HTTP {status})")
        if 300 <= status < 400 or status in (401, 403):
            raise APIError(f"TAMU AI Chat refused access (HTTP {status}). Check your account and API key.")
        if not 200 <= status < 300:
            raise APIError(f"TAMU AI Chat request failed (HTTP {status})")

        try:
            response = json.loads(raw)
        except (UnicodeError, json.JSONDecodeError):
            return _stream_completion(raw.decode("utf-8", errors="replace"))
        if not isinstance(response, dict):
            raise ValueError("Expected a TAMU response object")
        if response.get("error"):
            raise APIError("TAMU AI Chat rejected the request")
        return response


def _stream_completion(raw: str) -> dict:
    message: dict[str, list[str]] = {"content": [], "refusal": []}
    finish_reason = None
    done = False
    for event in raw.replace("\r\n", "\n").split("\n\n"):
        data = "\n".join(line[5:].removeprefix(" ") for line in event.splitlines() if line.startswith("data:"))
        if not data.strip():
            continue
        done = data.strip() == "[DONE]"
        if done:
            continue
        chunk = json.loads(data)
        if not isinstance(chunk, dict) or chunk.get("error"):
            raise ValueError("Invalid TAMU stream event")
        choices = chunk.get("choices", [])
        if not isinstance(choices, list):
            raise ValueError("Invalid TAMU stream choices")
        for choice in choices:
            if not isinstance(choice, dict):
                raise ValueError("Invalid TAMU stream choice")
            if choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta") or {}
            if not isinstance(delta, dict):
                raise ValueError("Invalid TAMU stream delta")
            for field in message:
                if isinstance(delta.get(field), str):
                    message[field].append(delta[field])
            reason = choice.get("finish_reason")
            if isinstance(reason, str) and (finish_reason is None or reason != "stop"):
                finish_reason = reason
    if not done or finish_reason is None:
        raise ValueError("Incomplete TAMU stream")
    return {"choices": [{"finish_reason": finish_reason, "message": {
        field: "".join(parts) for field, parts in message.items()
    }}]}


STRING = {"type": "string"}


def items_schema(**fields: dict) -> dict:
    item = {
        "type": "object", "properties": fields, "required": list(fields),
        "additionalProperties": False,
    }
    return {
        "type": "object", "properties": {"items": {"type": "array", "items": item}},
        "required": ["items"], "additionalProperties": False,
    }


def request_items(
    client: TamuClient, model: str, prompt: str, ids: list[str], schema: dict
) -> dict[str, dict[str, str]]:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Return exactly one JSON object matching this schema.\n" + json.dumps(schema)},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 1_024,
        "temperature": 0,
    }
    choices = client.complete(body).get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("Missing TAMU completion")
    choice = choices[0]
    message = choice.get("message")
    if choice.get("finish_reason") != "stop" or not isinstance(message, dict) or message.get("refusal"):
        raise ValueError("Incomplete or refused TAMU completion")
    content = message.get("content")
    if isinstance(content, str):
        lines = content.strip().splitlines()
        if len(lines) >= 3 and lines[0] in ("```json", "```") and lines[-1] == "```":
            content = "\n".join(lines[1:-1])
    try:
        decoded = json.loads(content)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError("TAMU completion did not contain JSON") from error

    if not isinstance(decoded, dict) or set(decoded) != {"items"} or not isinstance(decoded["items"], list):
        raise ValueError("Expected an items array in the TAMU completion")
    fields = schema["properties"]["items"]["items"]["properties"]
    items = decoded["items"]
    for item in items:
        if not isinstance(item, dict) or item.keys() != fields.keys():
            raise ValueError("TAMU completion fields did not match the request")
        if any(
            not isinstance(item[field], str) or ("enum" in rule and item[field] not in rule["enum"])
            for field, rule in fields.items()
        ):
            raise ValueError("TAMU completion contained an invalid field")

    by_id = {item["id"]: item for item in items}
    if len(items) != len(ids) or by_id.keys() != set(ids):
        raise ValueError("TAMU completion must include each requested ID exactly once")
    return by_id
