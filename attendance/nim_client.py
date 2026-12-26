"""NVIDIA NIM API client: vision liveness check and text chat (OpenAI-compatible)."""
from __future__ import annotations

import base64
import json
import re
import time
from typing import Any

import httpx

from . import config

LIVENESS_PROMPT = (
    "You are the anti-spoofing check of a face attendance kiosk. Decide whether the "
    "image shows a real person physically standing in front of the camera, or a "
    "presentation attack: a face displayed on a phone, tablet or monitor, a printed "
    "photo, an ID card, or a mask. Signs of an attack include visible device bezels "
    "or screen edges, screen glare or moire patterns, paper edges, fingers holding a "
    "photo or device, or a flat face framed inside a rectangle. Do not identify the "
    "person. Reply with JSON only, no other text: "
    '{"live": true or false, "confidence": number between 0 and 1, "reason": "short phrase"}'
)

_status_cache: dict[str, Any] = {"at": 0.0, "value": None}


def configured() -> bool:
    return bool(config.NVIDIA_API_KEY)


def _headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {config.NVIDIA_API_KEY}", "Accept": "application/json"}


def _post_chat(payload: dict[str, Any], timeout: float) -> str:
    r = httpx.post(f"{config.NIM_BASE_URL}/chat/completions", headers=_headers(),
                   json=payload, timeout=timeout)
    if r.status_code >= 400:
        raise RuntimeError(f"NIM API error {r.status_code}: {r.text[:300]}")
    return r.json()["choices"][0]["message"]["content"] or ""


def chat(messages: list[dict[str, Any]], max_tokens: int = 900, timeout: float = 60) -> str:
    return _post_chat({
        "model": config.NIM_CHAT_MODEL,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": max_tokens,
    }, timeout)


def liveness(jpeg: bytes, timeout: float = 15) -> dict[str, Any]:
    """Ask the vision model whether the face is a live person.

    Returns {"checked": bool, "live": bool, "confidence": float, "reason": str}.
    `checked` is False when the API could not give a usable answer.
    """
    if not configured():
        return {"checked": False, "live": True, "confidence": 0.0, "reason": "NIM API key not set"}
    b64 = base64.b64encode(jpeg).decode()
    try:
        text = _post_chat({
            "model": config.NIM_VISION_MODEL,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": LIVENESS_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }],
            "temperature": 0.0,
            "max_tokens": 120,
        }, timeout)
    except Exception as e:  # network error, bad key, model unavailable…
        return {"checked": False, "live": True, "confidence": 0.0, "reason": str(e)[:200]}

    m = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict) or not isinstance(data.get("live"), bool):
        return {"checked": False, "live": True, "confidence": 0.0,
                "reason": f"Unreadable model reply: {text[:120]}"}
    try:
        conf = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    return {"checked": True, "live": data["live"], "confidence": conf,
            "reason": str(data.get("reason", ""))[:160]}


def status(force: bool = False) -> dict[str, Any]:
    """Check the key and whether the configured models are listed (cached for 60 s)."""
    if not force and _status_cache["value"] and time.time() - _status_cache["at"] < 60:
        return _status_cache["value"]
    out: dict[str, Any] = {
        "configured": configured(),
        "reachable": False,
        "vision_model": config.NIM_VISION_MODEL,
        "chat_model": config.NIM_CHAT_MODEL,
        "vision_model_listed": None,
        "chat_model_listed": None,
        "error": "",
    }
    if configured():
        try:
            r = httpx.get(f"{config.NIM_BASE_URL}/models", headers=_headers(), timeout=15)
            if r.status_code >= 400:
                out["error"] = f"HTTP {r.status_code}: {r.text[:200]}"
            else:
                ids = {m.get("id") for m in r.json().get("data", [])}
                out["reachable"] = True
                out["vision_model_listed"] = config.NIM_VISION_MODEL in ids
                out["chat_model_listed"] = config.NIM_CHAT_MODEL in ids
        except Exception as e:
            out["error"] = str(e)[:200]
    else:
        out["error"] = "NVIDIA_API_KEY is empty in .env"
    _status_cache.update(at=time.time(), value=out)
    return out
