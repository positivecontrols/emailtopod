"""Optional Signal notifications: a message (and attachments) to one recipient via signal-cli's JSON-RPC.

Configured by EMAILTOPOD_SIGNAL_TO (a phone number, or "group:<id>") and EMAILTOPOD_SIGNAL_RPC. With no
recipient set, send_dm does nothing and returns None.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from . import config


def enabled() -> bool:
    return bool(config.SIGNAL_TO)


def send_dm(message: str, attachments: list[Path] | None = None, timeout: int = 180) -> dict | None:
    if not enabled():
        return None
    # Several audio files in one message reached the phone as only the first, so each attachment goes in
    # its own message; the text rides on the first.
    if attachments and len(attachments) > 1:
        results = [send_dm(message, [attachments[0]], timeout)]
        results += [send_dm("", [a], timeout) for a in attachments[1:]]
        return {"messages": results}
    to = config.SIGNAL_TO
    params = {"groupId": to[6:]} if to.startswith("group:") else {"recipient": [to]}
    params["message"] = message
    if attachments:
        if not Path(attachments[0]).is_file():
            raise FileNotFoundError(attachments[0])
        params["attachments"] = [str(Path(attachments[0]).resolve())]
    body = json.dumps({"jsonrpc": "2.0", "method": "send", "params": params, "id": "emailtopod"}).encode()
    req = urllib.request.Request(config.SIGNAL_RPC, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        result = json.loads(resp.read())
    if "error" in result:
        raise RuntimeError(f"signal-cli error: {result['error']}")
    return result.get("result", {})
