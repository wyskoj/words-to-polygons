"""Tiny JSON-over-HTTP helper for the ArcGIS REST services (stdlib only)."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request


class ServiceError(RuntimeError):
    pass


def get_json(url: str, params: dict, retries: int = 5, timeout: float = 60.0) -> dict:
    """GET with f=json. Retries timeouts, DNS drops and 5xx with a growing pause; raises ServiceError on an
    ArcGIS error payload."""
    query = urllib.parse.urlencode({**params, "f": "json"})
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(f"{url}?{query}", timeout=timeout) as r:
                data = json.load(r)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            last = e
            time.sleep(1.5 * (attempt + 1))
            continue
        if "error" in data:
            code = data["error"].get("code")
            if code and int(code) >= 500 and attempt < retries - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise ServiceError(f"{url}: {data['error']}")
        return data
    raise ServiceError(f"{url}: {last}")
