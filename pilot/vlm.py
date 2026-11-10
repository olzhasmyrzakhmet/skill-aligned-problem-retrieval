"""External VLM client: one page image -> regions (text, category, bbox normalized 0-1000). Key is never printed."""
import time

import requests

from pilot.env_keys import env_vars

DEFAULT_URL = "https://vlm.example/v1/parse"


def endpoint(addr: str | None) -> str:
    if not addr:
        return DEFAULT_URL
    addr = addr.rstrip("/")
    return addr if addr.endswith("/parse") else addr + "/v1/parse" if not addr.endswith("/v1") else addr + "/parse"


def parse_page(path, session=None) -> tuple[dict, float]:
    e = env_vars("API_Key", "Access_address")
    t = time.time()
    with open(path, "rb") as image:
        r = (session or requests).post(endpoint(e.get("Access_address")), headers={"Authorization": f"Bearer {e['API_Key']}"},
                                       files={"file": image}, timeout=2110)
    r.raise_for_status()
    return r.json(), time.time() - t
