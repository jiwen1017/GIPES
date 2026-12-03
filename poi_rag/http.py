import time

import httpx


class JSONClient:
    def __init__(self, base_url, timeout=120, headers=None):
        self.client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout, headers=headers, trust_env=False)

    def close(self):
        self.client.close()

    def request(self, method, path, *, body=None, allow_missing=False):
        for attempt in range(4):
            try:
                response = self.client.request(method, path, json=body)
                if response.status_code == 404 and allow_missing:
                    return None
                if response.status_code in (429, 502, 503, 504) and attempt < 3:
                    time.sleep(2 ** attempt)
                    continue
                if response.is_error:
                    # Include server diagnostics, but never the submitted review batch or API key.
                    raise RuntimeError(f"{method} {path}: HTTP {response.status_code}: {response.text[:500]}")
                return response.json()
            except httpx.TransportError as exc:
                if attempt == 3:
                    raise RuntimeError(f"Cannot reach {self.client.base_url}: {type(exc).__name__}") from exc
                time.sleep(2 ** attempt)
