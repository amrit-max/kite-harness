import os
import re
from typing import Any


def is_credential(name: str) -> bool:
    return name.upper().endswith("_API_KEY") or name.upper() == "ANTHROPIC_AUTH_TOKEN"


class Redactor:
    def __init__(self) -> None:
        secrets = {value.strip() for name, value in os.environ.items() if is_credential(name) and value.strip()}
        patterns = [re.escape(secret) for secret in sorted(secrets, key=len, reverse=True)]
        patterns.append(r"(?:gsk_|sk-)[A-Za-z0-9_-]{16,}")
        self.pattern = re.compile("|".join(patterns))

    def text(self, value: str) -> str:
        return self.pattern.sub("[redacted]", value)

    def data(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            return {self.text(key): self.data(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.data(item) for item in value]
        return value
