"""Input checks and error responses shared by the tools."""

import json
import re

# The largest integer SQLite can hold. Binding a bigger one raises an error.
MAX_ID = 2**63 - 1


def parse_id(value: str) -> int | None:
    """Return `value` as a positive whole number, or None if it is not one."""
    value = value.strip()
    # The length limit also keeps int() away from enormous strings.
    if not re.fullmatch(r"[0-9]{1,19}", value):
        return None
    number = int(value)
    return number if 0 < number <= MAX_ID else None


def not_found(message: str, **details) -> str:
    return json.dumps(
        {"status": "not_found", "message": message, **details}, ensure_ascii=False
    )


def invalid_input(field: str, value: str) -> str:
    shown = value if len(value) <= 40 else f"{value[:40]}..."
    return json.dumps(
        {
            "status": "invalid_input",
            "message": f"Invalid {field}: '{shown}'. It must be a positive whole number.",
        },
        ensure_ascii=False,
    )
