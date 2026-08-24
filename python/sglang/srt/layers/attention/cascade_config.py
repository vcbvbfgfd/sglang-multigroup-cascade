"""Configuration helpers for FA3 Cascade Attention."""

from typing import Optional


def parse_cascade_layer_spec(spec: Optional[str]) -> Optional[set[int]]:
    """Parse comma-separated zero-based ids and inclusive ranges.

    ``None`` or an empty string means that Cascade applies to every layer.
    Examples: ``"32-47"`` and ``"0,8-15,47"``.
    """

    if spec is None or not spec.strip():
        return None

    selected_layers = set()
    for raw_part in spec.split(","):
        part = raw_part.strip()
        if not part:
            raise ValueError("FA3 Cascade layer specification contains an empty item")
        bounds = part.split("-", 1)
        try:
            start = int(bounds[0])
            end = int(bounds[-1])
        except ValueError as exc:
            raise ValueError(
                f"Invalid FA3 Cascade layer item {part!r}; expected an id or range"
            ) from exc
        if start < 0 or end < 0:
            raise ValueError("FA3 Cascade layer ids must be non-negative")
        if end < start:
            raise ValueError("FA3 Cascade layer ranges must be ascending")
        selected_layers.update(range(start, end + 1))
    return selected_layers
