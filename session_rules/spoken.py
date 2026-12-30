"""Render a live voice note and recover whole user lines from a quote in a saved summary."""

from collections.abc import Sequence

SPOKEN_HEAD = "[Spoken in the live voice call before this message (transcript, newest last):\n"


def with_spoken_lines(text: str, spoken: Sequence[str]) -> str:
    return f"{text}\n{SPOKEN_HEAD}" + "\n".join(spoken) + "\n]" if spoken else text


def split_spoken_lines(text: str) -> tuple[str, list[str]]:
    """Recognize only a complete appendix, never content from an API payload."""
    typed, start, rest = text.rpartition(SPOKEN_HEAD)
    if not start or not rest.endswith("\n]") or (typed and not typed.endswith("\n")):
        return text, []
    lines = rest[:-2].split("\n")
    if not all(line.startswith("User:") for line in lines):
        return text, []
    return typed.removesuffix("\n"), lines
