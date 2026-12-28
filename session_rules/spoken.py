"""Select whole lines from the voice note recorded on a user row and render them in order."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Optional

#: ``display_metadata`` key of a GPT-Live delegation's user row: the spoken exchange its voice note carried,
#: recorded when the note is composed (agent/turn_context.py) so compaction never parses ``api_content``.
VOICE_TRANSCRIPT_METADATA_KEY = "voice_live_transcript"

_SPOKEN_HEAD = "[Spoken in the live voice call before this message (transcript, newest last):\n"


def spoken_lines(msg: Mapping[str, Any], text: str, *, quoted_lines: Optional[set[str]],
                 budget: Optional[int]) -> list[str]:
    """Select the original lines once, before any further trimming of the formatted quote."""
    metadata = msg.get("display_metadata")
    spoken = metadata.get(VOICE_TRANSCRIPT_METADATA_KEY) if isinstance(metadata, dict) else None
    spoken = spoken.splitlines() if isinstance(spoken, str) else []
    if quoted_lines is not None:
        spoken = [line for line in spoken if line.startswith("User:") and line not in quoted_lines]
    if budget is not None:
        room, kept = budget - len(text) - len(_SPOKEN_HEAD) - 2, []  # "\n" before head, "\n]" after; 1 per line
        for line in reversed(spoken):  # a line too long for what is left is skipped, older ones still fill
            if len(line) + 1 <= room:
                room -= len(line) + 1
                kept.append(line)
        spoken = kept[::-1]
    return spoken


def with_spoken_lines(text: str, spoken: Sequence[str]) -> str:
    """Append complete spoken lines in their original order."""
    return f"{text}\n{_SPOKEN_HEAD}" + "\n".join(spoken) + "\n]" if spoken else text
