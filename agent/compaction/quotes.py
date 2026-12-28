"""Choose and fit the original user instructions appended to a compaction summary.

Keep the character limits on the source messages. In lean mode, also budget the final quoted
text, including the heading, per-line prefixes, precedence note and any redaction markers.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from os.path import commonprefix
from typing import Any

from agent.compaction._scaffolding import HOOK_WAKE_PREFIX
from agent.compaction.assembly import (
    _ACTIVE_TASK_MAX_CHARS,
    OLD_QUOTE_LABEL,
    _typed_user_text,
    is_before_summary,
)
from agent.compaction.attempt import _redact_compaction_text
from agent.compaction.stubs import ELISION_MARKER_MAX_LEN, elide, elide_middle
from agent.model_metadata import estimate_tokens_rough
from session_rules import turns as _turns
from session_rules.spoken import spoken_lines, with_spoken_lines

Message = dict[str, Any]

# Newest-first budget, straddler truncated; lives inside the single summary message.
_LEAN_USER_MESSAGES_BUDGET_CHARS = 24_000
_LEAN_USER_MESSAGES_BUDGET_TOKENS = 6_000
_LEAN_USER_MESSAGE_MAX_CHARS = 4_000
_LEAN_USER_MESSAGES_HEADING = "## User Messages (verbatim, newest first)"
_SYNTHETIC_USER_ROW_PREFIXES = (
    "[System:", "[CONTEXT", "[PRIOR CONTEXT", "[IMPORTANT: Background", HOOK_WAKE_PREFIX,
    "[Your active task list", "[Planning state preserved", "[ASYNC DELEGATION", "[OUT-OF-BAND", "Cronjob Response:",
)


def format_user_quotes(heading: str, collected: Sequence[str], opening_only: bool = False) -> str:
    """The quoted user messages with the precedence rule that fits them."""
    if not collected:
        return ""
    if opening_only:
        note = "Only the opening user messages, shortened. Each still applies unless a later change is recorded above."
    else:
        note = ("Recent user messages from the compacted region, quoted verbatim where shown. These are the user's actual words "
                "and override any paraphrase of them above")
        if any(block.startswith(OLD_QUOTE_LABEL) for block in collected):
            note += f", except that a quote under {OLD_QUOTE_LABEL} loses to any later change recorded above"
        note += "."
    return "\n\n" + heading + "\n" + "\n\n".join(collected) + f"\n({note})"


def _synthetic_user_row(content: str) -> bool:
    """True for scaffolding user rows that carry no real user words."""
    if not isinstance(content, str) or not content.strip():
        return True
    if _turns.is_runtime_user_text(content):
        return True
    return _turns.strip_leading_timestamp_prefixes(content.lstrip()).lstrip().startswith(_SYNTHETIC_USER_ROW_PREFIXES)


def _quote_block(label: str, text: str) -> str:
    return label + "> " + text.replace("\n", "\n> ")


@dataclass(frozen=True)
class _LeanQuote:
    label: str
    clean: str
    visible: int
    typed: str
    spoken: list[str]

    def block(self) -> str:
        return _quote_block(self.label, elide_middle(self.clean, self.visible, 0))


def _fit_user_quotes(quotes: list[_LeanQuote], token_budget: int) -> str:
    """Keep whole recent messages, then try a shorter excerpt of the first one that didn't fit."""
    if not quotes:
        return ""
    blocks = [quote.block() for quote in quotes]

    def render(count: int, excerpt: str = "") -> str:
        selected = blocks[:count]
        if excerpt:
            selected.append(_quote_block(quotes[count].label, excerpt))
        return _redact_compaction_text(format_user_quotes(_LEAN_USER_MESSAGES_HEADING, selected))

    def cost(section: str) -> int:
        # Preflight prices repr of the entire message. A double quote elsewhere
        # escapes every apostrophe here, but the outer delimiters are already paid for.
        encoded = repr(section)
        if encoded.startswith('"'):
            embedded = encoded[1:-1].replace("'", "\\'")
            encoded = max(encoded, embedded, key=len)
        return estimate_tokens_rough(encoded)

    section = render(len(blocks))
    if cost(section) <= token_budget:
        return section
    # Dropping one short message at a time would be quadratic.
    count = bisect_right(range(1, len(blocks)), token_budget, key=lambda n: cost(render(n)))
    quote = quotes[count]

    text = quote.clean
    if quote.spoken:
        # Try suffixes of the selected lines so a short older instruction
        # cannot displace a newer correction.
        def with_speech(n: int) -> str:
            body = with_spoken_lines(quote.typed, quote.spoken[-n:])
            return render(count, _redact_compaction_text(body.strip()))

        keep = bisect_right(range(1, len(quote.spoken)), token_budget, key=lambda n: cost(with_speech(n)))
        if keep:
            return with_speech(keep)
        text = _redact_compaction_text(quote.typed.strip())
        section = render(count, text)
        if cost(section) <= token_budget:
            return section

    # Keep a correction at the end only if both ends were in the original quote.
    clipped = quote.visible < len(text)
    # If we already clipped the source, visible excludes its omission marker.
    limit = quote.visible if clipped else len(text) - ELISION_MARKER_MAX_LEN
    sizes = range(ELISION_MARKER_MAX_LEN + 1, limit + 1)

    def excerpt(size: int) -> str:
        head = size if clipped else size // 2
        return render(count, elide_middle(text, head, size - head))

    keep = bisect_right(sizes, token_budget, key=lambda n: cost(excerpt(n)))
    if keep:
        return excerpt(sizes[keep - 1])
    return render(count) if count else ""


def _build_verbatim_user_section(
    turns: list[Message], *, opening_only: bool = False, token_budget: int = _LEAN_USER_MESSAGES_BUDGET_TOKENS,
) -> str:
    """Apply the existing character limits first. Lean summaries also bound the formatted quotes."""
    budget, cap = (_ACTIVE_TASK_MAX_CHARS, _ACTIVE_TASK_MAX_CHARS // 2) if opening_only else (_LEAN_USER_MESSAGES_BUDGET_CHARS, _LEAN_USER_MESSAGE_MAX_CHARS)
    opening: list[str] = []
    quotes: list[_LeanQuote] = []
    quoted: set[str] = set()
    used = 0
    for msg in reversed(turns):
        if msg.get("role") != "user" or (opening_only and not is_before_summary(msg)):
            continue
        row = _turns._strip_context_summary_handoff_message(msg) if _turns._is_context_summary_message(msg) else msg
        if row is None:
            continue
        verdict = _turns.user_row_provenance(row)
        if verdict.is_synthetic:
            continue
        content = _typed_user_text(verdict.human_text)
        if not verdict.explicit_user and _synthetic_user_row(content):
            continue
        remaining = budget - used
        if remaining <= 0:
            break
        limit = min(cap, remaining)
        spoken = spoken_lines(row, content, quoted_lines=quoted, budget=limit)
        raw = with_spoken_lines(content, spoken).strip()
        if len(raw) > remaining and remaining <= ELISION_MARKER_MAX_LEN:
            break  # no room for marker + content: a marker-only quote would overshoot the budget
        text = elide(raw, limit)
        quoted.update(text.splitlines())  # Compare original lines before redaction.
        label = f"{OLD_QUOTE_LABEL}\n" if is_before_summary(msg) else ""
        if opening_only:
            opening.append(_quote_block(label, text))
        else:
            clean = _redact_compaction_text(raw)
            # Cutting first can split a multiline secret. Redacting first can pull
            # later words inside the character cap. Keep only the common prefix.
            visible = len(clean) if text == raw else len(commonprefix((clean, _redact_compaction_text(text))))
            if visible:  # Still charge the original text, but never quote a marker on its own.
                quotes.append(_LeanQuote(label, clean, visible, content, spoken))
        used += len(text)
    if opening_only:
        return format_user_quotes(_LEAN_USER_MESSAGES_HEADING, opening, True)
    return _fit_user_quotes(quotes, min(token_budget, _LEAN_USER_MESSAGES_BUDGET_TOKENS))
