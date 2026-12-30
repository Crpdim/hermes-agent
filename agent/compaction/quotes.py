"""Render compaction quotes and fit the complete lean section into its share of the context window."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

from agent.compaction.assembly import OLD_QUOTE_LABEL
from agent.compaction.attempt import _redact_compaction_text
from agent.compaction.stubs import (
    ELISION_MARKER_MAX_LEN, _COMPRESSION_MARKER_RE, _elision_marker, elide, elide_middle,
)
from agent.model_metadata import estimate_tokens_rough
from session_rules.spoken import newest_fitting_lines, split_spoken_lines, with_spoken_lines

_LEAN_USER_MESSAGES_HEADING = "## User Messages (verbatim, newest first)"
_LEAN_USER_MESSAGE_MAX_CHARS = 4_000
_QUOTE_TOKEN_LIMIT = 6_000


@dataclass(frozen=True, slots=True)
class CarriedQuote:
    """A quote an earlier summary's User Messages section holds; ``old`` when it sat under ``OLD_QUOTE_LABEL``."""

    text: str
    old: bool = False


def format_user_quotes(heading: str, collected: Sequence[str], opening_only: bool = False) -> str:
    """The quoted user messages with the precedence rule that fits them."""
    if not collected:
        return ""
    if opening_only:
        note = "Only the opening user messages, shortened. Each still applies unless a later change is recorded above."
    else:
        # Selective: the budget keeps the newest messages and the opening brief, so a correction between them can
        # be missing here while the narrative records it.
        note = ("Selected user messages, newest first. Prefer the user's words to paraphrases of the same request, "
                "but later changes recorded above take precedence even when not quoted here")
        if any(block.startswith(OLD_QUOTE_LABEL) for block in collected):
            note += f". A quote under {OLD_QUOTE_LABEL} loses to any later change recorded above"
        note += "."
    return "\n\n" + heading + "\n" + "\n\n".join(collected) + f"\n({note})"


def _parse_quotes(section: str) -> list[CarriedQuote]:
    """The quotes of one rendered User Messages section, newest first."""
    quotes: list[CarriedQuote] = []
    lines: list[str] = []
    old = pending_old = False
    for line in [*section.split("\n")[1:], ""]:  # the renderer prefixes after each \\n, and only there
        if line.startswith("> ") or line.rstrip("\r") == ">":
            if not lines:
                old, pending_old = pending_old, False
            lines.append(line[2:])
            continue
        if text := "\n".join(lines).strip():
            quotes.append(CarriedQuote(text, old))
        lines = []
        pending_old = line.strip() == OLD_QUOTE_LABEL
    return quotes


def _resize_excerpt(text: str, size: int) -> str:
    """Shorten a saved quote without nesting markers or losing the original omission count."""
    match = _COMPRESSION_MARKER_RE.search(text)
    if not match:
        return elide_middle(text, size // 2, size - size // 2)

    def prefix() -> str:
        # Pasted excerpts may contain several markers. Only the prefix before the first is unambiguous.
        return elide_middle(text, min(size, match.start()), 0) if match.start() else ""

    counts = re.findall(r"[\d,]+", match[0])
    if len(counts) != 2 or max(map(len, counts)) > 16 or _COMPRESSION_MARKER_RE.search(text, match.end()):
        return prefix()
    omitted, total = (int(count.replace(",", "")) for count in counts)
    left, found, right = text.partition(_elision_marker(omitted, total))
    if not found or not 0 < omitted < total:
        return prefix()
    # Older summaries applied redaction after elision. The visible prefix may now be shorter.
    total = len(left) + len(right) + omitted
    size = min(size, len(left) + len(right))
    head = min(len(left), max(size // 2, size - len(right)))
    tail = size - head
    return left[:head] + _elision_marker(total - size, total) + right[len(right) - tail:]


def clip_carried_quote(text: str, limit: int) -> str:
    """A previous opening may now have only an ordinary message's character allowance."""
    if len(text) <= limit:
        return text
    typed, spoken = split_spoken_lines(text)
    if spoken and len(typed) <= limit:
        room = limit - len(with_spoken_lines(typed, [""]).strip()) + 1
        lines = newest_fitting_lines(spoken, room, lambda line: len(line) + 1)
        return with_spoken_lines(typed, lines).strip()
    if _COMPRESSION_MARKER_RE.search(typed):
        return _resize_excerpt(typed, limit - ELISION_MARKER_MAX_LEN)
    return elide(typed, limit)


def _cost(section: str) -> int:
    # A double quote anywhere in the enclosing message makes repr escape every apostrophe.
    return estimate_tokens_rough(repr(section + '"'))


def _render(blocks: list[str]) -> str:
    return _redact_compaction_text(format_user_quotes(_LEAN_USER_MESSAGES_HEADING, blocks))


def _block(quote: CarriedQuote, text: str) -> str:
    label = f"{OLD_QUOTE_LABEL}\n" if quote.old else ""
    return label + "> " + text.replace("\n", "\n> ")


def _excerpt_sizes(text: str, lines: Sequence[str] = ()) -> range:
    """Allow a marker longer than the omitted CJK text when it still saves tokens."""
    # Stay inside the normal character cap. A longer opening already has its own allowance.
    room = max(len(text), _LEAN_USER_MESSAGE_MAX_CHARS - len(with_spoken_lines("", lines)))
    return range(2, min(len(text) - 1, room - ELISION_MARKER_MAX_LEN) + 1)


def _minimum_block(quote: CarriedQuote, *, include_speech: bool = True) -> str:
    text, spoken = split_spoken_lines(quote.text)
    latest = spoken[-1:] if include_speech else []

    def block(body: str) -> str:
        return _block(quote, with_spoken_lines(body, latest).strip())

    sizes = _excerpt_sizes(text, latest)
    if sizes and (short := _resize_excerpt(text, sizes.start)):
        return min(block(text), block(short), key=lambda b: _cost(_render([b])))
    return block(text)


def _fit_one(quote: CarriedQuote, before: list[str], after: list[str], budget: int) -> list[str]:
    """Fit the boundary quote, preserving whole spoken lines or both ends of typed instructions."""
    def parts(text: str) -> list[str]:
        return before + ([_block(quote, text)] if text else []) + after

    text, spoken = split_spoken_lines(quote.text)

    def shortened(lines: list[str]) -> list[str] | None:
        def excerpt(size: int) -> list[str]:
            short = _resize_excerpt(text, size)
            return parts(with_spoken_lines(short, lines).strip()) if short else []

        sizes = _excerpt_sizes(text, lines)
        count = bisect_right(sizes, budget, key=lambda n: _cost(_render(excerpt(n))))
        if not count:
            return None
        return excerpt(sizes[count - 1]) or None

    if spoken:
        # Round each line up, then check the assembled quote with its surrounding blocks.
        empty = with_spoken_lines(text, [""]).strip()
        room = budget - _cost(_render(parts(empty)))
        lines = newest_fitting_lines(spoken, room, lambda line: _cost(line + " "))
        candidate = parts(with_spoken_lines(text, lines).strip())
        fits = _cost(_render(candidate)) <= budget
        latest = spoken[-1:]
        if fits and lines[-1:] == latest:
            return candidate
        # A shorter, older line can contradict the latest instruction. Try the latter
        # on its own and then with less typed text before falling back to the older lines.
        last = parts(with_spoken_lines(text, latest).strip())
        if _cost(_render(last)) <= budget:
            return last
        if mixed := shortened(latest):
            return mixed
        if fits:
            return candidate
    return shortened([]) or before + after


def _fit_recent(quotes: list[CarriedQuote], opening: list[str], budget: int) -> list[str]:
    blocks = [_block(q, q.text) for q in quotes]
    if _cost(_render(blocks + opening)) <= budget:
        return blocks + opening
    count = bisect_right(range(1, len(blocks)), budget, key=lambda n: _cost(_render(blocks[:n] + opening)))
    recent = blocks[:count]
    for i in range(count, len(quotes)):
        if i > count and _cost(_render(recent + [blocks[i]] + opening)) <= budget:
            return recent + [blocks[i]] + opening
        fitted = _fit_one(quotes[i], recent, opening, budget)
        # A voice-only row may have no whole line that fits. Try the preceding request in its place.
        if len(fitted) > count + len(opening) or split_spoken_lines(quotes[i].text)[0]:
            return fitted
    return recent + opening


def _with_opening(brief: CarriedQuote, recent: list[str], budget: int) -> list[str]:
    whole = [*recent, _block(brief, brief.text)]
    if _cost(_render(whole)) <= budget:
        return whole
    return _fit_one(brief, recent, [], budget)


def _reserve_opening(brief: CarriedQuote, latest: CarriedQuote, budget: int) -> list[str]:
    # Reserve the last spoken correction in either message before dividing the remaining room.
    # A line that cannot fit even with minimal typed excerpts must not consume that room.
    last = _minimum_block(latest)
    if _cost(_render([last])) > budget:
        last = _minimum_block(latest, include_speech=False)
    fixed = _cost(_render([last, _minimum_block(brief)]))
    if fixed > budget:
        fixed = _cost(_render([last, _minimum_block(brief, include_speech=False)]))

    # Give the brief a third of the free space. Discard the placeholder for the latest request.
    limit = min(budget, fixed + max(0, budget - fixed) // 3)
    return _with_opening(brief, [last], limit)[1:]


def fit_user_quotes(section: str, window_limit: int) -> str:
    """Keep the brief and the latest correction before filling the remaining space with recent turns."""
    budget = min(window_limit, _QUOTE_TOKEN_LIMIT)
    section = _redact_compaction_text(section)
    if not section or _cost(section) <= budget:
        return section
    # Use the same parser as a carried section, without deduplicating repeated instructions.
    quotes = _parse_quotes(section.lstrip("\n"))
    if not quotes:
        return ""
    if len(quotes) == 1:
        return _render(_fit_recent(quotes, [], budget))
    brief, latest = quotes[-1], quotes[0]
    opening = [_block(brief, brief.text)]
    if _cost(_render([_block(latest, latest.text), *opening])) <= budget:
        return _render(_fit_recent(quotes[:-1], opening, budget))

    opening = _reserve_opening(brief, latest, budget)
    selected = _fit_recent(quotes[:-1], opening, budget)
    recent = selected[:len(selected) - len(opening)]
    # Return unused space to the brief only after fitting the other recent turns.
    return _render(_with_opening(brief, recent, budget))
