"""Render compaction quotes and fit the complete lean section into its share of the context window."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from agent.compaction.assembly import OLD_QUOTE_LABEL
from agent.compaction.attempt import _redact_compaction_text
from agent.compaction.stubs import (
    ELISION_MARKER_MAX_LEN, _COMPRESSION_MARKER_RE, _elision_marker, elide, elide_middle,
)
from agent.model_metadata import estimate_tokens_rough
from session_rules.spoken import SPOKEN_HEAD, split_spoken_lines, with_spoken_lines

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


def _parse_quotes(section: str, *, exact: bool = False) -> list[CarriedQuote]:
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
        text = "\n".join(lines)
        if lines and (exact or text.strip()):
            quotes.append(CarriedQuote(text if exact else text.strip(), old))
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


def _fit_spoken(text: str, lines: list[str], limit: int, cost: Callable[[str], int]) -> str:
    """Keep a continuous suffix. A short older line may contradict a correction in the middle."""
    def suffix(n: int) -> str:
        return with_spoken_lines(text, lines[-n:]).strip()

    count = bisect_right(range(1, len(lines) + 1), limit, key=lambda n: cost(suffix(n)))
    return suffix(count) if count else ""


def clip_quote(typed: str, spoken: list[str], limit: int, *, carried: bool, cap: int) -> str:
    """Apply the current character cap, even if a former opening is now an ordinary quote."""
    if not carried:
        # Only the normal prefix of a new request is eligible, even if it contains a pasted marker.
        typed = elide(typed, limit)
    if spoken:
        # As in user_row_content, skip older lines that could never fit even on their own.
        latest = spoken[-1:]
        eligible = [line for line in spoken[:-1] if len(line) + len(SPOKEN_HEAD) + 2 <= cap]
        if mixed := _fit_spoken(typed, eligible + latest, limit, len):
            return mixed
        room = limit - len(with_spoken_lines("", latest)) - ELISION_MARKER_MAX_LEN
        if room >= 2 and (short := _resize_excerpt(typed, room)):
            return with_spoken_lines(short, latest).strip()
    if len(typed) > limit and _COMPRESSION_MARKER_RE.search(typed):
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


def prepared_quote_parts(text: str, recovery_heading: str) -> tuple[str, str, str] | None:
    """Isolate a generated lean quote section without matching a heading pasted by the user."""
    before, heading, body = text.rpartition("\n\n" + _LEAN_USER_MESSAGES_HEADING + "\n")
    if not heading:
        return None
    body, footer, rest = body.partition("\n\n" + recovery_heading + "\n")
    section = heading + body
    # A saved handoff can predate the current format. Only resize what the renderer recognizes.
    # Removing a voice note can expose trailing whitespace in the typed part of a saved quote.
    quotes = _parse_quotes(section[2:], exact=True)
    blocks = [_block(q, q.text) for q in quotes]
    rendered = format_user_quotes(_LEAN_USER_MESSAGES_HEADING, blocks)
    if rendered != section:
        # The preceding renderer used the same storage version, with a different precedence note.
        note = ("Every real user message from the compacted region, quoted verbatim. These are the user's actual "
                "words and override any paraphrase of them above")
        if any(block.startswith(OLD_QUOTE_LABEL) for block in blocks):
            note += f", except that a quote under {OLD_QUOTE_LABEL} loses to any later change recorded above"
        if not rendered or section != rendered.rpartition("\n(")[0] + f"\n({note}.)":
            return None
        # Older renderers emitted empty image quotes and redacted after adding the quote prefixes.
        blocks = [_block(q, _redact_compaction_text(q.text)) for q in quotes if q.text.strip()]
        rendered = format_user_quotes(_LEAN_USER_MESSAGES_HEADING, blocks)
    return before, rendered, footer + rest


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


def _fit_one(
    quote: CarriedQuote, before: list[str], after: list[str], budget: int, *, keep_speech: bool = False,
) -> list[str]:
    """Return just this quote, if it fits between the surrounding blocks."""
    def block(body: str) -> list[str]:
        return [_block(quote, body)] if body else []

    def cost(body: str) -> int:
        return _cost(_render(before + block(body) + after))

    if cost(quote.text) <= budget:
        return block(quote.text)
    text, spoken = split_spoken_lines(quote.text)

    def shortened(lines: list[str]) -> list[str]:
        def excerpt(size: int) -> str:
            short = _resize_excerpt(text, size)
            return with_spoken_lines(short, lines).strip() if short else ""

        sizes = _excerpt_sizes(text, lines)
        count = bisect_right(sizes, budget, key=lambda n: cost(excerpt(n)))
        return block(excerpt(sizes[count - 1])) if count else []

    if spoken:
        if keep_speech:
            return shortened(spoken)
        if mixed := _fit_spoken(text, spoken, budget, cost):
            return block(mixed)
        if mixed := shortened(spoken[-1:]):
            return mixed
        if cost(text) <= budget:
            return block(text)
    return shortened([])


def _reserve_opening(brief: CarriedQuote, latest: CarriedQuote, budget: int) -> list[str]:
    opening = [_block(brief, brief.text)]
    if _cost(_render([_block(latest, latest.text), *opening])) <= budget:
        return opening
    # Reserve the last spoken correction in either message before dividing the remaining room.
    last = _minimum_block(latest)
    if _cost(_render([last])) > budget:
        last = _minimum_block(latest, include_speech=False)
    fixed = _cost(_render([last, _minimum_block(brief)]))
    if fixed > budget:
        fixed = _cost(_render([last, _minimum_block(brief, include_speech=False)]))

    # Give the brief a third of the free space. Discard the placeholder for the latest request.
    limit = min(budget, fixed + max(0, budget - fixed) // 3)
    return _fit_one(brief, [last], [], limit)


def _typed_only(q: CarriedQuote) -> CarriedQuote:
    return CarriedQuote(split_spoken_lines(q.text)[0], q.old)


def _make_room_for_speech(
    quotes: list[CarriedQuote], recent: list[str], brief: CarriedQuote, opening: list[str], last: str, budget: int,
) -> list[str] | None:
    """Try shortening the adjacent request before dropping the last spoken line."""
    if recent:
        previous, head = quotes[len(recent) - 1], recent[:-1]
        # Preserve the brief's allowance if we can. Never cut a newer voice note to add an older one.
        for reserved in (opening, [_minimum_block(brief)] if brief.text else []):
            fitted = _fit_one(previous, head, [last, *reserved], budget, keep_speech=True)
            if fitted:
                kept = head + fitted + [last]
                return kept + _fit_one(brief, kept, [], budget)
    if _cost(_render([*recent, last])) <= budget:
        kept = [*recent, last]
        return kept + _fit_one(brief, kept, [], budget)
    return None


def brief_after_gap(brief: CarriedQuote, skipped: Sequence[CarriedQuote]) -> CarriedQuote:
    """Keep the brief's text without reviving a voice instruction that a skipped note could supersede."""
    if split_spoken_lines(brief.text)[1] and any(split_spoken_lines(q.text)[1] for q in skipped):
        return _typed_only(brief)
    return brief


def _fit_short_neighbor(
    quotes: list[CarriedQuote], blocks: list[str], count: int, opening: list[str], budget: int,
) -> list[str] | None:
    """Shorten a paste to retain the short request immediately before it, even across a voice call.

    The cut may land in the paste or just after it. Keep every newer request and the
    opening's allowance intact. A second large paste must never displace the first.
    """
    # Start with the pair containing the voice note at the cut. Either paste can
    # itself have a transcript, which must survive in full when we shorten the text.
    boundary_has_speech = split_spoken_lines(quotes[count].text)[1]
    for i in ((count - 1, count) if boundary_has_speech else (count, count - 1)):
        if i < 0 or i + 1 >= len(quotes):
            continue
        paste, earlier = quotes[i:i + 2]
        typed, lines = split_spoken_lines(earlier.text)
        words = "\n".join([typed, *lines])
        # Compare the user's words to the cost of an omission marker. Count labels and
        # the voice header when fitting the actual section, just like any other quote.
        if _cost(words) <= _cost(_elision_marker(len(words), len(words))):
            head, after = blocks[:i], [blocks[i + 1], *opening]
            fitted = _fit_one(paste, head, after, budget, keep_speech=True)
            if fitted and _cost(fitted[0]) > _cost(blocks[i + 1]):
                return head + fitted + after
        if i == count and lines:
            # Give the last spoken correction first claim before trying another typed pair.
            break
    return None


def _fit_recent(quotes: list[CarriedQuote], brief: CarriedQuote, budget: int) -> list[str]:
    blocks = [_block(q, q.text) for q in quotes]

    def prefix(brief: CarriedQuote) -> tuple[list[str], int]:
        opening = _reserve_opening(brief, quotes[0], budget) if brief.text else []
        count = bisect_right(range(1, len(blocks) + 1), budget, key=lambda n: _cost(_render(blocks[:n] + opening)))
        return opening, count

    opening, count = prefix(brief)
    # The first partial quote can be plain text, with an even older correction beyond it.
    safe = brief_after_gap(brief, quotes[count:])
    if safe != brief:
        brief = safe
        opening, count = prefix(brief)
    if count == len(blocks):
        return blocks + _fit_one(brief, blocks, [], budget)
    if kept := _fit_short_neighbor(quotes, blocks, count, opening, budget):
        return kept
    recent = blocks[:count]
    boundary = quotes[count]
    if not split_spoken_lines(boundary.text)[1]:
        # A long typed request can itself be the partial quote. Shorten it to keep the
        # immediately preceding correction, just as when the typed request fit whole.
        if count + 1 < len(quotes) and split_spoken_lines(quotes[count + 1].text)[1]:
            last = _minimum_block(quotes[count + 1])
            if kept := _make_room_for_speech(quotes, blocks[:count + 1], brief, opening, last, budget):
                return kept
    else:
        # A short follow-up ("continue") can put a spoken correction just beyond the cut.
        last = _minimum_block(boundary)
        if _cost(_render([*recent, last, *opening])) > budget:
            if kept := _make_room_for_speech(quotes, recent, brief, opening, last, budget):
                return kept
            # Look for earlier typed instructions without reviving older speech from the same
            # call, including a note carried in the opening brief.
            brief = _typed_only(brief)
            opening = [_minimum_block(brief)] if brief.text else []
            typed = map(_typed_only, quotes[count:])
            boundary = next((q for q in typed if q.text), CarriedQuote(""))
    recent += _fit_one(boundary, recent, opening, budget)
    return recent + _fit_one(brief, recent, [], budget)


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
        return _render(_fit_one(quotes[0], [], [], budget))
    return _render(_fit_recent(quotes[:-1], quotes[-1], budget))
