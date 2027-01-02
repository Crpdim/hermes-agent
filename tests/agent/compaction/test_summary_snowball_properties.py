"""Hypothesis properties: iterative compaction summaries stay bounded and keep code-built sections code-owned (zero mocks).

The summary model is the only stand-in, answered through the ``_call_summary_llm`` seam (as in
``test_pipeline_invariants_properties``); everything else is the shipped ``ContextCompressor``. #169875 / #175354:
the previous summary went back to the summarizer with its code-built sections (anchor index, verbatim user
messages, recovery footer) under "PRESERVE all"; the model copied them, the "append only when the heading is
missing" guard then committed the copy instead of the region's own sections, and the copy grew every compaction.

1. The summarizer never receives a code-built section in the previous summary.
2. Whatever the summarizer writes (an echo of everything it read, a stale copy of a section), every committed
   summary holds each code-built section exactly once, built by code: it quotes the region's newest ask and no
   fabricated quote, and its size has a ceiling that does not depend on how many compactions ran. Holds for a
   reused compressor and for a fresh one per round that rehydrates the previous summary from the transcript.
3. The previous summary's anchors and opening brief are carried by code, so a summarizer that rewrites and drops
   them loses neither; the brief (longer than the per-message cap) survives every compaction whole. A model-written
   summary narrates the earlier regions, so no other earlier quote is carried and the quotes stay as large as the
   region's own; a fallback rebuilt from another fallback writes no narrative, so it carries every previous quote
   instead, and the model summary that replaces a fallback is handed those quotes once so its narrative keeps the
   correction (#181216).
4. A rendered quote section parses back to the quotes it holds (round trip); an error anchor that holds the
   index's joiner comes back whole; stripping code-built sections keeps narrative and quoted headings.
"""

from __future__ import annotations

import functools
import re
import tempfile
from collections.abc import Callable
from typing import Any

import hermes_scope

from hypothesis import HealthCheck, example, given, settings, strategies as st

from agent.compaction.anchors import (
    _LEAN_ANCHOR_BUDGET_CHARS,
    _LEAN_ANCHOR_HEADING,
    anchor_index_entries,
    build_anchor_index,
)
from agent.compaction.assembly import OLD_QUOTE_LABEL, mark_rows_before_summary
from agent.compaction.context_compressor import SUMMARY_PREFIX, ContextCompressor
from agent.compaction.skills import (
    _LEAN_OPENING_MESSAGE_MAX_CHARS,
    _STATIC_FALLBACK_MARKER,
    _LEAN_RECOVERY_HEADING,
    _LEAN_USER_MESSAGE_MAX_CHARS,
    _LEAN_USER_MESSAGES_BUDGET_CHARS,
    _LEAN_USER_MESSAGES_HEADING,
    CarriedQuote,
    _build_recovery_footer,
    _build_verbatim_user_section,
    carried_sections,
    static_fallback_quote_section,
    without_code_built_sections,
)
from agent.compaction.stubs import ELISION_MARKER_MAX_LEN, _skill_pruned_marker, elide, elide_middle
from agent.compaction.summary import summary_output_cap
from agent.model_metadata import estimate_messages_tokens_rough, estimate_tokens_rough
from session_rules.display_kinds import PRESENTATION_KEY, USER_PRESENTATION
from session_rules.turns import _content_text_for_contains, is_compaction_summary_message
from session_rules.voice_transcripts import VOICE_TRANSCRIPT_METADATA_KEY

Row = dict[str, Any]
SLOW = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
SETTINGS = settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])

HEADINGS = (_LEAN_ANCHOR_HEADING, _LEAN_USER_MESSAGES_HEADING, _LEAN_RECOVERY_HEADING)
_WORD = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=2, max_size=9)
_SENTENCE = st.lists(_WORD, min_size=1, max_size=10).map(" ".join)


def _isolated_home(test: Callable[..., None]) -> Callable[..., None]:
    """Each generated example in its own Hermes home: ``compress()`` archives under ``<home>/cache/pruned``."""

    @functools.wraps(test)
    def run(*args: Any, **kwargs: Any) -> None:
        with tempfile.TemporaryDirectory(prefix="summary-snowball-") as home, hermes_scope.push_state(home=home):
            test(*args, **kwargs)

    return run


# -- summarizer stand-ins --------------------------------------------------------------------------------


def _previous_block(source: str) -> str:
    """The PREVIOUS SUMMARY block of an iterative request ("" on a first compaction)."""
    if "PREVIOUS SUMMARY:\n" not in source:
        return ""
    return source.split("PREVIOUS SUMMARY:\n", 1)[1].split("\n\nNEW TURNS TO INCORPORATE:", 1)[0]


_STALE_SECTIONS = (
    f"\n\n{_LEAN_ANCHOR_HEADING}\nfiles: stale/never_seen.py\n"
    f"\n{_LEAN_USER_MESSAGES_HEADING}\n> STALE FABRICATED QUOTE\n> ## a user's own heading, quoted\n> STALE TAIL\n"
    f"\n{_LEAN_RECOVERY_HEADING}\nThe 999 compacted message(s) remain fully preserved in session history."
)


class EchoingCompressor(ContextCompressor):
    """The shipped compressor; the summary model copies everything it read as the previous summary, adds a
    stale copy of every code-built section when ``fabricate``, then writes a new paragraph."""

    fabricate = False
    rewrite_only = False  # a model that writes only fresh narrative (drops the previous sections)
    sources: list[str]

    def _call_summary_llm(self, messages, prompt_started_at, data_use=frozenset()):
        source = _content_text_for_contains(messages[-1].get("content"))
        self.sources.append(source)
        previous = "" if self.rewrite_only else _previous_block(source)
        fabricated = _STALE_SECTIONS if self.fabricate else ""
        return f"{previous}{fabricated}\n\n## Goal\nround {len(self.sources)} work continues.".lstrip()


def _compressor(**flags: Any) -> EchoingCompressor:
    c = EchoingCompressor(model="test/model", threshold_percent=0.5, protect_first_n=1, protect_last_n=1,
                          quiet_mode=True, config_context_length=100_000, tail_mode="lean")
    c.sources = []
    c.on_session_start("summary-snowball")
    for key, value in flags.items():
        setattr(c, key, value)
    return c


# -- oracles (independent of the parser under test) ------------------------------------------------------


def _heading_count(text: str, heading: str) -> int:
    return len(re.findall(rf"(?m)^{re.escape(heading)}[ \t]*$", text))


def _section(text: str, heading: str) -> str:
    match = re.search(rf"(?ms)^{re.escape(heading)}[ \t]*$(.*?)(?=^## |\Z)", text)
    return match.group(1) if match else ""


def _ceiling(c: ContextCompressor) -> int:
    """A committed summary's size ceiling: prefix, the capped model body, the code-built section budgets (quote
    prefixes and labels at most double the quoted chars), and fixed scaffolding (snapshot, notes, footer)."""
    return (len(SUMMARY_PREFIX) + summary_output_cap(c.max_summary_tokens) + _LEAN_ANCHOR_BUDGET_CHARS
            + 2 * _LEAN_USER_MESSAGES_BUDGET_CHARS + 6_000)


def _round(i: int, ask: str, size: int) -> list[Row]:
    return [
        {"role": "user", "content": f"ask {i}: {ask} " + "y" * size},
        {"role": "assistant", "content": f"answer {i} touched src/round{i}/mod{i}.py and #9{i:03d}1"},
    ]


# -- 1 + 2: code-built sections are code-owned and the summary stays bounded ------------------------------


@SLOW
@given(asks=st.lists(_SENTENCE, min_size=2, max_size=7), size=st.sampled_from((40, 3_000, 9_000)),
       fabricate=st.booleans())
@_isolated_home
def test_iterative_compactions_keep_sections_code_owned_and_bounded(asks, size, fabricate):
    c = _compressor(fabricate=fabricate)
    for i, ask in enumerate(asks):
        summary = c._generate_summary(_round(i, ask, size))
        assert summary is not None
        assert not any(h in _previous_block(c.sources[-1]) for h in HEADINGS)
        assert [_heading_count(summary, h) for h in HEADINGS] == [1, 1, 1]
        quotes = _section(summary, _LEAN_USER_MESSAGES_HEADING)
        assert f"ask {i}: {ask}" in quotes
        # Carried: only the opening brief (round 0's ask); the earlier regions' other asks live in the narrative.
        assert re.findall(r"(?m)^> ask (\d+):", quotes) == [str(i), *(["0"] if i else [])]
        assert "STALE" not in summary and "stale/never_seen.py" not in summary
        assert "The 999 compacted message(s)" not in summary
        assert len(summary) <= _ceiling(c)


@st.composite
def _transcript_rounds(draw: st.DrawFn) -> list[list[Row]]:
    rounds = []
    for i in range(draw(st.integers(2, 5))):
        rows: list[Row] = []
        for j in range(draw(st.integers(3, 5))):
            rows += _round(i * 10 + j, draw(_SENTENCE), draw(st.sampled_from((40, 2_000, 6_000))))
        rounds.append(rows)
    return rounds


@SLOW
@given(rounds=_transcript_rounds(), fresh=st.booleans(), fabricate=st.booleans())
@_isolated_home
def test_compress_rounds_commit_one_bounded_copy_of_each_section(rounds, fresh, fabricate):
    # Through compress(): the previous summary comes back from the transcript's summary row. ``fresh`` builds a new
    # compressor every round, so it is rehydrated from that row only (a restart), never from compressor memory.
    c = _compressor(fabricate=fabricate)
    rows: list[Row] = [{"role": "system", "content": "sys"}]
    for i, new_rows in enumerate(rounds):
        if fresh and i:
            c = _compressor(fabricate=fabricate)
        rows = c.compress(rows + new_rows + [{"role": "user", "content": f"keep going {i}"}], force=True)
        summaries = [_content_text_for_contains(r.get("content")) for r in rows if is_compaction_summary_message(r)]
        assert len(summaries) == 1
        summary = summaries[0]
        if i:
            assert not any(h in _previous_block(c.sources[-1]) for h in HEADINGS)
        assert [_heading_count(summary, h) for h in HEADINGS] == [1, 1, 1]
        assert "STALE FABRICATED QUOTE" not in summary
        assert len(summary) <= _ceiling(c)


# -- 3: carry by code -----------------------------------------------------------------------------------


@SLOW
@given(brief_size=st.integers(_LEAN_USER_MESSAGE_MAX_CHARS + 1, _LEAN_OPENING_MESSAGE_MAX_CHARS - 100),
       newer=st.integers(2, 5), rewrite_only=st.booleans())
@_isolated_home
def test_opening_brief_and_previous_anchors_survive_every_compaction(brief_size, newer, rewrite_only):
    # Newer asks of the per-message cap each fill the 24K quote budget; the brief is longer than that cap.
    c = _compressor(rewrite_only=rewrite_only)
    brief = ("BRIEF must keep constraint alpha " * (brief_size // 33 + 1))[:brief_size].strip()
    c._generate_summary([{"role": "user", "content": brief}, {"role": "assistant", "content": "on it; see #77701"}])
    for i in range(newer):
        # Seven newer asks at the per-message cap overfill the quote budget: the brief keeps its reserved room.
        region = [row for j in range(7) for row in _round(i, f"next step {j}", _LEAN_USER_MESSAGE_MAX_CHARS)]
        summary = c._generate_summary(region)
        assert brief in _section(summary, _LEAN_USER_MESSAGES_HEADING)
        anchors = _section(summary, _LEAN_ANCHOR_HEADING)
        assert "#77701" in anchors and f"#9{i:03d}1" in anchors


@SETTINGS
@given(texts=st.lists(st.lists(_SENTENCE, min_size=1, max_size=3).map("\n".join), min_size=1, max_size=6, unique=True),
       old=st.integers(0, 6))
def test_quote_section_round_trips_through_the_carry_parser(texts, old):
    # Rows older than the previous summary render under the OLD label; the parser returns each quote with its label.
    rows = [{"role": "user", "content": t} for t in texts]
    marked = mark_rows_before_summary(rows[:old], {"role": "user", "content": "summary"}) + rows[old:]
    section = _build_verbatim_user_section(marked)
    carried = carried_sections("## Goal\nnarrative" + section)
    assert [(q.text, q.old) for q in carried.quotes] == [(t, i < old) for i, t in reversed(list(enumerate(texts)))]
    # Carried quotes predate the previous summary: rebuilt, every one sits under the OLD label (later changes win).
    everything_old = _build_verbatim_user_section(mark_rows_before_summary(rows, {"role": "user", "content": "s"}))
    assert _build_verbatim_user_section([], carried=carried.quotes) == everything_old


@SETTINGS
@given(older=st.lists(_SENTENCE, min_size=1, max_size=3, unique=True),
       carried=st.lists(_SENTENCE, min_size=1, max_size=3, unique=True),
       newer=st.lists(_SENTENCE, min_size=1, max_size=3, unique=True))
def test_carried_quotes_sit_between_older_and_newer_region_rows(older, carried, newer):
    # Region rows marked older than the previous summary predate its quotes; the other region rows are newer.
    older, carried, newer = ([f"{tag} {t}" for t in texts] for tag, texts in (("o", older), ("c", carried), ("n", newer)))
    previous = carried_sections(_build_verbatim_user_section([{"role": "user", "content": t} for t in carried]))
    region = mark_rows_before_summary([{"role": "user", "content": t} for t in older], {"role": "user", "content": "s"})
    region += [{"role": "user", "content": t} for t in newer]
    rebuilt = carried_sections(_build_verbatim_user_section(region, carried=previous.quotes))
    assert [q.text for q in rebuilt.quotes] == [*reversed(newer), *reversed(carried), *reversed(older)]


_SEPARATORS = st.sampled_from(("\r", "\x0b", "\x0c", "\x1c", "\x85", "\u2028", "\u2029", "\r\n"))


@SETTINGS
@given(parts=st.lists(_SENTENCE, min_size=2, max_size=4), seps=st.lists(_SEPARATORS, min_size=3, max_size=3),
       heading=st.booleans())
def test_quotes_with_any_line_separator_round_trip_and_stay_in_their_section(parts, seps, heading):
    # The renderer prefixes "> " after each \n only; the reader must split exactly there. A lone CR, U+2028 or form
    # feed inside a message (or a heading-like line after one) stays in the quote and never leaks to the narrative.
    text = seps[0].join(parts[:2]) + (seps[1] + "## Notes" if heading else "") + "".join(seps[2] + p for p in parts[2:])
    summary = "## Goal\nnarrative" + _build_verbatim_user_section([{"role": "user", "content": text}])
    assert [q.text for q in carried_sections(summary).quotes] == [text]
    assert without_code_built_sections(summary) == "## Goal\nnarrative"


def test_carried_opening_quote_yields_to_later_corrections():
    # The brief carried from an earlier summary is older than that summary: it renders under the OLD label, and the
    # footer gives later changes recorded in the narrative precedence over it (and over any selected quote).
    c = _compressor(rewrite_only=True)
    c._generate_summary([{"role": "user", "content": "Use Python for the service"}])
    c._generate_summary([{"role": "user", "content": "Use Rust instead"}])
    summary = c._generate_summary([{"role": "user", "content": "ship it"}])
    quotes = _section(summary, _LEAN_USER_MESSAGES_HEADING)
    assert f"{OLD_QUOTE_LABEL}\n> Use Python for the service" in quotes and "Use Rust instead" not in quotes
    assert "later changes recorded above take precedence" in quotes


def test_region_opening_quote_does_not_outrank_a_dropped_correction():
    # Within one region: "Use red", then "Switch to blue", then six full asks. The budget keeps the opening and the
    # newest asks and drops the correction; the footer must not say the kept quotes override the narrative.
    c = _compressor(rewrite_only=True)
    rows = [{"role": "user", "content": t} for t in ("Use red", "Switch to blue", *(f"{i}" + "x" * 3_999 for i in range(6)))]
    quotes = _section(c._generate_summary(rows), _LEAN_USER_MESSAGES_HEADING)
    assert "> Use red" in quotes and "Switch to blue" not in quotes
    assert "later changes recorded above take precedence" in quotes and "override any paraphrase" not in quotes


@SLOW
@given(brief_size=st.integers(_LEAN_USER_MESSAGE_MAX_CHARS + 1, _LEAN_OPENING_MESSAGE_MAX_CHARS - 100),
       spoken=st.booleans())
@_isolated_home
def test_an_image_only_first_message_leaves_the_opening_slot_to_the_written_brief(brief_size, spoken):
    # A row with nothing to quote (an image only) is not the opening brief; a short real message or spoken words are.
    c = _compressor()
    brief = ("BRIEF keep constraint " * (brief_size // 22 + 1))[:brief_size].strip()
    image = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}],
             "display_metadata": {PRESENTATION_KEY: USER_PRESENTATION}}  # tagged as the user's own row
    first = c._generate_summary([image, {"role": "user", "content": brief}])
    assert brief in _section(first, _LEAN_USER_MESSAGES_HEADING)
    for i in range(3):
        region = [row for j in range(7) for row in _round(i, f"next {j}", _LEAN_USER_MESSAGE_MAX_CHARS)]
        assert brief in _section(c._generate_summary(region), _LEAN_USER_MESSAGES_HEADING)
    # Control: a short real opening ("ok") keeps the slot.
    c = _compressor()
    ok = {"role": "user", "content": "ok"}
    if spoken:
        ok["display_metadata"] = {VOICE_TRANSCRIPT_METADATA_KEY: "User: keep the budget under two thousand"}
    quotes = _section(c._generate_summary([ok, *[row for j in range(7) for row in _round(0, f"n {j}", 4_000)]]),
                      _LEAN_USER_MESSAGES_HEADING)
    assert re.search(r"(?m)^> ok$", quotes)


# -- the budget covers the rendered quotes, including the heading and precedence note --------------------


def _budgeted_quotes(c: EchoingCompressor, summary: str) -> str:
    start = summary.index("\n\n" + _LEAN_USER_MESSAGES_HEADING)
    quotes, footer, _ = summary[start:].partition("\n\n" + _LEAN_RECOVERY_HEADING)
    assert footer
    assert estimate_tokens_rough(repr(quotes)) <= min(c.max_summary_tokens, 6_000)
    return quotes


@SLOW
@given(fallback=st.booleans(), repeated=st.booleans())
@_isolated_home
def test_quote_budget_keeps_the_latest_correction_but_skips_the_restated_copy(fallback, repeated):
    c = _compressor(available_tool_names=frozenset({"terminal"} if repeated else {"session_search"}))
    current = "OK" if repeated else "Current task\n" + "续" * 20_000
    correction = "Final review\n" + "检查\n" * (1_100 if repeated else 240) + "不要发布。"
    steps = [f"step {i}\n" + "检查\n" * 240 for i in range(8)]
    turns = [{"role": "user", "content": t} for t in [*steps, correction, "OK", current]]
    c._restated_inflight_row = dict(turns[-1])

    summary = c._build_static_fallback_summary(turns) if fallback else c._generate_summary(turns)
    assert len(c.sources) == (0 if fallback else 1)
    quotes = _budgeted_quotes(c, summary)
    assert quotes.count("> OK") == 1 and "> Current task" not in quotes
    assert quotes.index("> OK") < quotes.index("> Final review") < quotes.index("> 不要发布。")
    assert quotes.index("> 不要发布。") < quotes.index("> step 0")
    assert ("chars omitted" if repeated else "> step 5") in quotes
    footer = _section(summary, _LEAN_RECOVERY_HEADING)
    assert f"The {len(turns) - 1} compacted message(s)" in footer
    assert ("session_search" in footer) == (not repeated)


@settings(max_examples=8, deadline=None)
@given(window=st.integers(8_192, 160_000), size=st.integers(4_200, 11_800), fallback=st.booleans())
@example(window=8_192, size=1_000, fallback=False)
@example(window=16_384, size=200, fallback=True)
@example(window=64_000, size=11_800, fallback=True)
@example(window=64_000, size=11_800, fallback=False)
@example(window=160_000, size=11_800, fallback=False)
@_isolated_home
def test_quote_budget_resizes_a_carried_brief_once_for_the_current_window(window, size, fallback):
    brief = "Private ⟪A⟫ " + "甲" * size + " No uploads."
    first = _compressor(max_summary_tokens=4_096)
    previous = first._augment_summary_lean("Goal", [{"role": "user", "content": brief}])
    c = _compressor(rewrite_only=True)
    c.update_model("test/model", window)
    c._previous_summary = previous
    turns = [{"role": "user", "content": "Review " + "乙" * 2_900 + " Read only."}]
    summary = c._build_static_fallback_summary(turns) if fallback else c._generate_summary(turns)
    quotes = _budgeted_quotes(c, summary)
    assert quotes.index("Review ") < quotes.index("Read only.") < quotes.index("Private ⟪A⟫")
    assert "No uploads." in quotes
    assert "later changes recorded above take precedence" in quotes
    opening = quotes[quotes.index("Private ⟪A⟫"):]
    omitted = size - opening.count("甲")
    if omitted:
        assert opening.count("chars omitted") == 1
        assert f"{omitted:,} of {len(brief):,} chars omitted" in opening
    else:
        assert brief in opening and "chars omitted" not in opening


def test_quote_budget_reapplies_the_regular_cap_when_an_older_brief_returns():
    brief = "Opening " + "审" * 11_800 + " End of brief."
    first = _compressor(max_summary_tokens=4_096)
    previous = first._augment_summary_lean("Goal", [{"role": "user", "content": brief}])
    older = mark_rows_before_summary([{"role": "user", "content": "Original brief."}],
                                     {"role": "user", "content": previous})
    c = _compressor(_previous_summary=previous)
    quotes = _budgeted_quotes(c, c._augment_summary_lean("Goal", older + [{"role": "user", "content": "Current."}]))
    assert quotes.index("> Current.") < quotes.index("> Opening ") < quotes.index("> Original brief.")
    assert "End of brief." in quotes
    assert quotes.count("chars omitted") == 1
    assert f"{brief.count('审') - quotes.count('审'):,} of {len(brief):,} chars omitted" in quotes


@SLOW
@given(old=st.booleans(), ending=st.sampled_from(["", " ", "\n> ", "\r\n> ", "\n\n> "]))
@_isolated_home
def test_quote_budget_resizes_a_saved_pass_with_the_previous_precedence_note(old, ending):
    from agent.compaction.modes.prepared import PreparedSummary, _from_saved_row, _saved_row

    # The saved row version did not change when the renderer stopped promising every message.
    note = ("Every real user message from the compacted region, quoted verbatim. These are the user's actual "
            "words and override any paraphrase of them above")
    label = ""
    if old:
        note += f", except that a quote under {OLD_QUOTE_LABEL} loses to any later change recorded above"
        label = f"{OLD_QUOTE_LABEL}\n"
    # A trimmed voice appendix can leave a blank line. An image-only row used to leave an empty block.
    body = (f"Goal\n\n{_LEAN_USER_MESSAGES_HEADING}\n{label}> Review.\n> ## Context Recovery\n> "
            + "甲" * 2_800 + f"\n> Do not publish.{ending}\n({note}.)"
            + _build_recovery_footer("summary-snowball", 1))
    saved = PreparedSummary("summary-snowball", 0, 1, (("user", "uid", "digest"),),
                            f"{SUMMARY_PREFIX}\n{body}", body)
    restored = _from_saved_row(_saved_row(saved))
    assert isinstance(restored, PreparedSummary) and restored.restored
    c = _compressor(max_summary_tokens=409)
    quotes = _budgeted_quotes(c, c._adopt_prepared_summary(restored))
    assert quotes == _budgeted_quotes(c, c._previous_summary or "")
    assert "> Review.\n> ## Context Recovery\n" in quotes and "> Do not publish." in quotes
    assert (OLD_QUOTE_LABEL in quotes) == old and note not in quotes


def test_quote_budget_handles_pasted_markers_and_redacted_legacy_excerpts():
    # A pasted marker cannot pull a suffix back in from beyond the character limit.
    pasted = elide_middle("甲" * 5_000 + "OUTSIDE", 4_005, 7)
    rows = [{"role": "user", "content": "Start."}, {"role": "user", "content": pasted}]
    c = _compressor()
    quotes = _budgeted_quotes(c, c._augment_summary_lean("Goal", rows))
    assert "甲" in quotes and "OUTSIDE" not in quotes
    c.max_summary_tokens = 409
    text = "Review this. " + elide_middle("X" * 150, 10, 10) + "甲" * 12_500 + "OUTSIDE"
    quotes = _budgeted_quotes(c, c._augment_summary_lean("Goal", [{"role": "user", "content": text}]))
    assert "Review this." in quotes and "OUTSIDE" not in quotes and quotes.count("chars omitted") == 1

    # Older summaries shortened sensitive values after adding a character marker.
    original = "Keep ⟪draft⟫ private. " + "甲" * 14_000
    saved = elide(original, 12_000).replace("甲" * 10, "masked", 1)
    c._previous_summary = "Goal\n\n" + _LEAN_USER_MESSAGES_HEADING + "\n> " + saved
    quotes = _budgeted_quotes(c, c._augment_summary_lean("Goal", [{"role": "user", "content": "Check."}]))
    assert "Keep ⟪draft⟫ private. masked" in quotes and quotes.count("chars omitted") == 1
    assert f"of {len(original) - 4:,} chars omitted" in quotes


def test_quote_budget_counts_apostrophes_escaped_by_the_surrounding_summary():
    c = _compressor(max_summary_tokens=2_000)
    values = ", ".join(["'NY'", "'CA'", "'SF'"] * 200)
    turns = [{"role": "user", "content": f"{name} = [{values}]"} for name in ("previous", "current")]
    summary = c._augment_summary_lean('Check the "region" field.', turns)
    assert turns[-1]["content"] in _budgeted_quotes(c, summary)
    # The double quotes in the reply make repr escape every apostrophe in the pasted code.
    through_quotes = summary.partition("\n\n" + _LEAN_RECOVERY_HEADING)[0]
    before = through_quotes.partition("\n\n" + _LEAN_USER_MESSAGES_HEADING)[0]

    def preflight(text):
        return estimate_messages_tokens_rough([{"role": "user", "content": text}])

    assert preflight(through_quotes) - preflight(before) <= c.max_summary_tokens


def test_quote_budget_keeps_more_than_half_a_request_just_over_the_limit():
    c = _compressor(max_summary_tokens=2_000)
    request = "甲" * 800 + "不要外发。" + "乙" * 1_200 + "只需检查。"
    summary = c._augment_summary_lean("", [{"role": "user", "content": request}])
    quotes = _budgeted_quotes(c, summary)
    assert "不要外发。" in quotes and "只需检查。" in quotes and "chars omitted" in quotes
    assert quotes.count("甲") + quotes.count("乙") > 1_000


# -- anchors: carried as entries (label, value, count), never re-scanned as text --------------------------

_ERROR_TEXT = st.builds(lambda name, words, tail: f"{name}: {words}{tail}",
                        st.sampled_from(("ValueError", "KeyError", "ConnectionError", "Exception")),
                        st.lists(_WORD, min_size=1, max_size=3).map(", ".join),
                        st.sampled_from(("", " (x2)", ", got 4", " (3, 4), expected (4, 3)", ", KeyError raised")))
_ANCHOR_FRAGMENT = st.one_of(
    _ERROR_TEXT,
    st.integers(100, 99_999).map(lambda n: f"#{n}"),
    st.builds(lambda a, b: f"src/{a}/{b}.py", _WORD, _WORD),
    st.builds(lambda a, b, n: f"https://{a}.org/src/{b}.py#{n}", _WORD, _WORD, st.integers(1000, 9999)),
    st.builds(lambda a: f"See https://{a}.com.", _WORD),
    st.builds(lambda a: f"fix/{a}-branch", _WORD),
)


@SETTINGS
@given(fragments=st.lists(_ANCHOR_FRAGMENT, min_size=1, max_size=30), same_line=st.booleans())
def test_anchor_index_is_a_fixed_point_of_its_own_carry(fragments, same_line):
    # Errors holding ", " or ending in "(x2)", several errors on one line, a URL that holds a file and an issue, a
    # URL before a period: rebuilt from its own entries alone, the index comes back identical (values and counts).
    index = build_anchor_index((" " if same_line else "\n").join(fragments))
    entries = anchor_index_entries(index)
    assert all(e.value in " ".join(fragments) for e in entries)
    assert build_anchor_index("", carried=entries) == index
    assert carried_sections("## Goal\nn" + index).anchors == tuple(entries)


def test_legacy_error_lines_split_only_where_another_error_starts():
    # Summaries written before errors had a line each joined them with ", ".
    legacy = "## Anchor Index (mechanically extracted, exact)\nerrors: ValueError: expected 3, got 4, KeyError: 'a'(x2)"
    assert [(e.value, e.count) for e in anchor_index_entries(legacy)] == [("ValueError: expected 3, got 4", 1),
                                                                         ("KeyError: 'a'", 2)]


@SETTINGS
@given(one_offs=st.integers(79, 90), new_hits=st.integers(1, 3))
def test_carried_counts_keep_frequent_anchors_when_a_category_is_full(one_offs, new_hits):
    # A full files category (cap 80): the x30 file stays, a new file is admitted, the oldest one-off goes.
    previous = build_anchor_index("\n".join(["src/hot.py"] * 30 + [f"src/f{i:03d}.py" for i in range(one_offs)]))
    carried = anchor_index_entries(previous)
    files = [e.value for e in anchor_index_entries(build_anchor_index("src/new.py " * new_hits, carried=carried))
             if e.label == "files"]
    kept_one_offs = [f for f in files if f.startswith("src/f")]
    assert files[0] == "src/hot.py" and "src/new.py" in files and len(files) == 80
    assert kept_one_offs == [e.value for e in carried if e.value.startswith("src/f")][:len(kept_one_offs)]


@SETTINGS
@given(long_files=st.integers(70, 80), extra=st.integers(1, 3))
def test_a_large_category_never_removes_the_categories_after_it(long_files, extra):
    # Long paths fill the files line past the budget; a fresh error and URL (later categories) are still listed.
    paths = [f"src/{'d' * 70}/m{i:03d}.py" for i in range(long_files + extra)]
    index = build_anchor_index("\n".join([*paths, "ValueError: fresh failure", "https://example.org/run/1"]))
    labels = {e.label for e in anchor_index_entries(index)}
    assert {"files", "errors", "urls"} <= labels
    body = index.split(_LEAN_ANCHOR_HEADING + "\n", 1)[1].rsplit("\n(Exact identifiers", 1)[0]
    assert len(body.replace("\n", "")) <= _LEAN_ANCHOR_BUDGET_CHARS


def test_an_entry_that_does_not_fit_never_blocks_smaller_later_entries():
    # The oldest file is too long for what is left; later categories' second entries still fit and are listed.
    small = [f"src/pkg/mod{i:03d}.py" for i in range(60)]
    text = "\n".join([f"src/{'h' * 6_500}.py", *small, "ValueError: one", "KeyError: two",
                      "https://example.org/a/1", "https://example.org/b/2"])
    entries = anchor_index_entries(build_anchor_index(text))
    assert {"ValueError: one", "KeyError: two", "https://example.org/a/1", "https://example.org/b/2"} <= {
        e.value for e in entries}
    assert set(small) <= {e.value for e in entries}


# -- [SKILL_PRUNED] markers survive the strip -------------------------------------------------------------


_MARKER = _skill_pruned_marker("deploy-checklist")


class MarkerInSectionCompressor(EchoingCompressor):
    """The summary model writes a pruned-skill marker only inside a code-built section it was told not to write."""

    heading = _LEAN_ANCHOR_HEADING

    def _call_summary_llm(self, messages, prompt_started_at, data_use=frozenset()):
        self.sources.append(_content_text_for_contains(messages[-1].get("content")))
        return f"## Goal\nwork continues.\n\n{self.heading}\n{_MARKER}"


@SLOW
@given(heading=st.sampled_from(HEADINGS), fresh=st.booleans())
@_isolated_home
def test_a_pruned_skill_marker_inside_a_dropped_section_is_restored(heading, fresh):
    def make() -> MarkerInSectionCompressor:
        c = MarkerInSectionCompressor(model="test/model", threshold_percent=0.5, protect_first_n=1, protect_last_n=1,
                                      quiet_mode=True, config_context_length=100_000, tail_mode="lean")
        c.sources, c.heading = [], heading
        c.on_session_start("summary-snowball")
        return c

    c = make()
    turns = [{"role": "assistant", "content": None, "tool_calls": [{"id": "s1", "type": "function", "function": {
        "name": "skill_view", "arguments": '{"name": "deploy-checklist"}'}}]},
             {"role": "tool", "tool_call_id": "s1", "content": "# Deploy checklist\n1. tag the release"},
             {"role": "user", "content": "go on"}]
    summary = c._generate_summary(turns)
    assert summary.count(_MARKER) == 1
    if fresh:
        previous, c = summary, make()
        c._previous_summary = previous
    second = c._generate_summary([{"role": "user", "content": "next"}])
    assert second.count(_MARKER) == 1 and _MARKER in c._previous_summary


@SETTINGS
@given(narrative=st.lists(_SENTENCE, min_size=1, max_size=4).map("\n".join), after=_SENTENCE)
def test_stripping_code_built_sections_keeps_narrative_and_quoted_headings(narrative, after):
    quoted = f"> {_LEAN_ANCHOR_HEADING}"  # a quoted heading is content
    body = f"## Goal\n{narrative}\n{quoted}"
    text = body + _STALE_SECTIONS + f"\n## Critical Context\n{after}"
    stripped = without_code_built_sections(text)
    assert stripped == f"{body}\n\n## Critical Context\n{after}"
    assert without_code_built_sections(stripped) == stripped
    assert all(_heading_count(stripped, h) == 0 for h in HEADINGS)


@SETTINGS
@given(heading=st.sampled_from(HEADINGS), padding=st.integers(0, 6_000))
def test_the_deterministic_fallback_keeps_a_marker_the_previous_summary_held(heading, padding):
    # The fallback quotes a cut snapshot of the previous summary without its code-built sections; a marker held only
    # there (or past the cut) is restored from the previous summary itself.
    c = _compressor()
    c._previous_summary = f"## Goal\nold work {'p' * padding}\n\n{heading}\n{_MARKER}"
    fallback = c._build_static_fallback_summary([{"role": "user", "content": "carry on"}], reason="test")
    assert fallback.count(_MARKER) == 1


# -- #181216: a fallback handoff keeps the corrections its snapshot cannot narrate -------------------------

_OPENING = "Publish after review. Budget CAD 740."
_CANCELLATION = "Cancel publication permanently. Budget CAD 470 instead."


def _exchange(text: str) -> list[Row]:
    return [{"role": "user", "content": text}, {"role": "assistant", "content": "Noted."}]


def _fallback_window(c: ContextCompressor, rows: list[Row]) -> str:
    """One deterministic fallback window, carried into the next as the failure path stores it."""
    text = c._build_static_fallback_summary(rows, reason="test outage")
    c._previous_summary = c._strip_summary_prefix(text)
    return text


def test_a_fallback_window_keeps_a_correction_the_next_one_cannot_narrate():
    # The fallback writes no narrative and ``## Last Dropped Turns`` keeps 8 rows, so a correction that fell out of
    # the rebuilt window's own quotes survived only as a carried quote: carrying the opening brief alone dropped it.
    c = _compressor()
    first = [*_exchange(_OPENING), *_exchange(_CANCELLATION),
             *(row for i in range(5) for row in _exchange(f"Check sample {i}."))]
    assert _CANCELLATION in _fallback_window(c, first)
    second = _fallback_window(c, _exchange("Compare the two headings."))
    assert _CANCELLATION in second and _OPENING in second


@_isolated_home
def test_a_long_paste_does_not_separate_a_cancellation_from_the_opening_brief():
    paste = "Review notes\n" + "字" * 3_000 + "\nEnd of notes."
    later = [*_exchange(paste), *_exchange("Check the headings.")]
    without_change = _build_verbatim_user_section([*_exchange(_OPENING), *later])
    # Put the cut inside the paste, then just past it. In both cases shortening the paste buys
    # enough room for the correction. No model is available to record it during the outage.
    for limit in (2_048, estimate_tokens_rough(repr(without_change)) + 1):
        c = _compressor(max_summary_tokens=limit)
        first = _fallback_window(c, [*_exchange(_OPENING), *_exchange(_CANCELLATION), *later])
        second = _fallback_window(c, _exchange("Check the references."))
        for handoff in (first, second):
            quotes = _budgeted_quotes(c, handoff)
            assert quotes.index("Check the headings.") < quotes.index("Review notes")
            assert quotes.index("End of notes.") < quotes.index(_CANCELLATION) < quotes.index(_OPENING)
        c._generate_summary(_exchange("Now draft the summary."))
        assert _CANCELLATION in _previous_block(c.sources[-1])
        c._generate_summary(_exchange("Compare both drafts."))
        assert _LEAN_USER_MESSAGES_HEADING not in _previous_block(c.sources[-1])


@_isolated_home
def test_an_older_paste_cannot_displace_a_newer_revision_that_fits():
    # The older paste is shorter in characters but costs more tokens.
    c = _compressor(max_summary_tokens=2_048)
    paste = "甲" * 1_750 + " Publish."
    revision = "x" * 1_500 + " Cancel publication. " + "y" * 1_500
    rows = [*_exchange("Check the draft."), *_exchange(paste), *_exchange(revision)]
    assert revision in _budgeted_quotes(c, _fallback_window(c, rows))


@_isolated_home
def test_the_spoken_correction_before_a_paste_keeps_its_place():
    c = _compressor(max_summary_tokens=2_048)
    note = "User: Cancel publication. Keep it private."
    correction = _exchange("Recheck.")
    correction[0]["display_metadata"] = {VOICE_TRANSCRIPT_METADATA_KEY: note}
    rows = [*_exchange(_OPENING), *correction, *_exchange("甲" * 500), *_exchange("乙" * 1_750)]
    quotes = _budgeted_quotes(c, _fallback_window(c, rows))
    assert note in quotes and "乙" * 1_750 in quotes


@_isolated_home
def test_a_short_voice_exchange_stays_together_before_a_long_paste():
    earlier, correction = _exchange("Earlier."), _exchange("Update.")
    earlier[0]["display_metadata"] = {VOICE_TRANSCRIPT_METADATA_KEY: "User: Approved."}
    correction[0]["display_metadata"] = {VOICE_TRANSCRIPT_METADATA_KEY: "User: Cancel it.\nUser: Continue."}
    tail = [*_exchange("Draft " + "甲" * 1_900 + " end."), *_exchange("Check headings."),
            *_exchange("Check names."), *_exchange("Check spelling."), *_exchange("Check dates.")]
    # The paste just fits. Neither an older voice note nor a spoken follow-up should
    # change which correction survives when we make room for it.
    for follow_up in ("", "User: Check dates."):
        tail[0]["display_metadata"] = {VOICE_TRANSCRIPT_METADATA_KEY: follow_up}
        alone = _build_verbatim_user_section([*_exchange(_OPENING), *tail])
        c = _compressor(max_summary_tokens=estimate_tokens_rough(repr(alone)) + 2, available_tool_names=frozenset())
        rows = [*_exchange(_OPENING), *earlier, *correction, *tail]
        quotes = _budgeted_quotes(c, _fallback_window(c, rows))
        assert "User: Cancel it." in quotes and "User: Continue." in quotes
        assert not follow_up or follow_up in quotes
        assert "Draft " in quotes and " end." in quotes and "Check dates." in quotes
        _fallback_window(c, _exchange("Compare the drafts."))
        c._generate_summary(_exchange("Summarize."))
        assert "User: Cancel it." in _previous_block(c.sources[-1])


def test_a_model_written_lean_summary_still_carries_the_opening_brief_alone():
    # #178935 anti-snowball: a successful summary narrates the earlier regions, so code carries only its brief.
    c = _compressor(rewrite_only=True)
    c._previous_summary = "## Goal\nwork continues." + _build_verbatim_user_section(
        [{"role": "user", "content": _OPENING}, {"role": "user", "content": _CANCELLATION}])
    quotes = _section(c._generate_summary(_exchange("Compare the two headings.")), _LEAN_USER_MESSAGES_HEADING)
    assert _OPENING in quotes and _CANCELLATION not in quotes


def test_a_quote_too_long_for_the_room_left_does_not_starve_a_shorter_correction():
    # At the budget tail, one quote with no room stopped the scan; a shorter correction behind it still had room,
    # and the "> " marks and labels are the only budget the skipped quote would have taken.
    fill = [_LEAN_USER_MESSAGE_MAX_CHARS] * 5
    room = ELISION_MARKER_MAX_LEN - 1  # what is left when the oversized quote is reached, inside the marker floor
    carried = (
        *[CarriedQuote("y" * size) for size in fill],
        CarriedQuote("f" * (_LEAN_USER_MESSAGES_BUDGET_CHARS - len(_OPENING) - sum(fill) - room)),
        CarriedQuote("z" * 200),  # longer than the room left: skipped, never a stop
        CarriedQuote("Cancel it."),
        CarriedQuote(_OPENING),  # the oldest quote: the session's opening brief
    )
    quotes = _section(_build_verbatim_user_section([], carried=carried), _LEAN_USER_MESSAGES_HEADING)
    assert "> Cancel it." in quotes and _OPENING in quotes and "z" * 200 not in quotes


def test_a_recovering_model_summary_is_handed_the_fallback_quotes():
    # A fallback leaves the correction only in its quote section, and the model prompt drops every code-built section,
    # so the summarizer that replaces the fallback must be handed those quotes once. Its own narrative then carries
    # the correction, and the section it rebuilds goes back to the opening brief alone (#178935).
    c = _compressor()
    _fallback_window(c, [*_exchange(_OPENING), *_exchange(_CANCELLATION),
                         *(row for i in range(5) for row in _exchange(f"Check sample {i}."))])
    _fallback_window(c, _exchange("Compare the two headings."))
    recovered = c._generate_summary(_exchange("Now draft the summary."))
    handed = _previous_block(c.sources[-1])
    assert _CANCELLATION in handed and _LEAN_USER_MESSAGES_HEADING in handed
    assert "Recovered from a deterministic fallback" not in handed  # the marker itself never reaches the model
    quotes = _section(recovered, _LEAN_USER_MESSAGES_HEADING)
    assert _OPENING in quotes and _CANCELLATION not in quotes
    # Recovered, the handoff is a model summary again: the next prompt strips code-built sections as usual.
    c._generate_summary(_exchange("Ship it."))
    assert _LEAN_USER_MESSAGES_HEADING not in _previous_block(c.sources[-1])
    rebuilt = c._previous_summary or ""
    assert [_heading_count(rebuilt, h) for h in (_LEAN_USER_MESSAGES_HEADING, _LEAN_RECOVERY_HEADING)] == [1, 1]


def _model_summary_holding(*quotes: str) -> str:
    return "## Goal\nwork continues." + _build_verbatim_user_section(
        [{"role": "user", "content": text} for text in quotes])


def test_a_fallback_after_a_model_summary_keeps_the_brief_alone():
    # A model summary narrates the earlier asks, so only the brief carries over: a fallback exists to shrink the
    # handoff, and re-quoting every earlier message would grow the very window it is compressing (#181216).
    c = _compressor()
    c._previous_summary = _model_summary_holding(_OPENING, _CANCELLATION)
    quotes = _section(c._build_static_fallback_summary(_exchange("Compare the two headings."), reason="test"),
                     _LEAN_USER_MESSAGES_HEADING)
    assert _OPENING in quotes and _CANCELLATION not in quotes


def test_a_quoted_fallback_marker_does_not_make_a_model_summary_a_fallback():
    # A user can quote that Goal line: only the summary body outside its code-built sections may classify it.
    summary = _model_summary_holding(f"the last handoff said: {_STATIC_FALLBACK_MARKER}")
    assert static_fallback_quote_section(summary) == ""


def test_a_legacy_handoff_is_not_given_a_second_quote_section():
    # Legacy mode keeps the previous summary's code-built sections as they are, so handing it the same quotes again
    # would duplicate the section and the recovery note.
    c = _compressor()
    c._previous_summary = _fallback_window(c, [*_exchange(_OPENING), *_exchange(_CANCELLATION)])  # lean, with quotes
    c.tail_mode = "legacy"  # unchanged previous summary, sections included
    handed = c._bounded_previous_summary()
    assert handed.count(_LEAN_USER_MESSAGES_HEADING) == 1
    assert "The fallback handoff above" not in handed and "The handoff above is a deterministic fallback" not in handed

