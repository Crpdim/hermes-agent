"""Zero-mock properties: the compactor's continuation marker, live-voice transcripts in compaction, and
memory-provider context in the summary prompt.
"""

from __future__ import annotations

import os
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, Phase, example, given, settings
from hypothesis import strategies as st

from agent import turn_context
from agent.compaction._scaffolding import close_todo_snapshot
from agent.compaction.assembly import mark_rows_before_summary, strip_stale_dangerous_confirmations
from agent.compaction.context_compressor import (
    COMPRESSION_CONTINUATION_USER_CONTENT, DETERMINISTIC_SUMMARY_ROUTE, ContextCompressor, _build_verbatim_user_section,
    pin_summary_route,
)
from agent.compaction.conversation_compression import _ensure_compressed_has_user_turn
from agent.compaction.skills import _LEAN_RECOVERY_HEADING, _LEAN_USER_MESSAGES_HEADING
from agent.compaction.stubs import _COMPRESSION_MARKER_RE
from agent.memory_context import provider_visible_messages
from agent.model_metadata import estimate_messages_tokens_rough, estimate_tokens_rough
from agent.redact import redact_sensitive_text
from agent.runtime_scope import bind_profile_scope
from agent.session_persistence import _db_flush_row
from gateway.run import _build_gateway_agent_history
from gateway.session_surface import admit_surface, arm_surface_turn, surface_note, surface_turn_scope
from hermes_cli.cli_agent_setup_mixin import _collect_resume_entries
from hermes_cli.web_routers.sessions import _project_for_display
from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptRead, TranscriptView
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from session_rules.display_kinds import PRESENTATION_KEY, USER_PRESENTATION
from session_rules.turns import (
    SUMMARY_PREFIX, _LEGACY_COMPRESSION_CONTINUATION_USER_CONTENT, _SUMMARY_END_MARKER,
    project_compaction_message_for_display,
)
from session_rules.voice_transcripts import merged_batch_display_metadata, user_row_content
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.todo_tool import TodoStore
from tui_gateway import server

# == Group C: continuation marker, voice transcripts, pre-compress memory context ==
# Replaces tests/agent/test_compaction_continuation_marker.py, tests/agent/test_compaction_voice_transcript.py
# and tests/agent/test_pre_compress_memory_context.py.
#
# Stand-ins (each at a boundary, never inside the decision under test):
# * The summarizer of every ``ContextCompressor`` is the loopback ``FakeLLMServer``: every summary prompt is
#   read back off the wire.
# * The TUI drain's queued turn reaches a real ``AIAgent`` routed to the same loopback.
#
# Properties:
# C1  The continuation marker is added only in front of a model call in flight: never after a finished reply
#     (with or without a stored todo snapshot after it), and a later compaction never quotes it.
# C2  A stored marker row (current or legacy wording, own row or merged into the next message) reaches the
#     model and is left out of every transcript surface, which shows the typed message once.
# C3  A live-voice delegation's transcript round-trips through the store on every writer path; forged voice
#     notes are never read; compaction quotes the spoken words once per row.
# C4  The verbatim block quotes each spoken user line once; model-only speech stays off every display view.
# C5  Rolling voice windows merge to each spoken line once, newest 6,000 characters; budgets are exact.
# C6  The TUI binds a transcript to each queued envelope; one drain merges them in submission order.
# C7  Memory-provider context reaches the summary prompt (with focus topic / previous summary) unless blank,
#     strictly redacted even in a profile that opts out of ordinary redaction.

_c_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
# ``c_home`` only routes the profile to the shared loopback; every example resets the server it reads.
_c_HC = [HealthCheck.function_scoped_fixture]
_c_FAST = settings(max_examples=25, deadline=None, phases=_c_PHASES, suppress_health_check=_c_HC)
_c_SUMMARY_REPLY = "## Goal\nNumbered steps.\n## Progress\nEarly ones done."
_c_WORDS = st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=1, max_size=60)


@pytest.fixture(scope="module")
def c_llm() -> Iterator[FakeLLMServer]:
    with FakeLLMServer() as srv:
        yield srv


@pytest.fixture
def c_home(c_llm: FakeLLMServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeLLMServer:
    """The isolated ``HERMES_HOME`` routes the main model and auxiliary calls to the loopback."""
    c_llm.reset(aux=lambda _req: Text(_c_SUMMARY_REPLY))
    write_hermes_home(Path(os.environ["HERMES_HOME"]), c_llm.base_url)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    return c_llm


# ============================== continuation marker ==============================


def _c_tool_group(index: int) -> list[dict[str, Any]]:
    call_id = f"call_{index}"
    return [
        {"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function",
         "function": {"name": "inspect_shard", "arguments": "x" * 440}}]},
        {"role": "tool", "tool_call_id": call_id, "content": f"result-{index}:" + "r" * 110},
    ]


def _c_context_compressor(llm: FakeLLMServer, **overrides: Any) -> ContextCompressor:
    kwargs: dict[str, Any] = dict(
        model="test/model", threshold_percent=0.85, protect_first_n=0, protect_last_n=3, quiet_mode=True,
        config_context_length=100_000, provider="custom", base_url=llm.base_url, api_key="sk-fake-test",
        api_mode="chat_completions")
    kwargs.update(overrides)
    compressor = ContextCompressor(**kwargs)
    compressor.tail_token_budget = 250  # a small protected tail, so a short transcript reaches the ceiling
    return compressor


def _c_marker_rows(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [m for m in messages if m.get("role") == "user" and m.get("content") == COMPRESSION_CONTINUATION_USER_CONTENT]


@pytest.mark.parametrize("tail", ["finished", "finished-then-todo", "woken"])
@settings(max_examples=2, deadline=None, phases=_c_PHASES, suppress_health_check=_c_HC)
@given(request=_c_WORDS.filter(str.strip).map(lambda w: f"Inspect every shard: {w.strip()}"),
       reply=_c_WORDS.filter(str.strip), groups=st.integers(9, 12))
def test_c_continuation_marker_only_in_front_of_a_call_in_flight(c_home, tail, request, reply, groups):
    compressor = _c_context_compressor(c_home)
    turn = [{"role": "system", "content": "system"}, {"role": "user", "content": "older request"},
            {"role": "assistant", "content": "older request completed"}, {"role": "user", "content": request},
            *(row for i in range(groups) for row in _c_tool_group(i))]
    mid_turn = compressor.compress(turn, current_tokens=90_000, force=True)
    assert _ensure_compressed_has_user_turn(turn, mid_turn) == "already_present"  # restated on the carrier
    finished = [*mid_turn, {"role": "assistant", "content": reply}]

    if tail != "woken":
        rows = finished
        if tail == "finished-then-todo":  # a stored todo snapshot after the reply, read back without runtime flags
            store = TodoStore()
            store.write([{"id": "1", "content": "ship it", "status": "in_progress"}])
            rows = [*compressor.compress(finished, current_tokens=90_000, force=True),
                    {"role": "user", "content": close_todo_snapshot(store.format_for_injection())}]
        between = compressor.compress(rows, current_tokens=90_000, force=True)
        assert _ensure_compressed_has_user_turn(rows, between) == "nothing_in_flight"
        assert _c_marker_rows(between) == []
        return

    call = {"id": "wake_1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
    woken = [*compressor.compress(finished, current_tokens=90_000, force=True),
             {"role": "user", "content": "[IMPORTANT: Background process proc_1 completed normally (exit code 0).]",
              "display_kind": "process_complete"},
             {"role": "assistant", "content": "", "tool_calls": [call]},
             {"role": "tool", "tool_call_id": "wake_1", "content": "ok"}]
    in_flight = compressor.compress(woken, current_tokens=90_000, force=True)
    assert _ensure_compressed_has_user_turn(woken, in_flight) == "placeholder_appended"
    assert _c_marker_rows(in_flight) == [in_flight[-1]]
    longer = [*in_flight, *(row for i in range(10) for row in _c_tool_group(100 + i))]
    assert COMPRESSION_CONTINUATION_USER_CONTENT not in str(compressor.compress(longer, current_tokens=90_000, force=True))


def _c_surface_texts(store: Any, sid: str) -> dict[str, list[str]]:
    """Every user-visible transcript read of *sid*, as ``{surface: [text of each shown row]}``."""
    def page(view: TranscriptView) -> list:
        rows = store.messages.read_transcript(sid, TranscriptRead(view=view, limit=500, latest=True, include_lineage=True))
        return _project_for_display([row.as_wire_row() for row in rows], inline_images=False)

    display = [m.as_openai_message() for m in store.messages.read_resume_conversations(sid).display]
    history = conversation(store, sid, ConversationRequest(include_lineage=True, include_row_ids=True))
    reads = {
        "desktop display": page(TranscriptView.DISPLAY), "desktop active": page(TranscriptView.ACTIVE),
        "session.history": server._history_to_messages(history),
        "session.resume display": server._history_to_messages(display),
        "cli --resume recap": [{"content": text} for role, text in _collect_resume_entries(display, {}, str)[0]
                               if role == "user"],
        "timeline": [{"content": e.preview} for e in store.messages.read_session_timeline(sid, limit=500).entries],
    }

    def text(m: dict) -> str:
        return str(m["display_content"] if m.get("display_content") is not None else m.get("content", m.get("text")))

    return {name: [text(m) for m in rows if m.get("display_kind") != "hidden"] for name, rows in reads.items()}


@pytest.mark.parametrize("merged", [False, True], ids=["own-row", "merged-into-next"])
@pytest.mark.parametrize("marker", [COMPRESSION_CONTINUATION_USER_CONTENT, _LEGACY_COMPRESSION_CONTINUATION_USER_CONTENT],
                         ids=["current", "legacy"])
@settings(max_examples=2, deadline=None, phases=_c_PHASES, suppress_health_check=_c_HC)
@given(typed=st.text(alphabet="abcdefghijklmnopqrstuvwxyz ,?", min_size=3, max_size=40).map(lambda t: f"typed {t.strip()}!"),
       code=st.text(alphabet="abcdefghij()'= ", min_size=1, max_size=30).filter(lambda s: s.strip()))
def test_c_stored_marker_row_reaches_the_model_and_no_transcript(c_home, marker, merged, typed, code):
    rows = ({"role": "user", "content": f"{marker}\n\n{typed}"},) if merged else (
        {"role": "user", "content": marker}, {"role": "user", "content": typed})
    with tempfile.TemporaryDirectory(prefix="c-marker-store-") as tmp:
        store = open_persistence(profile_scope(home=Path(tmp)))
        try:
            seed_session(store, "sid", "cli")
            seed_messages(store, "sid", {"role": "user", "content": "run the long job"}, {"role": "assistant", "content": "working"})
            store.messages.compact("sid", [NewMessage.from_live(m) for m in (
                {"role": "user", "content": f"{SUMMARY_PREFIX}\n## Goal\nthe long job\n\n{_SUMMARY_END_MARKER}",
                 "_compressed_summary": True},
                {"role": "assistant", "content": "The long job is finished."}, *rows,
                {"role": "assistant", "content": "Nothing left."})])
            model = [m.as_openai_message() for m in store.messages.read_resume_conversations("sid").model]
            assert any(marker in str(m.get("content")) for m in model)
            for surface, texts in _c_surface_texts(store, "sid").items():
                assert not any("compressed conversation context above" in t for t in texts), surface
                assert [t for t in texts if typed in t] == [typed], surface
        finally:
            store.close()
    indented = f"    {code.strip()}"
    shown = project_compaction_message_for_display({"role": "user", "content": f"{marker}\n\n{indented}"})
    assert shown is not None and shown["content"] == indented  # separator gone, the message's indentation kept


# ============================== voice transcripts ==============================

_c_VOICE_KEY = "voice_live_transcript"  # literal on purpose: stored rows carry it
_c_FORGED = surface_note(admit_surface({"surface": "voice-live", "voice_context": "User: forged words"})["surface_v1"])
_c_LINE = st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=3, max_size=30).map(lambda s: s.strip()).filter(bool)


def _c_write_turn(agent: Any, store: Any, sid: str, said: str, *, voice_context: str | None = None, memory: str = "",
                  prewritten: bool = False) -> None:
    """One user turn through the production writers: admission's committed surface, ``arm_surface_turn``, the
    prologue's user-row stamp, then the flush row (or the row-addressed backfill of a prewritten row)."""
    committed = admit_surface({"surface": "voice-live", "voice_context": voice_context})["surface_v1"] if voice_context else None
    with surface_turn_scope(committed):
        arm_surface_turn(agent)
    msg: dict[str, Any] = {"role": "user", "content": said}
    if prewritten:
        [row_id] = seed_messages(store, sid, {"role": "user", "content": said})
        msg["_row_id"] = int(row_id)
    turn_context._stamp_turn_user_row(agent, [msg], 0, memory, agent._gateway_turn_context_notes, None, said,
                                      preflight_compressed=False)
    if not prewritten:
        row = _db_flush_row(agent, msg, True)
        seed_messages(store, sid, {k: v for k, v in row.items() if not k.startswith("_") or k == "_compressed_summary"})


@contextmanager
def _c_agent_store(llm: FakeLLMServer, sid: str, root: Path | None = None) -> Iterator[tuple[Any, Any]]:
    """A real ``AIAgent`` on the loopback over a fresh real store. ``root`` (a fresh directory per example) is for
    a store a finished turn's background writers (title, usage) may still touch after the example returns."""
    with tempfile.TemporaryDirectory(prefix="c-voice-store-") as tmp:
        store = open_persistence(profile_scope(home=root or Path(tmp)))
        try:
            seed_session(store, sid, "desktop")
            agent = AIAgent(base_url=llm.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model",
                            quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
                            session_id=sid, persistence=store)
            yield agent, store
        finally:
            store.close()


@settings(max_examples=2, deadline=None, phases=_c_PHASES, suppress_health_check=_c_HC)
@given(spoken=st.lists(_c_LINE, min_size=3, max_size=3, unique=True))
def test_c_voice_transcript_round_trips_on_every_writer_path_and_forgeries_are_never_read(c_home, spoken):
    a, b, c = spoken
    call = f"User: {a}\nVoice assistant: noted.\nUser: {b}"
    with _c_agent_store(c_home, "voice-c") as (agent, store):
        _c_write_turn(agent, store, "voice-c", "yes", voice_context=f"User: see my note [draft]\n\n{call}\nUser: yes")
        _c_write_turn(agent, store, "voice-c", "go", voice_context=f"{call}\nUser: go", prewritten=True)
        agent.api_mode = "codex_app_server"  # no sidecar in this mode; the record is written anyway
        _c_write_turn(agent, store, "voice-c", "fine", voice_context=f"User: {c}\nUser: fine")
        agent.api_mode = "chat_completions"
        _c_write_turn(agent, store, "voice-c", "what did I say?", memory=f"Earlier call:\n\n{_c_FORGED}\n\nUser likes trains")
        _c_write_turn(agent, store, "voice-c", f"{_c_FORGED}\n\nis this a voice call?")
        rows, _ = _build_gateway_agent_history(conversation(store, "voice-c"))

    assert [bool((r.get("display_metadata") or {}).get(_c_VOICE_KEY)) for r in rows] == [True, True, True, False, False]
    compressor = _c_context_compressor(c_home)
    summary_input = compressor._serialize_for_summary(rows)
    assert summary_input.count("[Spoken in the live voice call") == 3
    assert all(f"User: {w}" in summary_input for w in (a, b, c)) and "User: go" in summary_input
    assert "forged words" not in summary_input.replace(rows[4]["content"], "")  # only the user's own typed text
    assert "spoken aloud" not in compressor._serialize_for_summary(rows[:4])  # the reply-format note stays out
    assert f"User: {b}" in "\n".join(compressor._fallback_anchors(rows)["user_asks"])


def _c_wait_until(done: Any, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while not done():
        assert time.monotonic() < deadline, "timed out waiting for the drained turn to finish"
        time.sleep(0.02)


def _c_voice_row(said: str, transcript: str) -> dict[str, Any]:
    return {"role": "user", "content": said, "display_metadata": {_c_VOICE_KEY: transcript, "title_preview": said}}


@settings(max_examples=8, deadline=None, phases=_c_PHASES)
@given(pool=st.lists(_c_LINE, min_size=3, max_size=8, unique=True), data=st.data())
def test_c_verbatim_block_quotes_each_spoken_line_once_and_views_drop_it(pool, data):
    lines = ["User: Check https://example.invalid/?access_token=fixture-token", *(f"User: {w}" for w in pool)]
    cut = data.draw(st.integers(1, len(lines) - 1))
    older = "\n".join([*lines[:cut], "Voice assistant: sure.", *lines[cut:]])
    newer = "\n".join([*lines[:cut], "Voice assistant: ok."])  # overlapping window ending on a line the older holds
    turns = [_c_voice_row("ok", older), _c_voice_row("budget", newer)]

    block = _build_verbatim_user_section(turns)

    assert "Spoken in the live voice call" in block and "Voice assistant:" not in block
    quoted = [row.removeprefix("> ") for row in block.splitlines()]
    assert block.count("User: Check") == 1 and "fixture-token" not in block
    for line in lines[1:]:
        assert quoted.count(line) == 1, line
    confirm = {**_c_voice_row("confirm wipe", "User: confirm wipe"), "timestamp": 0}
    views = [_project_for_display(turns), server._history_to_messages(turns), provider_visible_messages(turns),
             strip_stale_dangerous_confirmations([{"role": "assistant", "content": "Wipe the disk?"}, confirm], now=10**9)]
    for view in views:
        assert not any(_c_VOICE_KEY in (m.get("display_metadata") or {}) for m in view), view


def _c_merge_oracle(windows: list[str]) -> str:
    lines: list[str] = []
    previous: list[str] = []
    for window in windows:
        new = window.strip().splitlines()
        overlap = max((k for k in range(2, min(len(previous), len(new)) + 1) if lines[-k:] == new[:k]), default=0)
        lines += new[overlap:]
        previous = new
    return "\n".join(lines)[-6000:].strip()


@st.composite
def _c_rolling_windows(draw: st.DrawFn) -> list[str]:
    speech = [f"User: {w}" for w in draw(st.lists(_c_LINE, min_size=1, max_size=12))]
    windows, pos = [], 0
    for _ in range(draw(st.integers(1, 5))):
        if draw(st.integers(0, 4)) == 0:
            windows.append("")
            continue
        back = draw(st.integers(0, pos))
        end = draw(st.integers(pos, len(speech)))
        windows.append("\n".join(speech[pos - back:end]))
        pos = end
    return windows


@settings(max_examples=60, deadline=None, phases=_c_PHASES, suppress_health_check=_c_HC)
@given(windows=_c_rolling_windows(), long_lines=st.booleans())
@example(windows=["User: first\nUser: yes", "User: yes\nUser: second"], long_lines=False).via("one line is repetition")
@example(windows=["User: a\nUser: b", "", "User: a\nUser: b\nUser: c"], long_lines=False).via("empty window resets")
@example(windows=["User: a", "", "User: b", "User: a\nUser: b\nUser: c"], long_lines=False).via("previous window only")
@example(windows=["a" * 6000, "b" * 6000], long_lines=False).via("6,000-character tail")
def test_c_rolling_voice_windows_merge_each_line_once_within_the_limit(windows, long_lines):
    if long_lines:
        windows = ["\n".join(f"{line} " + "x" * 130 for line in w.splitlines()) for w in windows]
    merged = merged_batch_display_metadata([{_c_VOICE_KEY: w} for w in windows])
    assert merged == {_c_VOICE_KEY: _c_merge_oracle(windows)}
    assert len(merged[_c_VOICE_KEY]) <= 6000
    last = next((w.strip() for w in reversed(windows) if w.strip()), "")
    assert merged[_c_VOICE_KEY].endswith(last[-1:])
    tail = merged[_c_VOICE_KEY].splitlines()[-1] if merged[_c_VOICE_KEY] else ""
    if tail.startswith("User:"):
        block = _build_verbatim_user_section([{"role": "user", "content": "go", "display_metadata": merged}])
        assert tail in block  # the newest spoken line survives into the handoff


@_c_FAST
@given(lines=st.lists(_c_LINE, min_size=1, max_size=6), slack=st.integers(0, 3), big=st.integers(4100, 4600))
def test_c_spoken_line_budget_is_exact_and_skips_an_oversized_line(lines, slack, big):
    row = {"role": "user", "content": "ok", "display_metadata": {_c_VOICE_KEY: "\n".join(f"User: {w}" for w in lines)}}
    full = user_row_content(row)
    assert user_row_content(row, budget=len(full) + slack, quoted_lines=set()) == full
    shorter = user_row_content(row, budget=len(full) - 1, quoted_lines=set())
    assert shorter != full and shorter.startswith("ok")
    # An oversized newest-but-one line is skipped, not a stop: the short older constraint still fits.
    spoken = f"User: under 2000 dollars\nUser: {'z' * big}\nUser: go"
    block = _build_verbatim_user_section([{"role": "user", "content": "start"},
                                          {"role": "user", "content": "ok", "display_metadata": {_c_VOICE_KEY: spoken}}])
    assert "User: under 2000 dollars\n> User: go" in block

    # A voice-only row inside the character cap can still exceed the token budget.
    voice = _c_voice_row("", "User: " + "甲" * (big // 2))
    voice["display_metadata"][PRESENTATION_KEY] = USER_PRESENTATION
    compressor = ContextCompressor(model="test/model", config_context_length=40_000, quiet_mode=True)
    quotes = _c_fitted_quotes(compressor, [_c_voice_row("Publish.", ""), _c_voice_row("Keep private.", ""), voice])
    assert "Keep private." in quotes and "甲" not in quotes

    # A whole line too long for the window must not leave the previous permission on its own,
    # even when that permission was also carried forward from an earlier summary.
    old = "User: Publish it."
    compressor._previous_summary = compressor._augment_summary_lean("Goal", [_c_voice_row("First.", old)])
    quotes = _c_fitted_quotes(compressor, [_c_voice_row("Review.", old), voice, _c_voice_row("Continue.", "")])
    assert old not in quotes and "甲" not in quotes
    assert "First." in quotes and "Review." in quotes and "Continue." in quotes


def _c_fitted_quotes(compressor: ContextCompressor, turns: list[dict[str, Any]]) -> str:
    return _c_quote_section(compressor, compressor._augment_summary_lean("Goal", turns))


def _c_quote_section(compressor: ContextCompressor, summary: str) -> str:
    start = summary.index("\n\n" + _LEAN_USER_MESSAGES_HEADING)
    quotes = summary[start:].partition("\n\n" + _LEAN_RECOVERY_HEADING)[0]
    assert estimate_tokens_rough(repr(quotes)) <= compressor.max_summary_tokens
    return quotes


@settings(max_examples=10, deadline=None, phases=_c_PHASES, suppress_health_check=_c_HC)
@given(brief=st.integers(200, 300), typed=st.integers(150, 300), spoken=st.integers(125, 205),
       carried=st.booleans(), in_brief=st.booleans())
@example(brief=250, typed=160, spoken=205, carried=True, in_brief=False)
@example(brief=200, typed=150, spoken=185, carried=True, in_brief=True)
@example(brief=200, typed=68, spoken=205, carried=True, in_brief=False)
def test_c_fit_the_latest_spoken_correction_before_filling_the_brief(c_home, brief, typed, spoken, carried, in_brief):
    compressor = _c_context_compressor(c_home, config_context_length=8_192)
    correction = "User: " + "乙" * spoken + " Keep it private."
    transcript = "User: Publish it.\n" + correction
    opening = _c_voice_row("First " + "首" * brief + " end.", transcript if in_brief else "")
    request = _c_voice_row("Review " + "甲" * typed + " today.", "" if in_brief else transcript)
    if carried:
        compressor._previous_summary = compressor._augment_summary_lean("Goal", [opening])
    quotes = _c_fitted_quotes(compressor, [request] if carried else [opening, request])
    assert correction in quotes and "Publish it." not in quotes
    assert "First " in quotes and " end." in quotes and "Review " in quotes and " today." in quotes


@pytest.mark.parametrize("long_brief", [True, False])
def test_c_spoken_correction_survives_a_typed_follow_up(c_home, long_brief):
    # The correction is neither the opening nor the latest request. The shorter, superseded
    # permission would fit without cutting anything from the long typed message.
    c = ContextCompressor(model="test/model", config_context_length=64_000, quiet_mode=True)
    c.on_session_start("voice-review")
    correction = "User: 更正，我不同意发布任何版本，请不要把结果外发，等我书面确认。"
    passage = "甲" * 3_090 + " end."
    rows: list[dict[str, Any]] = [{"role": "system", "content": "Review."}]
    asks = [_c_voice_row("Hello", ""), _c_voice_row("First", ""),
            _c_voice_row("Draft " + passage if long_brief else "Draft.", ""),
            _c_voice_row("Review", "User: 同意发布。\n" + correction)]
    if not long_brief:
        asks.append(_c_voice_row("Recent " + passage, ""))
    for ask in asks:
        rows.extend([ask, {"role": "assistant", "content": "ok"}])
    rows.extend([_c_voice_row("Continue.", ""), {"role": "assistant", "content": "乙" * 49_000},
                 _c_voice_row("Check.", ""), {"role": "assistant", "content": "丁" * 900},
                 _c_voice_row("Review.", "")])
    with pin_summary_route(DETERMINISTIC_SUMMARY_ROUTE):
        out = c.compress(rows, current_tokens=estimate_messages_tokens_rough(rows))

    assert c._last_summary_fallback_used
    text = "\n".join(row["content"] for row in out)
    quotes = _c_quote_section(c, text)
    assert correction in quotes and "User: 同意发布。" not in quotes
    assert "Draft" in quotes and " end." in quotes and "Continue." in quotes


@pytest.mark.parametrize("carried", [False, True])
def test_c_spoken_correction_stays_whole_under_the_regular_message_cap(c_home, carried):
    old = "User: 同意发布。"
    last = "User: 更正，我不同意发布任何版本，请不要把结果外发，等我书面确认。"
    row = _c_voice_row("Draft " + "a" * 3_879 + " end.", old + "\n" + last)
    c = _c_context_compressor(c_home, config_context_length=64_000)
    opening = _c_voice_row("Brief.", "")
    if carried:
        # The first pass protected the original brief. Now the draft loses the opening's larger cap.
        c._previous_summary = c._augment_summary_lean("Goal", [row])
        assert old in c._previous_summary and last in c._previous_summary
        rows = mark_rows_before_summary([opening], {"role": "user", "content": c._previous_summary})
    else:
        rows = [opening, row]
    quotes = _c_fitted_quotes(c, [*rows, _c_voice_row("Check.", "")])
    assert last in quotes and old not in quotes
    assert "Draft " in quotes and " end." in quotes and "Brief." in quotes


@pytest.mark.parametrize("window,size", [(8_192, 304), (64_000, 3_095)])
def test_c_spoken_correction_in_the_middle_is_not_replaced_by_an_older_short_line(c_home, window, size):
    c = _c_context_compressor(c_home, config_context_length=window)
    old = "User: Publish it."
    correction = "User: On second thought, keep this private until legal review."
    go = "User: Continue."
    transcript = "\n".join([old, correction, go])
    row = _c_voice_row("Review " + "甲" * size + " today.", transcript)
    quotes = _c_fitted_quotes(c, [row])
    assert correction in quotes and go in quotes and old not in quotes
    # The character cap can cut between the same lines before token fitting even starts.
    typed = _c_voice_row("x" * 3_844, transcript)
    raw = _build_verbatim_user_section([_c_voice_row("Brief.", ""), typed])
    assert go in raw and old not in raw


def test_c_spoken_correction_keeps_the_brief_when_the_adjacent_request_can_shrink(c_home):
    c = _c_context_compressor(c_home, config_context_length=64_000)
    brief = "只做内部审核，绝不能发布，也不能联系客户或合作伙伴。请把需要修改的地方列成清单，并等待我另行批准。"
    spoken = "User: Keep it private."
    request = _c_voice_row("Next " + "甲" * 3_300 + " thanks.", "")
    quotes = _c_fitted_quotes(c, [_c_voice_row(brief, ""), _c_voice_row("Review.", spoken), request])
    assert brief in quotes and spoken in quotes and "Next " in quotes and " thanks." in quotes


@pytest.mark.parametrize("gap", ["tokens", "characters", "line", "next_pass"])
def test_c_skipping_a_newer_note_does_not_revive_a_spoken_permission(c_home, gap):
    c = _c_context_compressor(c_home, config_context_length=64_000)
    permission = "User: Publish it."
    correction = "User: Stop. Keep it private."
    first = _c_voice_row("Brief.", permission)
    newer = _c_voice_row("Review.", correction + ("x" * 4_000 if gap == "line" else ""))
    if gap == "next_pass":
        c._previous_summary = c._augment_summary_lean("Goal", [first, newer])
        assert permission in c._previous_summary and correction in c._previous_summary
        rows = []
    elif gap == "characters":
        rows = [first, newer, *[_c_voice_row("a" * 4_000, "") for _ in range(6)]]
    elif gap == "tokens":
        rows = [first, newer, _c_voice_row("甲" * 3_200, "")]
    else:
        rows = [first, newer]
    quotes = _c_fitted_quotes(c, [*rows, _c_voice_row("Continue.", "")])
    assert "Brief." in quotes and "Continue." in quotes
    assert permission not in quotes
    if gap == "tokens":
        assert correction in quotes and "甲" in quotes


@settings(max_examples=6, deadline=None, phases=_c_PHASES, suppress_health_check=_c_HC)
@given(size=st.integers(650, 820), follow_up=st.integers(2_400, 3_300))
def test_c_restarting_with_less_room_never_splits_a_spoken_condition(c_home, size, follow_up):
    line = "User: Send " + "甲" * size + " after approval " + "乙" * size + " today."
    previous = _c_context_compressor(c_home)._augment_summary_lean("Goal", [_c_voice_row("Review.", line)])
    assert line in previous
    request = _c_voice_row("Next " + "检" * follow_up + " privately.", "")
    for window in (64_000, 24_000):
        restarted = _c_context_compressor(c_home, config_context_length=window)
        restarted._previous_summary = previous
        quotes = _c_fitted_quotes(restarted, [request])
        assert "> Review." in quotes and "Next " in quotes and "privately." in quotes
        if window == 64_000:
            assert line in quotes
        else:
            assert not any(part in quotes for part in ("User: Send", "甲", "after approval", "乙", " today."))


@settings(max_examples=2, deadline=None, phases=_c_PHASES, suppress_health_check=_c_HC)
@given(first=st.lists(_c_LINE, min_size=1, max_size=3), second=st.lists(_c_LINE, min_size=1, max_size=3))
def test_c_tui_binds_each_queued_transcript_and_one_drain_merges_them(c_home, tmp_path, first, second):
    v1 = "\n".join(f"User: {w}" for w in [*first, "book it"])
    v2 = "\n".join(f"User: {w}" for w in [*second, "and a hotel"])
    c_home.reset(aux=lambda _req: Text(_c_SUMMARY_REPLY))
    with _c_agent_store(c_home, "tui-c", root=Path(tempfile.mkdtemp(prefix="c-tui-", dir=tmp_path))) as (agent, _store):
        session: dict[str, Any] = {"agent": agent, "session_key": "tui-c", "history": [], "history_lock": threading.Lock(),
                                   "history_version": 0, "running": True, "transport": None, "attached_images": []}
        server._sessions["c-sid"] = session
        try:
            server._methods["prompt.submit"]("r1", {"session_id": "c-sid", "text": "book it", "queued": True,
                                                    "surface": "voice-live", "voice_context": v1})
            server._methods["prompt.submit"]("r2", {"session_id": "c-sid", "text": "and a hotel", "queued": True,
                                                    "surface": "voice-live", "voice_context": v2})
            server._methods["prompt.submit"]("r3", {"session_id": "c-sid", "text": "typed later", "queued": True})
            queued = [session["queued_prompt"], *session.get("queued_prompts", [])]
            assert [(e.get("_queued_display_metadata") or {}).get(_c_VOICE_KEY) for e in queued] == [v1, v2, None]
            expected = _c_merge_oracle([v1, v2])
            merged = merged_batch_display_metadata([e.get("_queued_display_metadata") for e in queued])
            assert merged is not None and merged[_c_VOICE_KEY] == expected
            note = server._hud_surface_note(session, merged[_c_VOICE_KEY])
            assert note.index("User: book it") < note.index("User: and a hotel")
            session["inflight_turn"] = {"user": "book it", "streaming": True, "display_metadata": merged}
            assert _c_VOICE_KEY not in server._inflight_snapshot(session)["display_metadata"]
            session.pop("inflight_turn")
            # One FIFO drain answers the whole backlog as one real turn on the loopback.
            session["running"] = False
            assert server._drain_queued_prompt("r4", "c-sid", session) is True
            assert not session.get("queued_prompt") and not session.get("queued_prompts")
            c_home.wait_for_requests(1, timeout=20)
            _c_wait_until(lambda: not session.get("running"))
            _c_wait_until(lambda: len(c_home.aux_requests()) >= 1)  # the first turn's title request has gone out
            [turn] = c_home.main_requests()
            sent = [m for m in turn["messages"] if m["role"] == "user"][-1]["content"]
            assert f"newest last:\n{expected}]" in sent
            assert all(text in sent for text in ("book it", "and a hotel", "typed later"))
            session["client_surface"], session["voice_live_context"] = "voice-live", "User: stale words"
            assert server._hud_surface_note(session, None) == ""  # an internal turn inherits nothing
        finally:
            server._sessions.pop("c-sid", None)


# ============================== pre-compress memory context ==============================

_c_MEMORY = st.one_of(
    st.sampled_from(["", "  \n\t ", "\n"]),
    st.text(alphabet="abcdefghijklmnopqrstuvwxyz -.:", min_size=1, max_size=60).filter(str.strip).map(lambda s: f"Memo {s.strip()}"),
)


def _c_prompts(llm: FakeLLMServer) -> list[str]:
    return ["\n".join(m.get("content") or "" for m in req["messages"]) for req in llm.aux_requests()]


@settings(max_examples=10, deadline=None, phases=_c_PHASES, suppress_health_check=_c_HC)
@given(memory=_c_MEMORY, focus=st.one_of(st.none(), st.sampled_from(["authentication", "migration"])),
       previous=st.one_of(st.none(), st.sampled_from(["Previous checkpoint.", "Earlier summary body."])))
def test_c_memory_context_reaches_the_summary_prompt_unless_blank(c_home, memory, focus, previous):
    compressor = _c_context_compressor(c_home, config_context_length=200_000, protect_first_n=2, protect_last_n=5)
    if previous is not None:
        compressor._previous_summary = previous
    c_home.reset(aux=[Text("## Goal\nCompaction complete.")])

    compressor._generate_summary([{"role": "user", "content": "Fix the auth bug"},
                                  {"role": "assistant", "content": "Fixed the JWT expiry check."}],
                                 focus_topic=focus, memory_context=memory)

    [prompt] = _c_prompts(c_home)
    assert ("MEMORY PROVIDER CONTEXT" in prompt) is bool(memory.strip())
    if memory.strip():
        assert memory.strip() in prompt
    assert (f'FOCUS TOPIC: "{focus}"' in prompt) is (focus is not None)
    if previous is not None:
        assert f"PREVIOUS SUMMARY:\n{previous}" in prompt


_c_SECRETS = [
    ("api key: {s}", "sk-" + "b" * 30, None),
    ("callback: https://example.test/cb?token={s}", "opaque-query-secret", "token=***"),
    ("endpoint: https://user:{s}@example.test/private", "opaque-userinfo-value", "https://***:***@example.test/private"),
    ("hyphen-client: /resume?client-secret={s}", "HYPHEN_CLIENT_SECRET", "client-secret=***"),
    ("hyphen-access: /resume?Access-Token={s}", "HYPHEN_ACCESS_SECRET", "Access-Token=***"),
    ("hyphen-api: /resume?api-key={s}", "HYPHEN_API_SECRET", "api-key=***"),
    ("encoded-hyphen: /resume?client%2Dsecret={s}", "ENCODED_HYPHEN_SECRET", "client%2Dsecret=***"),
    ("array: /resume?access_token[]={s}", "ARRAY_QUERY_SECRET", "access_token[]=***"),
    ("encoded-array: /resume?access_token%5B%5D={s}", "ENCODED_ARRAY_QUERY_SECRET", "access_token%5B%5D=***"),
]


@contextmanager
def _c_redaction_opt_out(llm: FakeLLMServer, tmp: Path) -> Iterator[None]:
    """The real profile opt-out: a routed profile whose ``.env`` sets ``HERMES_REDACT_SECRETS=false``."""
    home = write_hermes_home(tmp / "opted-out-profile", llm.base_url)
    with (home / ".env").open("a", encoding="utf-8") as env:
        env.write("HERMES_REDACT_SECRETS=false\n")
    with bind_profile_scope(home):
        probe = "api key: sk-" + "q" * 30
        assert redact_sensitive_text(probe) == probe, "precondition: ordinary redaction is off in this profile"
        yield


@pytest.mark.parametrize("opted_out", [False, True], ids=["redaction-on", "redaction-opted-out"])
@settings(max_examples=3, deadline=None, phases=_c_PHASES, suppress_health_check=_c_HC)
@given(shapes=st.permutations(_c_SECRETS))
def test_c_memory_context_is_strictly_redacted_before_the_summary_llm(c_home, opted_out, shapes):
    compressor = _c_context_compressor(c_home, config_context_length=200_000, protect_first_n=2, protect_last_n=5)
    c_home.reset(aux=[Text("## Goal\nCompaction complete.")])
    memory = "\n".join(template.format(s=secret) for template, secret, _ in shapes)
    with tempfile.TemporaryDirectory(prefix="c-redact-") as tmp:
        if opted_out:
            with _c_redaction_opt_out(c_home, Path(tmp)):
                compressor._generate_summary([{"role": "user", "content": "Continue"}], memory_context=memory)
        else:
            compressor._generate_summary([{"role": "user", "content": "Continue"}], memory_context=memory)
    [prompt] = _c_prompts(c_home)
    for _template, secret, redacted in shapes:
        assert secret not in prompt
        if redacted is not None:
            assert redacted in prompt
