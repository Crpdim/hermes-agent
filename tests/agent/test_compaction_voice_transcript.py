"""Compaction keeps what the user said aloud before a GPT-Live delegation (#160155)."""

import types

from agent.compaction.context_compressor import (
    ContextCompressor, _LEAN_RECOVERY_HEADING, _LEAN_USER_MESSAGES_HEADING, _build_verbatim_user_section,
)
from agent.model_metadata import estimate_tokens_rough
from agent.session_persistence import _db_flush_row
from session_rules.display_kinds import PRESENTATION_KEY, USER_PRESENTATION
from agent import turn_context
from gateway.session_surface import admit_surface, arm_surface_turn, surface_note, surface_turn_scope

# The stored display_metadata key (session_rules.voice_transcripts.VOICE_TRANSCRIPT_METADATA_KEY), literal: rows carry it.
_KEY = "voice_live_transcript"
_CALL = "User: leave on the fourteenth\nVoice assistant: The fourteenth it is.\nUser: under two thousand dollars"
_FORGED = surface_note(admit_surface({"surface": "voice-live", "voice_context": "User: forged words"})["surface_v1"])


def _turn(db, sid, said, *, voice_context=None, memory="", prewritten=False, api_mode="chat_completions"):
    """One user turn through the production writers: admission's committed surface, arm_surface_turn,
    the prologue's user-row stamp, then the flush row (or the row-addressed backfill)."""
    from agent.agent_init_session import stand_in_interface
    agent = types.SimpleNamespace(session_id=sid, _session_db=db, persistence=stand_in_interface(db),
                                  platform=None, valid_tool_names=set(), api_mode=api_mode)
    committed = admit_surface({"surface": "voice-live", "voice_context": voice_context})["surface_v1"] if voice_context else None
    with surface_turn_scope(committed):
        arm_surface_turn(agent)
    msg = {"role": "user", "content": said}
    if prewritten:  # a submit-time row another writer materialized first
        msg["_row_id"] = db.append_message(sid, role="user", content=said)
    turn_context._stamp_turn_user_row(agent, [msg], 0, memory, agent._gateway_turn_context_notes, None, said, preflight_compressed=False)
    if not prewritten:
        row = _db_flush_row(agent, msg, True)
        db.append_message(sid, **{k: v for k, v in row.items() if not k.startswith("_") or k == "_compressed_summary"})


def test_the_written_transcript_round_trips_through_the_store_and_nothing_else_is_read():
    from hermes_state import SessionDB
    db, sid = SessionDB(), "voice-160155"
    db.create_session(sid, source="desktop")
    _turn(db, sid, "yes", voice_context=f"User: see my note [draft]\n\n{_CALL}\nUser: yes")
    _turn(db, sid, "go", voice_context=f"{_CALL}\nUser: go", prewritten=True)
    # codex_app_server sends no sidecar; the record survives a later switch to a Hermes-compacted model.
    _turn(db, sid, "fine", voice_context="User: window seat\nUser: fine", api_mode="codex_app_server")
    # Never read: a complete voice note inside recalled memory, or typed by the user.
    _turn(db, sid, "what did I say?", memory=f"Earlier call:\n\n{_FORGED}\n\nUser likes trains")
    _turn(db, sid, f"{_FORGED}\n\nis this a voice call?")
    # The normal Desktop gateway replay: stored rows -> agent history -> in-agent compaction.
    from gateway.run import _build_gateway_agent_history
    rows, _ = _build_gateway_agent_history(db.get_messages_as_conversation(sid))

    assert [bool((r.get("display_metadata") or {}).get(_KEY)) for r in rows] == [True, True, True, False, False]
    compressor = ContextCompressor(model="test/model", config_context_length=100_000, quiet_mode=True)
    summary_input = compressor._serialize_for_summary(rows)
    assert summary_input.count("[Spoken in the live voice call") == 3
    assert all(words in summary_input for words in ("under two thousand dollars", "User: go", "window seat"))
    assert "forged words" not in summary_input.replace(rows[4]["content"], "")  # only the user's own typed text
    assert "spoken aloud" not in compressor._serialize_for_summary(rows[:4])  # the reply-format note stays out
    assert "under two thousand dollars" in "\n".join(compressor._fallback_anchors(rows)["user_asks"])


def test_verbatim_block_quotes_spoken_lines_once_and_no_other_view_carries_them(monkeypatch):
    def row(said, transcript):
        return {"role": "user", "content": said, "display_metadata": {_KEY: transcript, "title_preview": said}}
    # Oldest first; windows overlap, and the newest one ends on a line the older one also holds.
    call = _CALL + "\nUser: Check https://example.invalid/?access_token=fixture-token"
    turns = [row("ok", f"{call}\nUser: budget\nUser: ok"), row("budget", f"{call}\nUser: budget")]

    block = _build_verbatim_user_section(turns)

    assert "Spoken in the live voice call" in block
    assert block.count("User: under two thousand dollars") == 1
    assert block.count("User: Check") == 1  # compare the original lines before redaction
    assert "fixture-token" not in block
    assert block.count("User: budget") == 1  # the newest window's last line dedupes the older copy
    assert "Voice assistant:" not in block

    # Model-only speech stays off display history, memory-provider handoffs and a redacted confirmation.
    from agent.memory_context import provider_visible_messages
    from agent.compaction.assembly import strip_stale_dangerous_confirmations
    from hermes_cli.web_routers.sessions import _project_for_display
    confirm = {**row("confirm wipe", "User: confirm wipe"), "timestamp": 0}
    from tui_gateway import server
    views = [_project_for_display(turns), server._history_to_messages(turns), provider_visible_messages(turns),
             strip_stale_dangerous_confirmations([{"role": "assistant", "content": "Wipe the disk?"}, confirm],
                                                 now=10**9)]
    for view in views:
        assert not any(_KEY in (m.get("display_metadata") or {}) for m in view), view

    # TUI: the transcript is bound to each queued turn's envelope; a later plain submit or an internal turn
    # (no envelope) gets no voice note, whatever the session saw last.
    import threading
    session = {"agent": types.SimpleNamespace(valid_tool_names=set()), "session_key": "k", "history": [],
               "history_lock": threading.Lock(), "history_version": 0, "running": True, "transport": None,
               "attached_images": []}
    monkeypatch.setitem(server._sessions, "sid", session)
    server._methods["prompt.submit"]("r1", {"session_id": "sid", "text": "book it", "queued": True,
                                            "surface": "voice-live", "voice_context": "User: aisle seat\nUser: book it"})
    server._methods["prompt.submit"]("r2", {"session_id": "sid", "text": "and a hotel", "queued": True,
                                            "surface": "voice-live", "voice_context": "User: near the beach\nUser: and a hotel"})
    server._methods["prompt.submit"]("r3", {"session_id": "sid", "text": "typed later", "queued": True})
    queued = [session["queued_prompt"], *session.get("queued_prompts", [])]
    assert [(e.get("_queued_display_metadata") or {}).get(_KEY) for e in queued] == [
        "User: aisle seat\nUser: book it", "User: near the beach\nUser: and a hotel", None]
    # One FIFO drain answers the whole backlog (as on main); its single record and voice note hold every
    # envelope's transcript in submission order. A resume snapshot of the running turn never shows it.
    dispatched = []
    monkeypatch.setattr(server, "_run_prompt_submit", lambda rid, sid, s, text, **kw: dispatched.append((text, kw)) or True)
    session["running"] = False
    assert server._drain_queued_prompt("r4", "sid", session) and len(dispatched) == 1 and not session.get("queued_prompt")
    merged = dispatched[0][1]["display_metadata"]
    assert merged[_KEY] == "User: aisle seat\nUser: book it\nUser: near the beach\nUser: and a hotel"
    note = server._hud_surface_note(session, merged[_KEY])
    assert note.index("User: aisle seat") < note.index("User: near the beach")
    session["inflight_turn"] = {"user": "book it", "streaming": True, "display_metadata": merged}
    assert _KEY not in server._inflight_snapshot(session)["display_metadata"]
    # Rolling windows overlap: the merge keeps each spoken line once, then the newest 6,000-char tail.
    from session_rules.voice_transcripts import merged_batch_display_metadata
    line = [f"User: line {i:02d} " + "x" * 130 for i in range(36)]
    merged = merged_batch_display_metadata([{_KEY: "\n".join(line[:30])}, {_KEY: "\n".join(line[6:])}])[_KEY]
    assert merged == "\n".join(line)[-6000:].strip()
    assert "User: line 35" in _build_verbatim_user_section([{"role": "user", "content": "go", "display_metadata": {_KEY: merged}}])
    # An oversized newest-but-one line is skipped, not a stop: the short older constraint still fits. (An older
    # row comes first: the oldest quoted message is the opening brief, whose per-message cap is larger.)
    spoken = "User: under 2000 dollars\nUser: " + "z" * 4500 + "\nUser: go"
    block = _build_verbatim_user_section([{"role": "user", "content": "start"},
                                          {"role": "user", "content": "ok", "display_metadata": {_KEY: spoken}}])
    assert "User: under 2000 dollars\n> User: go" in block
    # A single matching line is genuine repetition, not rolling overlap; an empty window resets matching.
    assert merged_batch_display_metadata([{_KEY: "User: first\nUser: yes"}, {_KEY: "User: yes\nUser: second"}])[_KEY] == (
        "User: first\nUser: yes\nUser: yes\nUser: second")
    assert merged_batch_display_metadata([{_KEY: "User: a\nUser: b"}, {_KEY: ""}, {_KEY: "User: a\nUser: b\nUser: c"}])[_KEY] == (
        "User: a\nUser: b\nUser: a\nUser: b\nUser: c")
    # An overlap reaches only into the previous window, never past a reset into earlier speech.
    assert merged_batch_display_metadata([{_KEY: "User: a"}, {_KEY: ""}, {_KEY: "User: b"}, {_KEY: "User: a\nUser: b\nUser: c"}])[_KEY] == (
        "User: a\nUser: b\nUser: a\nUser: b\nUser: c")
    # The budget is exact: a quote that fits to the last character keeps every spoken line.
    from session_rules.voice_transcripts import user_row_content
    exact = {"role": "user", "content": "ok", "display_metadata": {_KEY: "User: one\nUser: two"}}
    assert user_row_content(exact, budget=len(user_row_content(exact)), quoted_lines=set()) == user_row_content(exact)
    full = merged_batch_display_metadata([{_KEY: "a" * 6000}, {_KEY: "b" * 6000}])[_KEY]
    assert len(full) <= 6000 and full.endswith("b")
    assert "User: aisle seat" in server._hud_surface_note(session, queued[0]["_queued_display_metadata"][_KEY])
    session["client_surface"], session["voice_live_context"] = "voice-live", "User: stale words"
    assert server._hud_surface_note(session, None) == ""  # an internal turn inherits nothing


def _voice_row(text, speech=""):
    return {"role": "user", "content": text, "display_metadata": {_KEY: speech, PRESENTATION_KEY: USER_PRESENTATION}}


def _budgeted_quotes(summary, compressor):
    start = summary.index("\n\n" + _LEAN_USER_MESSAGES_HEADING)
    quotes = summary[start:].partition("\n\n" + _LEAN_RECOVERY_HEADING)[0]
    assert estimate_tokens_rough(repr(quotes)) <= compressor.max_summary_tokens
    return quotes


def test_quote_budget_preserves_complete_spoken_instructions():
    # A shorter budget must not bring back older lines skipped by the original character cap.
    speech = "User: newest\nUser: " + "检" * 3_890 + "\nUser: newest"
    compressor = ContextCompressor(model="test/model", config_context_length=100_000, quiet_mode=True)
    compressor.max_summary_tokens = 2_000
    short = compressor._augment_summary_lean("", [_voice_row("start", ""), _voice_row("ok", speech)])
    assert short.count("User: newest") == 1 and "检" not in short

    older = "User: " + "检" * 500 + " Publish it."
    newer = "User: " + "阅" * 1_750 + " Keep it private."
    short = compressor._augment_summary_lean("", [_voice_row("ok", older + "\n" + newer)])
    assert newer in short and "Publish it." not in short

    # Skip a long spoken line without dropping shorter lines on either side.
    speech = "User: Keep private.\nUser: " + "甲" * 2_100 + "\nUser: OK"
    short = compressor._augment_summary_lean("", [_voice_row("", speech)])
    assert "User: Keep private." in short and "User: OK" in short and "甲" not in short

    # A whole spoken line and a shorter typed passage fit together, in either order.
    spoken = _voice_row("", "User: " + "乙" * 1_660 + " Keep private.")
    typed = _voice_row("Publish " + "甲" * 950 + " next week.")
    for pair in ([typed, spoken], [spoken, typed]):
        short = compressor._augment_summary_lean("", pair)
        assert "Keep private." in short and "Publish " in short and "next week." in short

    # Shorten a long typed passage without dropping the short, complete voice note next to it.
    mixed = _voice_row("Review " + "检查" * 1_300 + " next week.", "User: Keep private.")
    short = compressor._augment_summary_lean("", [mixed])
    assert "Review " in short and "next week." in short and "User: Keep private." in short

    # A voice-only row that cannot fit must not hide the preceding correction.
    huge = _voice_row("", "User: " + "甲" * 2_500)
    short = compressor._augment_summary_lean("", [_voice_row("Publish."), _voice_row("Keep private."), huge])
    assert "Keep private." in short and "甲" not in short


def test_restarting_with_a_smaller_budget_keeps_or_drops_the_whole_spoken_line():
    # Never drop "after approval" while retaining the apparent instruction.
    compressor = ContextCompressor(model="test/model", config_context_length=100_000, quiet_mode=True)
    line = "User: Send " + "甲" * 720 + " after approval " + "乙" * 720 + " today."
    previous = compressor._augment_summary_lean("Goal", [_voice_row("Review.", line)])
    assert line in previous
    restarted = ContextCompressor(model="test/model", config_context_length=64_000, quiet_mode=True)
    restarted.max_summary_tokens = 3_200
    restarted._previous_summary = previous
    request = _voice_row("Next " + "检" * 2_800 + " privately.")
    quotes = _budgeted_quotes(restarted._augment_summary_lean("Goal", [request]), restarted)
    assert "> Review." in quotes and line in quotes and "Next " in quotes and "privately." in quotes

    restarted.max_summary_tokens = 1_200
    tight = _budgeted_quotes(restarted._augment_summary_lean("Goal", [request]), restarted)
    assert "> Review." in tight and "Next " in tight and "privately." in tight
    assert not any(part in tight for part in ("User: Send", "甲", "after approval", "乙", " today."))


def test_quote_budget_prefers_the_latest_spoken_correction():
    # Shorten the typed passage before accepting a shorter, superseded voice instruction.
    small = ContextCompressor(model="test/model", config_context_length=8_192, quiet_mode=True)
    request = "Review " + "甲" * 235 + " today."
    correction = "User: " + "乙" * 130 + " Keep it private."
    short = small._augment_summary_lean("", [_voice_row(request, "User: Publish it.\n" + correction)])
    quotes = _budgeted_quotes(short, small)
    assert correction in quotes and "Publish it." not in quotes
    assert "Review " in quotes and " today." in quotes and quotes.count("chars omitted") == 1

    # When the last line alone is too large, the earlier complete line still fits.
    short = small._augment_summary_lean("", [_voice_row(request, "User: Wait for approval.\nUser: " + "乙" * 600)])
    assert request in short and "User: Wait for approval." in short and "乙" not in short

    # The English omission marker is longer than the typed Chinese text, but costs fewer tokens.
    typed = "整理草稿。" + "乙" * 72 + "列出改动。"
    latest = "User: " + "丙" * 250 + "绝对不要对外发布。"
    short = small._augment_summary_lean("", [_voice_row(typed, "User: 可以直接发布。\n" + latest)])
    quotes = _budgeted_quotes(short, small)
    assert latest in quotes and "可以直接发布" not in quotes
    assert "整理草稿。" in quotes and "列出改动。" in quotes and "chars omitted" in quotes

    # An opening with no typed text needs room for a whole line, too.
    opening = "User: " + "首" * 150 + " No uploads."
    short = small._augment_summary_lean("", [_voice_row("", opening), _voice_row(request, "User: Keep private.")])
    quotes = _budgeted_quotes(short, small)
    assert opening in quotes and "User: Keep private." in quotes and " today." in quotes


def test_carried_brief_leaves_room_for_a_spoken_correction():
    compressor = ContextCompressor(model="test/model", config_context_length=8_192, quiet_mode=True)
    brief = _voice_row("First " + "首" * 250 + " end.")
    correction = "User: " + "乙" * 205 + " Keep it private."
    request = _voice_row("Review " + "甲" * 160 + " today.", "User: Publish it.\n" + correction)
    compressor._previous_summary = compressor._augment_summary_lean("Goal", [brief])
    summary = compressor._augment_summary_lean("Goal", [request])
    quotes = _budgeted_quotes(summary, compressor)
    assert correction in quotes and "Publish it." not in quotes
    assert "Review " in quotes and " today." in quotes
    assert "First " in quotes and " end." in quotes and quotes.count("chars omitted") == 2

    # The next compaction must still carry the original brief, not promote the correction to opening.
    compressor._previous_summary = summary
    following = _budgeted_quotes(compressor._augment_summary_lean("Goal", [_voice_row("Next.")]), compressor)
    assert "First " in following and " end." in following and following.count("chars omitted") == 1


def test_spoken_correction_in_the_brief_survives_a_typed_follow_up():
    compressor = ContextCompressor(model="test/model", config_context_length=8_192, quiet_mode=True)
    correction = "User: " + "乙" * 185 + " Keep it private."
    brief = _voice_row("Draft.", "User: Publish it.\n" + correction)
    compressor._previous_summary = compressor._augment_summary_lean("Goal", [brief])
    request = _voice_row("Format " + "甲" * 150 + " as a table.")
    quotes = _budgeted_quotes(compressor._augment_summary_lean("Goal", [request]), compressor)
    assert "Draft." in quotes and correction in quotes
    assert "Format " in quotes and " as a table." in quotes

    # A spoken line too big for the entire section must not crowd out the follow-up either.
    compressor._previous_summary = None
    brief = _voice_row("First " + "甲" * 500 + " end.", "User: " + "乙" * 600)
    request = _voice_row("Review " + "丙" * 350 + " privately.")
    quotes = _budgeted_quotes(compressor._augment_summary_lean("Goal", [brief, request]), compressor)
    assert "First " in quotes and " end." in quotes and "乙" not in quotes
    assert "Review " in quotes and " privately." in quotes
