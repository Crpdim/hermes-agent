"""Lean compaction makes EXACTLY ONE auxiliary LLM request per attempt.

Contract (#96603 — the per-chunk digest loop made up to 28 extra aux calls
and pushed compactions to 7-11 minutes on slow aux routes):

(a) exactly one ``call_llm`` per compaction attempt in lean mode;
(b) the single response's detailed-session-log section lands in the summary;
(c) an oversized region is EVEN-SAMPLED into the one request's input (with
    explicit elision markers), never split into extra requests;
(d) the LLM-free anchor index and the session_search recovery footer are
    still appended.
"""

from unittest.mock import patch, MagicMock

import pytest

from agent.compaction.assembly import mark_rows_before_summary
from agent.compaction.context_compressor import (
    ContextCompressor,
    _LEAN_ANCHOR_HEADING,
    _build_anchor_index,
    _LEAN_RECOVERY_HEADING,
    _LEAN_SESSION_LOG_HEADING,
    _LEAN_USER_MESSAGES_HEADING,
)
from agent.compaction.stubs import elide, elide_middle
from agent.model_metadata import estimate_messages_tokens_rough, estimate_tokens_rough


def _mk_compressor(**overrides):
    kwargs = dict(
        model="test/model",
        threshold_percent=0.85,
        protect_first_n=2,
        protect_last_n=2,
        quiet_mode=True,
        tail_mode="lean",
    )
    kwargs.update(overrides)
    with patch(
        "agent.compaction.context_compressor.get_model_context_length", return_value=100_000
    ):
        c = ContextCompressor(**kwargs)
        _ = c.context_length
    c._session_id = "sess-lean-1call"
    return c


@pytest.mark.parametrize("previous", [None, "Earlier summary"])
@pytest.mark.parametrize("lean", [True, False])
@pytest.mark.parametrize("size", [500, 60_000])
def test_session_log_shares_the_summary_target(previous, lean, size):
    c = _mk_compressor(tail_mode="lean" if lean else "legacy")
    c._previous_summary = previous
    turns = [{"role": "user", "content": "Keep issue #12345. " * size}]
    budget = c._compute_summary_budget(turns)
    prompt = c._build_summary_prompt("turns", budget, None, "", True)[0]["content"]
    assert f"Target ~{budget} tokens" in prompt
    assert (_LEAN_SESSION_LOG_HEADING in prompt) is lean
    if lean:
        assert f"up to ~{budget // 3} tokens" in prompt


def _llm_response(text):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message = MagicMock()
    resp.choices[0].message.content = text
    return resp


def _big_region(n_rounds=60, tool_chars=6_000):
    """Synthetic compacted region: user + assistant/tool rounds, ~360K chars."""
    turns = [
        {"role": "user", "content": "Please fix PR #12345 in agent/foo.py"},
    ]
    for i in range(n_rounds):
        turns.append({
            "role": "assistant",
            "content": f"Working on step {i}: editing agent/foo.py line {i}",
        })
        turns.append({
            "role": "tool",
            "tool_call_id": f"tc{i}",
            "tool_name": "terminal",
            "content": f"round {i} output: " + ("x" * tool_chars),
        })
    return turns


SUMMARY_BODY = (
    "## Historical Task Snapshot\nUser asked: 'Please fix PR #12345 in agent/foo.py'\n\n"
    "## Goal\nFix the bug.\n\n"
    "## Completed Actions\n1. EDIT agent/foo.py — done [tool: patch]\n\n"
    f"{_LEAN_SESSION_LOG_HEADING}\n- Edited agent/foo.py; PR #12345; ran pytest.\n"
)


def test_branch_and_error_scanners_match_their_patterns():
    """The ``str.find`` scanners yield exactly ``finditer``'s matches: boundaries, overlaps, cut tails."""
    import random

    from agent.compaction.anchors import _BRANCH, _ERROR, _branch_matches, _error_matches
    parts = ["fix/", "feat/", "ent/", "agent/", "docs", "/", "abc", "x" * 59, "Error", "ValueError", "aError",
             "Exception", "TracebackError", "ENOSPC", "SIGKILL", "_", "9", "é", "ß", " — ", " ", "\n", ":", "y" * 88]
    rnd = random.Random(11)
    for _ in range(4000):
        text = "".join(rnd.choice(parts) for _ in range(rnd.randint(0, 14)))
        for pattern, scan in ((_BRANCH, _branch_matches), (_ERROR, _error_matches)):
            assert [m.span() for m in scan(text)] == [m.span() for m in pattern.finditer(text)], repr(text)


def test_file_anchors_skip_long_nonmatches_without_losing_paths():
    # Repeated word boundaries used to make a failed search restart at every slash.
    text = 'ab/' * 8192 + 'miss.txt 路径/a.py ../lib/b.ts 路径/a.py x/a.md/y.rs'
    result = _build_anchor_index([{'role': 'assistant', 'content': text}])
    assert 'files: 路径/a.py(x2), x/a.md/y.rs, lib/b.ts' in result


class TestLeanSingleAuxiliaryCall:
    def test_exactly_one_call_llm_per_lean_attempt(self):
        c = _mk_compressor()
        turns = _big_region()
        with patch(
            "agent.compaction.context_compressor.call_llm",
            return_value=_llm_response(SUMMARY_BODY),
        ) as main_call, patch(
            "agent.auxiliary_client.call_llm",
            return_value=_llm_response(SUMMARY_BODY),
        ) as aux_call:
            summary = c._generate_summary(turns)
        assert summary is not None
        # THE contract: one auxiliary request per compaction attempt, total.
        assert main_call.call_count + aux_call.call_count == 1


    def test_anchor_index_and_recovery_footer_present(self):
        c = _mk_compressor()
        turns = _big_region(n_rounds=5)
        with patch(
            "agent.compaction.context_compressor.call_llm",
            return_value=_llm_response(SUMMARY_BODY),
        ):
            summary = c._generate_summary(turns)
        assert _LEAN_ANCHOR_HEADING in summary
        assert _LEAN_RECOVERY_HEADING in summary
        assert "session_search" in summary

    @pytest.mark.parametrize("fallback", [False, True])
    @pytest.mark.parametrize("lines, has_search, current", [
        pytest.param(240, True, "Current task\n" + "续" * 20_000, id="long-restatement"),
        pytest.param(1_100, False, "OK", id="repeated-ok"),
    ])
    def test_lean_quotes_fit_after_rendering_and_keep_the_latest_correction(self, fallback, lines, has_search, current):
        c = _mk_compressor()
        c.available_tool_names = frozenset({"session_search"} if has_search else {"terminal"})
        turns = [{"role": "user", "content": f"step {i}\n" + "检查\n" * 240} for i in range(8)]
        turns.append({"role": "user", "content": "Final review\n" + "检查\n" * lines + "不要发布。"})
        turns.append({"role": "user", "content": "OK"})
        turns.append({"role": "user", "content": current})
        c._restated_inflight_row = turns[-1]
        budget = c.max_summary_tokens
        with patch("agent.compaction.context_compressor.call_llm", return_value=_llm_response(SUMMARY_BODY)) as llm:
            summary = c._build_static_fallback_summary(turns) if fallback else c._generate_summary(turns)
        assert llm.call_count == (0 if fallback else 1)
        start = summary.index("\n\n" + _LEAN_USER_MESSAGES_HEADING)
        quotes, _, footer = summary[start:].partition("\n\n" + _LEAN_RECOVERY_HEADING)
        assert estimate_tokens_rough(repr(quotes)) <= budget
        assert quotes.count("> OK") == 1
        assert quotes.index("> OK") < quotes.index("> Final review") < quotes.index("> 不要发布。")
        assert quotes.index("> 不要发布。") < quotes.index("> step 0")
        if current == "OK":
            assert "chars omitted" in quotes
        else:
            assert "> Current task" not in quotes
            assert "> step 5" in quotes
        assert f"The {len(turns) - 1} compacted message(s)" in footer
        assert ("session_search" in footer) == has_search

    @pytest.mark.parametrize("window, size", [(8_192, 1_000), (16_384, 200), (160_000, 11_800)])
    def test_quotes_fit_the_window_even_when_the_brief_is_carried(self, window, size):
        c = _mk_compressor()
        c.update_model("test/model", window)
        brief = "Private ⟪A⟫ " + "甲" * size + " No uploads."
        c._previous_summary = c._augment_summary_lean("Goal", [{"role": "user", "content": brief}])
        current = "Review " + "乙" * 2_900 + " Read only."
        summary = c._augment_summary_lean("Goal", [{"role": "user", "content": current}])
        section = summary[summary.index("\n\n" + _LEAN_USER_MESSAGES_HEADING):]
        quoted = section.partition("\n\n" + _LEAN_RECOVERY_HEADING)[0]
        assert estimate_tokens_rough(repr(quoted)) <= min(window // 20, 6_000)
        assert "Private ⟪A⟫" in quoted and "No uploads." in quoted
        assert "Review " in quoted and "Read only." in quoted
        assert "later changes recorded above take precedence" in quoted

    def test_a_marker_in_pasted_text_does_not_restore_a_suffix_past_the_character_limit(self):
        pasted = elide_middle("甲" * 5_000 + "OUTSIDE", 4_005, 7)
        summary = _mk_compressor()._augment_summary_lean("Goal", [
            {"role": "user", "content": "Start."}, {"role": "user", "content": pasted},
        ])
        assert "甲" in summary and "OUTSIDE" not in summary

        # The pasted marker itself may fit inside the character limit. A second cut
        # for the context window can still keep the prefix before that marker.
        text = "Review this. " + elide_middle("X" * 150, 10, 10) + "甲" * 12_500 + "OUTSIDE"
        c = _mk_compressor()
        c.max_summary_tokens = 409
        summary = c._augment_summary_lean("Goal", [{"role": "user", "content": text}])
        assert "Review this." in summary and "OUTSIDE" not in summary
        assert summary.count("chars omitted") == 1

    def test_saved_brief_can_shrink_after_redaction_changed_the_visible_length(self):
        # Earlier versions added a character marker before shortening sensitive values.
        text = "Keep ⟪draft⟫ private. " + "甲" * 14_000
        saved = elide(text, 12_000).replace("甲" * 10, "masked", 1)
        c = _mk_compressor()
        c._previous_summary = "Goal\n\n" + _LEAN_USER_MESSAGES_HEADING + "\n> " + saved
        summary = c._augment_summary_lean("Goal", [{"role": "user", "content": "Check."}])
        assert "Keep ⟪draft⟫ private. masked" in summary
        assert summary.count("chars omitted") == 1
        assert f"of {len(text) - 4:,} chars omitted" in summary

    def test_quote_budget_counts_apostrophes_escaped_inside_the_summary(self):
        c = _mk_compressor()
        c.available_tool_names = frozenset({"terminal"})
        c.max_summary_tokens = 2_000
        values = ", ".join(["'NY'", "'CA'", "'SF'"] * 200)
        turns = [{"role": "user", "content": f"{name} = [{values}]"} for name in ("previous", "current")]

        # The double quotes in the model's reply make repr escape every apostrophe in the pasted code.
        summary = c._augment_summary_lean('Check the "region" field.', turns)
        summary, _, _ = summary.partition("\n\n" + _LEAN_RECOVERY_HEADING)
        before, _, quotes = summary.partition("\n\n" + _LEAN_USER_MESSAGES_HEADING)
        assert turns[-1]["content"] in quotes

        def preflight(text):
            return estimate_messages_tokens_rough([{"role": "user", "content": text}])

        assert preflight(summary) - preflight(before) <= c.max_summary_tokens

    @pytest.mark.parametrize("fallback", [False, True])
    def test_shrinking_a_carried_brief_keeps_both_ends_and_one_accurate_marker(self, fallback):
        brief = "Private. " + "甲" * 11_800 + " End of brief."
        current = "Review only. " + "乙" * 2_800 + " Do not publish."
        first = _mk_compressor(config_context_length=81_920)
        first.max_summary_tokens = 4_096
        previous = first._augment_summary_lean("Goal", [{"role": "user", "content": brief}])
        assert "chars omitted" in previous

        c = _mk_compressor(config_context_length=64_000)
        c.max_summary_tokens = 3_200
        c._previous_summary = previous
        turns = [{"role": "user", "content": current}]
        with patch("agent.compaction.context_compressor.call_llm", return_value=_llm_response(SUMMARY_BODY)):
            summary = c._build_static_fallback_summary(turns) if fallback else c._generate_summary(turns)
        section = summary[summary.index("\n\n" + _LEAN_USER_MESSAGES_HEADING):]
        quotes = section[:section.index("\n\n" + _LEAN_RECOVERY_HEADING)]
        assert estimate_tokens_rough(repr(quotes)) <= 3_200
        assert quotes.index("Review only.") < quotes.index("Do not publish.") < quotes.index("Private.")
        assert "End of brief." in quotes
        omitted = brief.count("甲") - quotes.count("甲")
        assert f"{omitted:,} of {len(brief):,} chars omitted" in quotes
        assert quotes.count("chars omitted") == 2

    def test_a_brief_returning_to_the_regular_character_cap_keeps_one_omission_count(self):
        brief = "Opening " + "审" * 11_800 + " End of brief."
        first = _mk_compressor()
        first.max_summary_tokens = 4_096
        previous = first._augment_summary_lean("Goal", [{"role": "user", "content": brief}])

        # An older, previously protected row becomes the opening. The former
        # brief fits the token budget, but now has a character limit of 4,000.
        older = mark_rows_before_summary([{"role": "user", "content": "Original brief."}],
                                          {"role": "user", "content": previous})
        c = _mk_compressor()
        c._previous_summary = previous
        out = c._augment_summary_lean("Goal", older + [{"role": "user", "content": "Current."}])
        assert out.index("> Current.") < out.index("> Opening ") < out.index("> Original brief.")
        assert "End of brief." in out
        assert out.count("chars omitted") == 1
        assert f"{brief.count('审') - out.count('审'):,} of {len(brief):,} chars omitted" in out

    def test_a_request_just_over_budget_keeps_more_than_half_its_text(self):
        c = _mk_compressor()
        c.available_tool_names = frozenset({"terminal"})
        c.max_summary_tokens = 2_000
        request = "甲" * 800 + "不要外发。" + "乙" * 1_200 + "只需检查。"
        turns = [{"role": "user", "content": request}]

        summary = c._augment_summary_lean("", turns)
        quotes, _, _ = summary.partition("\n\n" + _LEAN_RECOVERY_HEADING)

        assert "不要外发。" in quotes and "只需检查。" in quotes
        assert "chars omitted" in quotes
        assert estimate_tokens_rough(repr(quotes)) <= c.max_summary_tokens

    def test_oversized_region_sampled_not_split_into_more_requests(self):
        c = _mk_compressor()
        turns = _big_region(n_rounds=120, tool_chars=6_000)  # ~720K chars raw
        with patch(
            "agent.compaction.context_compressor.call_llm",
            return_value=_llm_response(SUMMARY_BODY),
        ) as mock_call:
            c._generate_summary(turns)
        assert mock_call.call_count == 1
        prompt = "\n".join(m["content"] for m in mock_call.call_args.kwargs["messages"])
        # Bounded input with explicit elision markers, not a second request.
        assert len(prompt) <= c._SUMMARY_INPUT_MAX_CHARS + 20_000
        assert "chars elided" in prompt


class TestSampledSummaryInput:
    def test_small_input_passes_through(self):
        records = ["[USER]: abc" * 100] * 3
        assert ContextCompressor._sample_summary_records(records)[0] == "\n\n".join(records)

    def test_sampling_is_bounded_ordered_and_marked(self):
        # Distinct decade markers let us verify oldest-to-newest order and
        # uniform coverage across the whole region.
        records = [f"<seg{i:02d}>" + ("x" * 50_000) for i in range(10)]
        out, _coverage = ContextCompressor._sample_summary_records(records)
        assert len(out) <= ContextCompressor._SUMMARY_INPUT_MAX_CHARS
        assert "chars elided" in out
        seen = [i for i in range(10) if f"<seg{i:02d}>" in out]
        # Coverage reaches past the head AND includes the newest end.
        assert seen == sorted(seen)
        assert any(i >= 5 for i in seen)
        # The newest record anchors the last slice, so its token must be present outright.
        assert "<seg09>" in out

    def test_legacy_mode_keeps_head_tail_bound(self):
        c = _mk_compressor(tail_mode="legacy")
        turns = _big_region(n_rounds=120, tool_chars=6_000)
        with patch(
            "agent.compaction.context_compressor.call_llm",
            return_value=_llm_response("## Historical Task Snapshot\nNone."),
        ) as mock_call:
            c._generate_summary(turns)
        assert mock_call.call_count == 1
        prompt = "\n".join(m["content"] for m in mock_call.call_args.kwargs["messages"])
        assert "summary input truncated" in prompt


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
