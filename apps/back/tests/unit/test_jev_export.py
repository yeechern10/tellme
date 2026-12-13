import json
import re

import pytest

from tools.jev_experiment.export import ExportStats, Skip, batch_index, export_rows, parse_score_id

TRACE = "c8203faffafe9b87589b0d29aafab8cf"
UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)

KEYWORD_OUT = {"keyword_matches": [{"keyword_ref": "K_1", "relevance_score": 0.9, "reason": "in the title"}]}


class _Page:
    def __init__(self, data):
        self._data = data

    def dict(self):
        return {"data": self._data, "meta": {}}


class FakeApi:
    """Just enough of langfuse.api for export_rows: scores.get_many and observations.get_many."""

    def __init__(self, scores, observations):
        outer = self

        class Scores:
            def get_many(self, **kw):
                return _Page(scores)

        class Observations:
            def get_many(self, *, trace_id, type=None, fields="", **kw):
                rows = [o for o in observations if o["traceId"] == trace_id and (type is None or o["type"] == type)]
                if "io" not in fields:
                    rows = [{k: v for k, v in o.items() if k not in ("input", "output")} for o in rows]
                outer.observation_calls.append((trace_id, type, fields))
                return _Page(rows)

        self.scores = Scores()
        self.observations = Observations()
        self.observation_calls = []


def _t(second):
    return f"2026-12-12T00:00:{second:02d}Z"


def obs(oid, name, parent, start, typ="SPAN", metadata=None, end=None, **io):
    o = {"id": oid, "traceId": TRACE, "name": name, "type": typ, "parentObservationId": parent,
         "startTime": _t(start), "metadata": metadata or {}, **io}
    if end is not None:
        o["endTime"] = _t(end)
    return o


def generation(oid, parent, start, human, content):
    return obs(oid, "ChatDeepSeek", parent, start, typ="GENERATION",
               input=json.dumps([{"role": "system", "content": "rubric"}, {"role": "user", "content": human}]),
               output=json.dumps({"role": "assistant", "content": content}))


def call(oid, parent, start, attempts, status="success", end=None):
    return obs(oid, "invoke_with_retries", parent, start, end=start + 5 if end is None else end,
               metadata={"final_status": status, "total_attempts": attempts})


def score(judger, ref, subject, value=0.9, judger_version="v3.0.0", with_name=True):
    meta = {"judger_prompt_version": judger_version, "judger_model_name": "gemma4:e4b",
            "prompt_version": "v1.0.0", "model_name": "deepseek-flash"}
    if with_name:
        meta["judger_name"] = judger
    return {"id": f"{TRACE}-{judger}{'-' + ref if ref else ''}.overall_score", "value": value,
            "timestamp": "2026-12-12", "metadata": meta,
            "subject": {"kind": "observation", "id": subject, "traceId": TRACE}}


def keyword_span(span_id, start, *, attempts=1, gens=None):
    """A match_keywords_to_event step span with one agent call; `gens` = (content, ...) per attempt. As in the real
    traces, the LangChain chains hang under the step span, beside the invoke_with_retries span, inside its window."""
    gens = gens or [json.dumps(KEYWORD_OUT)]
    out = [obs(span_id, "match_keywords_to_event", None, start),
           call(f"{span_id}-call", span_id, start, attempts, end=start + len(gens))]
    for i, content in enumerate(gens):
        chain = f"{span_id}-chain{i}"
        out.append(obs(chain, "RunnableSequence", span_id, start + i, typ="CHAIN"))
        out.append(generation(f"{span_id}-gen{i}", chain, start + i, f"input of {span_id}", content))
    return out


def run(scores, observations):
    stats = ExportStats()
    rows = list(export_rows(FakeApi(scores, observations), stats=stats))
    return rows, stats


def test_parse_score_id_handles_refs_with_dashes_and_old_ids_without_ref():
    assert parse_score_id(f"{TRACE}-event_summary_judger-new_event_1-2.overall_score", TRACE) == \
        ("event_summary_judger", "new_event_1-2")
    assert parse_score_id(f"{TRACE}-event_keyword_matching_judger.overall_score", TRACE) == \
        ("event_keyword_matching_judger", "")
    with pytest.raises(Skip):
        parse_score_id(f"{TRACE}-chat_judger-x.overall_score", TRACE)


@pytest.mark.parametrize("ref, k", [("B2", 2), ("new_event_1-3", 3), ("E_4-1", 1), ("G_1", None), ("", None),
                                    ("new_event_1", None)])
def test_batch_index(ref, k):
    assert batch_index(ref) == k


def test_single_call_exports_input_and_validated_output():
    rows, stats = run([score("event_keyword_matching_judger", "E_1", "kw")], keyword_span("kw", 1))
    assert len(rows) == 1
    row = rows[0]
    assert row["step"] == "event_keyword_matching"
    assert row["agent_input"] == "input of kw"
    assert json.loads(row["agent_output"])["keyword_matches"][0]["keyword_ref"] == "K_1"
    assert row["gemma_score"] == 0.9 and row["score_ref"] == "E_1"
    assert stats.as_dict()["exported"] == {"event_keyword_matching v1.0.0": 1}
    assert not UUID_RE.search(json.dumps(row))


def test_retry_takes_the_successful_attempt_not_the_first():
    observations = keyword_span("kw", 1, attempts=2, gens=["not json", json.dumps(KEYWORD_OUT)])
    rows, _ = run([score("event_keyword_matching_judger", "E_1", "kw")], observations)
    assert rows[0]["generation_id"] == "kw-gen1"


def test_last_generation_invalid_is_skipped_not_guessed():
    # metadata says the 2nd attempt succeeded, but its output doesn't validate: skip, don't fall back to attempt 1
    observations = keyword_span("kw", 1, attempts=2, gens=[json.dumps(KEYWORD_OUT), "{\"keyword_matches\": \"not a list\"}"])
    rows, stats = run([score("event_keyword_matching_judger", "E_1", "kw")], observations)
    assert rows == [] and stats.skipped["output_invalid"] == 1


def test_attempt_count_mismatch_and_failed_call_are_skipped():
    mismatch = keyword_span("kw", 1, attempts=3)
    failed = keyword_span("kw2", 10)
    failed[1]["metadata"]["final_status"] = "failed"
    rows, stats = run([score("event_keyword_matching_judger", "E_1", "kw"),
                       score("event_keyword_matching_judger", "E_2", "kw2")], mismatch + failed)
    assert rows == []
    assert stats.skipped == {"attempts_mismatch": 1, "call_not_successful": 1}


def test_multi_batch_span_uses_the_batch_number_from_the_score_ref():
    span = [obs("grp", "group_articles_by_event", None, 1)]
    out = json.dumps({"event_groups": [], "non_event_articles": [], "uncertain_articles":
                      [{"article_ref": "A_1", "reason": "r"}]})
    for k in (1, 2):
        span += [call(f"c{k}", "grp", 10 * k, 1, end=10 * k + 1),
                 obs(f"ch{k}", "RunnableSequence", "grp", 10 * k, typ="CHAIN"),
                 generation(f"g{k}", f"ch{k}", 10 * k, f"batch {k}", out)]
    rows, _ = run([score("article_event_grouping_judger", "B2", "grp"),
                       score("article_event_grouping_judger", "B1", "grp")], span)
    assert [r["agent_input"] for r in rows] == ["batch 2", "batch 1"]
    # a score without a batch number on a multi-call span is ambiguous
    rows, stats = run([score("article_event_grouping_judger", "", "grp")], span)
    assert rows == [] and stats.skipped["ambiguous_call"] == 1


def test_old_scores_without_judger_name_metadata_still_match_a_single_call_span():
    rows, _ = run([score("event_keyword_matching_judger", "", "kw", with_name=False)], keyword_span("kw", 1))
    assert len(rows) == 1 and rows[0]["judger_name"] == "event_keyword_matching_judger"


def test_unaudited_versions_other_judgers_and_missing_spans_are_counted():
    rows, stats = run([
        score("event_keyword_matching_judger", "E_1", "kw", judger_version="v2.0.0"),
        score("event_keyword_matching_judger", "E_1", "missing"),
        {**score("event_keyword_matching_judger", "E_1", "kw"), "id": f"{TRACE}-chat_judger-x.overall_score"},
    ], keyword_span("kw", 1))
    assert rows == []
    assert stats.skipped == {"judger_version_not_included": 1, "observation_missing": 1,
                             "judger_not_in_pipeline": 1}


def test_each_trace_is_fetched_once():
    api = FakeApi([score("event_keyword_matching_judger", "E_1", "kw"),
                   score("event_keyword_matching_judger", "E_2", "kw2")], keyword_span("kw", 1) + keyword_span("kw2", 5))
    assert len(list(export_rows(api))) == 2
    assert len(api.observation_calls) == 2  # structure once + generations' I/O once


def test_generations_are_assigned_to_a_call_by_its_time_window():
    observations = keyword_span("kw", 1)
    # a generation under the same step span but after the call finished (e.g. a later call) is not this call's
    observations += [obs("late-chain", "RunnableSequence", "kw", 30, typ="CHAIN"),
                     generation("late-gen", "late-chain", 30, "other", json.dumps(KEYWORD_OUT))]
    rows, _ = run([score("event_keyword_matching_judger", "E_1", "kw")], observations)
    assert rows[0]["generation_id"] == "kw-gen0"


def test_call_without_end_time_is_skipped():
    observations = keyword_span("kw", 1)
    del observations[1]["endTime"]
    rows, stats = run([score("event_keyword_matching_judger", "E_1", "kw")], observations)
    assert rows == [] and stats.skipped["call_unfinished"] == 1
