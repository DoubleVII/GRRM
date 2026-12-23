import copy
import json

import httpx
import pandas as pd
import pytest

from inference.inst_search_post_edit_records import build_records
from inference.oss_search_post_edit_prompts import FORCE_SEARCH_PROMPT_VERSION, PROMPT_VERSION
from inference.run_oss_search_post_edit import predict, prepare_records
from utils.oss_search_post_edit_protocol import parse_turn
from utils.search_post_edit_protocol import ProtocolError


def prepared_record(rounds=2):
    item = dict(data_id="tiny", row_id=0, candidate_model="inst", candidate_index=0,
                src_text="alpha beta", candidate="阿尔法 贝塔", src_lang="en", trg_lang="zh",
                ref_text="REFERENCE_SENTINEL", comment="COMMENT_SENTINEL")
    row = dict(id="tiny:0:inst:0", item=item, status="ok",
               result={"spans": [{"source_span": "beta", "explanation": "HYPOTHESIS"}]})
    return build_records([row], max_search_rounds=rounds)[0][0]


def tool_call(span_id=0, query="What does beta mean in this context?"):
    return dict(role="assistant", content=None, reasoning="Check the uncertain term.", tool_calls=[{
        "id": "call_1", "type": "function", "function": {
            "name": "translation_search_batch", "arguments": json.dumps({"queries": [
                {"span_id": span_id, "query": query}]}),
        },
    }])


@pytest.mark.parametrize("rounds", [0, 1, 2, 5])
def test_oss_native_rounds_sampling_and_reasoning(monkeypatch, rounds):
    requests, searches = [], []
    query = '"beta decay" site:example.com OR site:example.org -site:forum.example.org lang:en after:2020 before:2026'
    replies = [tool_call(query=query) for _ in range(rounds)] + [dict(
        role="assistant", content='{"translation":"done"}', reasoning="Evidence assessed.",
    )]
    client_class = httpx.AsyncClient

    def reply(request):
        body = json.loads(request.content)
        if request.url.host == "model":
            requests.append(body)
            return httpx.Response(200, json={"choices": [{"message": replies.pop(0),
                                                         "finish_reason": "stop"}]})
        searches.append(body)
        return httpx.Response(200, json={"results_by_span": [{"span_id": 0, "results": []}]})

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client_class(
        **kw, transport=httpx.MockTransport(reply),
    ))
    source = prepared_record(rounds)
    original = copy.deepcopy(source)
    result = predict([source], "oss", base_url="http://model/v1", search_service_url="http://search",
                     reasoning_effort="high", max_tokens=1024)[0]
    assert result["status"] == "ok" and result["translation"] == "done"
    assert result["search_rounds"] == result["search_calls"] == len(searches) == rounds
    assert source == original
    assert result["extra_info"]["query_style"] == "google"
    assert all(batch["queries"][0]["query"] == query for batch in searches)
    for request in requests:
        assert request["reasoning_effort"] == "high" and request["temperature"] == 0.6
        assert "chat_template_kwargs" not in request
        assert "Search as you would on Google" in request["messages"][0]["content"]
        assert "# Analysis" not in request["messages"][0]["content"]
        assert "# Final JSON" not in request["messages"][0]["content"]
    assert "REFERENCE_SENTINEL" not in json.dumps(requests)
    assert "COMMENT_SENTINEL" not in json.dumps(requests)
    assert result["trace"][-1]["message"]["reasoning"] == "Evidence assessed."
    if rounds:
        assert requests[1]["messages"][-2]["reasoning"] == "Check the uncertain term."
        assert requests[1]["messages"][-1]["tool_call_id"] == "call_1"


@pytest.mark.parametrize("content,calls", [
    ('{"translation":""}', None), ('{"translation":"x","translation":"y"}', None),
    ('```json\n{"translation":"x"}\n```', None),
    ('# Analysis\nx\n# Final JSON\n{"translation":"x"}', None),
    (None, tool_call()["tool_calls"] * 2),
    (None, [{"type": "function", "function": {"name": "other", "arguments": "{}"}}]),
])
def test_oss_strict_validation_without_inst_envelope(content, calls):
    with pytest.raises(ProtocolError):
        parse_turn(content, calls)


def test_oss_prompt_rebuilt_for_inst_parquet_and_flags():
    row = prepared_record()
    row["extra_info"]["include_explanation"] = False
    converted = prepare_records([row])[0]
    assert converted["extra_info"]["prompt_version"] == PROMPT_VERSION
    assert converted["extra_info"]["task"] == "oss_search_post_edit"
    assert "HYPOTHESIS" not in json.dumps(converted["prompt"])
    assert "# Analysis" not in json.dumps(converted["prompt"])


@pytest.mark.parametrize("rounds,has_spans", [(2, True), (0, True), (2, False)])
def test_oss_force_search_prompt(rounds, has_spans):
    row = prepared_record(rounds)
    if not has_spans:
        row["extra_info"].update(spans="[]", span_count=0)
    default, = prepare_records([row])
    forced, = prepare_records([row], force_search=True)
    system = forced["prompt"][0]["content"]
    enabled = bool(rounds and has_spans)
    assert ("Search is mandatory." in system) is enabled
    assert ("without searching" in system) is not enabled
    assert ("You may search zero times." in system) is not enabled
    assert "Search as you would on Google" in system
    assert forced["extra_info"]["prompt_version"] == (FORCE_SEARCH_PROMPT_VERSION if enabled else PROMPT_VERSION)
    assert forced["prompt"][1] == default["prompt"][1]
    assert prepare_records([forced]) == [forced]
    assert prepare_records([forced], force_search=False) == [default]


@pytest.mark.parametrize("status", [401, 503])
@pytest.mark.parametrize("failing_service", ["model", "search"])
def test_oss_service_errors_are_reported(monkeypatch, status, failing_service):
    client_class = httpx.AsyncClient

    def reply(request):
        if request.url.host == failing_service:
            return httpx.Response(status, text="service unavailable")
        return httpx.Response(200, json={"choices": [{"message": tool_call(), "finish_reason": "stop"}]})

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client_class(
        **kw, transport=httpx.MockTransport(reply),
    ))
    result = predict([prepared_record()], "oss", base_url="http://model/v1",
                     search_service_url="http://search")[0]
    assert result["termination_reason"] == ("generation_failed" if failing_service == "model"
                                           else "search_failed")
    assert f"HTTP {status}" in result["error"]
    assert "service unavailable" in result["error"]
    assert result["translation"] is None


@pytest.mark.parametrize("force_search", [False, True])
def test_oss_data_entry_point_converts_inst_parquet(tmp_path, monkeypatch, force_search):
    from data.run_oss_search_post_edit import main

    source, output = tmp_path / "input.parquet", tmp_path / "output.jsonl"
    pd.DataFrame([prepared_record()]).to_parquet(source)
    client_class = httpx.AsyncClient
    requests = []

    def reply(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {
            "role": "assistant", "content": '{"translation":"done"}',
        }, "finish_reason": "stop"}]})

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client_class(
        **kw, transport=httpx.MockTransport(reply),
    ))
    result = main(str(source), str(output), "oss", base_url="http://model/v1", force_search=force_search,
                  query_style="natural")
    assert json.loads(output.read_text())["translation"] == result[0]["translation"] == "done"
    assert "# Analysis" not in requests[0]["messages"][0]["content"]
    assert ("Search is mandatory." in requests[0]["messages"][0]["content"]) is force_search
    assert "Queries must be natural-language questions" in requests[0]["messages"][0]["content"]
    assert result[0]["extra_info"]["query_style"] == "natural"
    assert result[0]["extra_info"]["force_search"] is force_search
    assert result[0]["extra_info"]["prompt_version"] == (
        FORCE_SEARCH_PROMPT_VERSION if force_search else PROMPT_VERSION
    )
