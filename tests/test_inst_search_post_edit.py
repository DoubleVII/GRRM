import asyncio
import json
from pathlib import Path

import httpx
import pandas as pd
import pytest

from inference.inst_search_post_edit_prompts import build_messages
from inference.run_inst_search_post_edit import post_edit_one
from inference.inst_search_post_edit_records import build_records
from utils.search_post_edit_protocol import (
    ProtocolError,
    compact_evidence,
    parse_turn,
    validate_queries,
)


def prediction(index=0, spans=None):
    item = dict(
        data_id="tiny",
        row_id=index,
        candidate_model="inst",
        candidate_index=0,
        src_text="alpha beta gamma",
        candidate="阿尔法 贝塔 伽马",
        src_lang="en",
        trg_lang="zh",
    )
    return dict(
        id=f"tiny:{index}:inst:0",
        item=item,
        status="ok",
        result={
            "spans": spans
            if spans is not None
            else [{"source_span": "beta", "explanation": "UNRELIABLE_EXPLANATION"}]
        },
    )


def record(rounds=2):
    row = prediction()
    originals = {row["id"]: {**row["item"], "trg_text": "REFERENCE_SENTINEL", "comment": "COMMENT_SENTINEL"}}
    return build_records([row], originals, max_search_rounds=rounds)[0][0]


def test_reference_comment_and_prompt_isolation():
    data = record()
    extra = data["extra_info"]
    assert extra["ref_text"] == "REFERENCE_SENTINEL" and extra["comment"] == "COMMENT_SENTINEL"
    assert data["agent_name"] == "search_post_edit_agent"
    text = json.dumps(data["prompt"], ensure_ascii=False)
    assert "need_content" not in text
    assert "REFERENCE_SENTINEL" not in text and "COMMENT_SENTINEL" not in text
    assert "UNRELIABLE_EXPLANATION" in text
    assert "Any span explanation is an unreliable hypothesis" in data["prompt"][0]["content"]
    messages = build_messages(extra, json.loads(extra["spans"]), include_explanation=False)
    assert "UNRELIABLE_EXPLANATION" not in json.dumps(messages)
    assert "span explanation" not in messages[0]["content"]
    assert "errors, not proven errors." in messages[0]["content"]


def test_filtering_and_reference_integrity():
    failed, empty, invalid = prediction(1), prediction(2, []), prediction(3)
    failed["status"] = "failed"
    invalid["result"]["spans"][0]["source_span"] = "absent"
    records, counts = build_records([failed, empty, invalid])
    assert not records
    assert counts["not_ok"] == counts["empty_spans"] == counts["invalid_spans"] == 1
    with pytest.raises(ValueError, match="Missing original"):
        build_records([prediction()], {})
    with pytest.raises(ValueError, match="Missing reference"):
        build_records([prediction()])
    with pytest.raises(ValueError, match="Duplicate"):
        build_records(
            [prediction(), prediction()], {prediction()["id"]: {**prediction()["item"], "trg_text": "ref"}}
        )
    bad = {prediction()["id"]: {**prediction()["item"], "candidate": "wrong", "trg_text": "ref"}}
    with pytest.raises(ValueError, match="mismatch"):
        build_records([prediction()], bad)




@pytest.mark.parametrize(
    "args",
    [
        {"queries": []},
        {"queries": [{"span_id": True, "query": "Meaning?"}]},
        {"queries": [{"span_id": 0, "query": "x" * 129}]},
        {"queries": [{"span_id": 0, "query": "Meaning?", "need_content": "false"}]},
        {"queries": [{"span_id": 0, "query": "Meaning?", "count": 1}]},
        {"queries": [{"span_id": 0, "query": "Meaning?"}] * 2},
        {"queries": [{"span_id": 0, "query": "word site:foo"}]},
    ],
)
def test_invalid_search_parameters(args):
    with pytest.raises(ProtocolError):
        validate_queries(args, 2)


@pytest.mark.parametrize(
    "text",
    [
        '<tool_call>{"name":"translation_search_batch","arguments":{}}</tool_call><tool_call>{}',
        "<tool_call>{bad}</tool_call>",
        '{"translation":"ok","translation":"other"}',
        '```json\n{"translation":"ok"}\n```',
        '{"translation":""}',
    ],
)
def test_strict_output_parsing(text):
    with pytest.raises(ProtocolError):
        parse_turn(text)


def test_protocol_mirror():
    path = Path(__file__).resolve().parents[2] / "verl/verl/tools/search_post_edit_protocol.py"
    if path.exists():
        assert (
            path.read_bytes()
            == (Path(__file__).resolve().parents[1] / "utils/search_post_edit_protocol.py").read_bytes()
        )


def test_evidence_compaction_stays_valid_json():
    payload = {"results_by_span": [{"span_id": 0, "results": [{"summary": "word " * 1000}] * 5}]}
    from tests.test_search_post_edit_evidence import ByteTokenizer

    evidence, _ = compact_evidence(payload, [0], tokenizer=ByteTokenizer(), max_tokens=2000)
    assert evidence["truncated"]
    assert len(json.dumps(evidence, ensure_ascii=False)) <= 2000
    with pytest.raises(ValueError):
        compact_evidence({"results_by_span": [{"span_id": 1, "results": []}]}, [0], tokenizer=ByteTokenizer())


def native(arguments):
    return {
        "role": "assistant",
        "content": "# Analysis\nSearch the uncertain expression.",
        "tool_calls": [
            {
                "id": "call_0",
                "type": "function",
                "function": {"name": "translation_search_batch", "arguments": json.dumps(arguments)},
            }
        ],
    }


def infer(messages, *, rounds=2, search_error=False):
    calls, requests = [], []
    stream = iter(messages)

    def model(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": next(stream), "finish_reason": "stop"}]})

    def search(request):
        body = json.loads(request.content)
        calls.append(body)
        return httpx.Response(
            503 if search_error else 200,
            json={
                "results_by_span": [
                    {"span_id": q["span_id"], "results": [], "filtered_count": 0} for q in body["queries"]
                ]
            },
        )

    async def run():
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(model), base_url="http://model/v1/") as m,
            httpx.AsyncClient(transport=httpx.MockTransport(search), base_url="http://search") as s,
        ):
            return await post_edit_one(record(rounds), m, s, model_path="model")

    return asyncio.run(run()), calls, requests


def test_inference_zero_and_two_rounds():
    final = {
        "role": "assistant",
        "content": '# Analysis\nThe translation is supported.\n# Final JSON\n```json\n{"translation":"done"}\n```',
    }
    result, searches, _ = infer([final])
    assert result["status"] == "ok" and not searches
    call = native({"queries": [{"span_id": 0, "query": "Meaning?"}]})
    result, searches, requests = infer([call, call, final])
    assert result["translation"] == "done" and len(searches) == 2
    assert result["search_rounds"] == 2
    assert requests[1]["messages"][-1]["role"] == "tool"


def test_inference_fail_fast_and_no_candidate_fallback():
    invalid = native({"queries": [{"span_id": 8, "query": "Meaning?"}]})
    result, searches, requests = infer([invalid, {"role": "assistant", "content": "invalid"}])
    assert result["termination_reason"] == "invalid_output" and result["translation"] is None
    assert not searches and len(requests) == 2
    call = native({"queries": [{"span_id": 0, "query": "Meaning?"}]})
    result, searches, requests = infer([call, call, call], rounds=1)
    assert len(searches) == 1 and len(requests) == 3
    assert result["error"] == "search_round_budget_exhausted"
    result, searches, requests = infer([call, call], search_error=True)
    assert result["termination_reason"] == "search_failed" and len(requests) == 2


def test_inference_cli_reads_parquet_and_writes_jsonl(tmp_path, monkeypatch):
    import data.run_inst_search_post_edit as module

    source, destination = tmp_path / "input.parquet", tmp_path / "output.jsonl"
    pd.DataFrame([record()]).to_parquet(source)

    def fake_predict(records, model_path, **options):
        return asyncio.run(fake_predict_async(records, model_path, **options))

    async def fake_predict_async(records, model_path, **options):
        def reply(request):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": '# Analysis\nThe translation is supported.\n# Final JSON\n```json\n{"translation":"done"}\n```',
                            },
                            "finish_reason": "stop",
                        }
                    ]
                },
            )

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(reply), base_url="http://model/v1/"
        ) as client:
            return [await post_edit_one(row, client, client, model_path=model_path) for row in records]

    monkeypatch.setattr(module, "predict", fake_predict)
    module.main(str(source), str(destination), "model", "http://model/v1")
    row = json.loads(destination.read_text())
    assert row["translation"] == "done"
    assert row["extra_info"]["ref_text"] == "REFERENCE_SENTINEL"
    assert row["extra_info"]["max_search_rounds"] == 2


def test_confidence_filter_boundary_and_empty_after_filter():
    row = prediction(
        spans=[
            {"source_span": "alpha", "explanation": "low", "confidence": 0.79},
            {"source_span": "beta", "explanation": "boundary", "confidence": 0.8},
            {"source_span": "gamma", "explanation": "high", "confidence": 0.9},
        ]
    )
    row["item"]["ref_text"] = "ref"
    records, counts = build_records([row], confidence_threshold=0.8)
    extra = records[0]["extra_info"]
    assert [s["source_span"] for s in json.loads(extra["spans"])] == ["beta", "gamma"]
    assert extra["span_count"] == 2 and extra["span_count_before_filter"] == 3
    assert len(json.loads(extra["predicted_spans"])) == 3
    assert extra["confidence_threshold"] == 0.8
    assert counts["spans_filtered_confidence"] == 1
    payload = json.loads(records[0]["prompt"][1]["content"])
    assert [sp["source_span"] for sp in payload["spans"]] == ["beta", "gamma"]
    records, counts = build_records([row], confidence_threshold=1.000001)
    assert not records and counts["empty_spans"] == counts["emptied_by_confidence"] == 1
    records, counts = build_records([row], confidence_threshold=1, keep_empty_spans=True)
    assert records[0]["extra_info"]["span_count"] == 0 and counts["saved_empty"] == 1
    payload = json.loads(records[0]["prompt"][1]["content"])
    assert payload["spans"] == []


@pytest.mark.parametrize("threshold", [-1, 1.1, float("nan"), float("inf"), True, "0.8"])
def test_invalid_confidence_threshold(threshold):
    with pytest.raises(ValueError, match="confidence_threshold"):
        build_records([], confidence_threshold=threshold)


@pytest.mark.parametrize("confidence", [None, "high", True, -0.1, 1.1, float("nan")])
def test_filter_requires_valid_probability(confidence):
    row = prediction(spans=[{"source_span": "beta", "confidence": confidence}])
    records, counts = build_records([row], confidence_threshold=0.8, keep_empty_spans=True)
    assert records == [] and counts["invalid_spans"] == 1




class LengthTokenizer:
    name_or_path = "test-tokenizer"

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        # Source length controls the example's size; schema contributes additional tokens.
        source = json.loads(messages[1]["content"])["src_text"]
        return [0] * (len(source) + (100 if kwargs["tools"] else 0))


def length_inputs():
    short, long = prediction(), prediction(1)
    long["item"]["src_text"] += " longer" * 10
    rows = [long, short]
    originals = {row["id"]: {**row["item"], "trg_text": "ref", "comment": "comment"} for row in rows}
    return rows, originals


def test_prompt_length_includes_tools_boundary_and_sample_limit():
    rows, originals = length_inputs()
    tokenizer = LengthTokenizer()
    limit = len(rows[1]["item"]["src_text"]) + 100
    records, counts = build_records(
        rows, originals, max_prompt_length=limit, tokenizer=tokenizer, max_samples=1
    )
    assert [row["extra_info"]["id"] for row in records] == [rows[1]["id"]]
    assert counts["overlong_prompt"] == 1
    extra = records[0]["extra_info"]
    assert extra["prompt_token_count"] == extra["max_prompt_length"] == limit
    assert extra["tokenizer_path"] == "test-tokenizer"
    options = tokenizer.calls[0][1]
    assert options["tokenize"] and options["add_generation_prompt"]
    schema = options["tools"][0]
    assert schema["function"]["strict"] is False
    assert schema["function"]["parameters"]["properties"]["queries"]["maxItems"] == 1
    assert "need_content" not in json.dumps(schema)


@pytest.mark.parametrize("rounds,empty", [(0, False), (2, True)])
def test_length_filter_omits_tools_when_unavailable(rounds, empty):
    row = prediction(spans=[] if empty else None)
    originals = {row["id"]: {**row["item"], "trg_text": "ref"}}
    tokenizer = LengthTokenizer()
    records, _ = build_records(
        [row],
        originals,
        max_prompt_length=len(row["item"]["src_text"]),
        tokenizer=tokenizer,
        max_search_rounds=rounds,
        keep_empty_spans=True,
    )
    assert len(records) == 1 and tokenizer.calls[0][1]["tools"] == []


def test_disabled_length_filter_does_not_use_tokenizer():
    rows, originals = length_inputs()
    tokenizer = LengthTokenizer()
    records, _ = build_records(rows, originals, tokenizer=tokenizer)
    assert len(records) == 2 and not tokenizer.calls
    assert all("prompt_token_count" not in row["extra_info"] for row in records)


@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_invalid_length_limit(value):
    with pytest.raises(ValueError, match="max_prompt_length"):
        build_records([], max_prompt_length=value)


def test_length_filter_requires_tokenizer():
    with pytest.raises(ValueError, match="tokenizer is required"):
        build_records([], max_prompt_length=1280)




@pytest.mark.parametrize(
    "content,calls",
    [
        ('{"translation":"done"}', None),
        ('<thinking>Reasoning</thinking>\n{"translation":"done"}', None),
        ('<tool_call>{"name":"translation_search_batch","arguments":{"queries":[]}}</tool_call>', None),
        (None, native({"queries": []})["tool_calls"]),
        ("# Analysis\n   ", native({"queries": []})["tool_calls"]),
        ('# Analysis\n\n# Final JSON\n```json\n{"translation":"done"}\n```', None),
        ('# Analysis\nReason.\n# Final JSON\n{"translation":"done"}', None),
        ('# Analysis\n<thinking>Reason</thinking>\n# Final JSON\n```json\n{"translation":"done"}\n```', None),
        ('# Analysis\nReason.\n# Final JSON\n```json\n{"translation":"one","translation":"two"}\n```', None),
    ],
)
def test_pilot_analysis_required_and_legacy_envelopes_rejected(content, calls):
    with pytest.raises(ProtocolError):
        parse_turn(content, calls)


def test_pilot_native_and_hermes_envelopes_match():
    call = native({"queries": [{"span_id": 0, "query": "Meaning?"}]})
    expected = parse_turn(call["content"], call["tool_calls"])
    function = call["tool_calls"][0]["function"]
    text = (
        call["content"]
        + "\n<tool_call>"
        + json.dumps(
            {
                "name": function["name"],
                "arguments": json.loads(function["arguments"]),
            }
        )
        + "</tool_call>"
    )
    assert parse_turn(text) == expected
    final = '# Analysis\nThe evidence supports this.\n# Final JSON\n```json\n{"translation":"done"}\n```'
    assert parse_turn(final) == ("finish", "done")


def test_inference_missing_analysis_stops_before_search():
    call = native({"queries": [{"span_id": 0, "query": "Meaning?"}]})
    call["content"] = None
    result, searches, requests = infer([call])
    assert result["error"] == "missing_analysis"
    assert result["termination_reason"] == "invalid_output" and not searches
    assert len(requests) == 1


FINAL_REPLY = '# Analysis\nSupported.\n# Final JSON\n```json\n{"translation":"done"}\n```'


def test_data_jsonl_entry_point_defaults(tmp_path, monkeypatch):
    import data.run_inst_search_post_edit as module

    row = prediction()
    row["item"]["ref_text"] = "ref"
    source, original, output = (tmp_path / name for name in (
        "predictions.jsonl", "original.parquet", "output.jsonl",
    ))
    source.write_text(json.dumps(row) + "\n")
    pd.DataFrame([row["item"]]).to_parquet(original)
    calls = []

    def fake_predict(records, model_path, **kwargs):
        calls.append((records, model_path, kwargs))
        return [{"id": records[0]["extra_info"]["id"], "status": "ok", "search_calls": 0}]

    from contextlib import contextmanager
    import data.search_post_edit_server as server_module

    lifecycle = []

    @contextmanager
    def fake_server(model_path, **kwargs):
        lifecycle.append((model_path, kwargs))
        try:
            yield "http://managed/v1"
        finally:
            lifecycle.append("stopped")

    monkeypatch.setattr(server_module, "local_model_server", fake_server)
    monkeypatch.setattr(module, "predict", fake_predict)
    result = module.main(str(source), str(output), "weights", candidate_data_path=str(original),
                         vllm_kwargs={"max_model_len": 8192})
    assert json.loads(output.read_text()) == result[0]
    assert calls[0][2]["base_url"] == "http://managed/v1" and calls[0][2]["temperature"] == 0.6
    assert lifecycle[0][1]["vllm_kwargs"] == {"max_model_len": 8192}
    assert lifecycle[-1] == "stopped"


def test_online_predict_routes_endpoints_and_sampling(monkeypatch):
    import inference.run_inst_search_post_edit as module

    requests = []
    client_class = httpx.AsyncClient

    def reply(request):
        requests.append(request)
        return httpx.Response(200, json={"choices": [{
            "message": {"role": "assistant", "content": FINAL_REPLY}, "finish_reason": "stop",
        }]})

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client_class(
        **kwargs, transport=httpx.MockTransport(reply),
    ))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    rows = [record(), record()]
    rows[1]["extra_info"]["id"] = "second"
    results = module.predict(rows, "served", base_url=["http://first/v1", "http://second/v1"])
    assert all(row["status"] == "ok" for row in results)
    assert [r.url.host for r in requests] == ["first", "second"]
    assert all(r.url.path == "/v1/chat/completions" for r in requests)
    assert all(r.headers["authorization"] == "Bearer test-key" for r in requests)
    assert all(json.loads(r.content)["temperature"] == 0.6 for r in requests)


@pytest.mark.parametrize("external,empty,fail", [(True, False, False), (False, True, False),
                                              (False, False, True)])
def test_data_server_ownership(tmp_path, monkeypatch, external, empty, fail):
    from contextlib import contextmanager
    import data.run_inst_search_post_edit as module
    import data.search_post_edit_server as server_module

    source = tmp_path / "input.parquet"
    pd.DataFrame([] if empty else [record()]).to_parquet(source)
    events = []

    @contextmanager
    def managed(*args, **kwargs):
        events.append("started")
        try:
            yield "http://managed/v1"
        finally:
            events.append("stopped")

    def predict(records, model_path, **kwargs):
        assert kwargs["base_url"] == ("http://external/v1" if external else
                                      None if empty else "http://managed/v1")
        if fail:
            raise RuntimeError("prediction failed")
        return []

    monkeypatch.setattr(server_module, "local_model_server", managed)
    monkeypatch.setattr(module, "predict", predict)
    options = dict(base_url="http://external/v1") if external else {}
    if fail:
        with pytest.raises(RuntimeError, match="prediction failed"):
            module.main(str(source), str(tmp_path / "out"), "weights", **options)
        assert events == ["started", "stopped"]
    else:
        module.main(str(source), str(tmp_path / "out"), "weights", **options)
        assert events == []


@pytest.mark.parametrize("budget", [0, 1, 2, 3, 10, 1000])
def test_arbitrary_nonnegative_search_budget(budget):
    from utils.search_post_edit_protocol import validate_budget

    validate_budget(budget)
    row = record(rounds=budget)
    assert row["extra_info"]["max_search_rounds"] == budget
    assert json.loads(row["prompt"][1]["content"])["max_search_rounds"] == budget


@pytest.mark.parametrize("budget", [-1, True, False, 2.0, "3", None])
def test_search_budget_requires_nonnegative_integer(budget):
    from utils.search_post_edit_protocol import validate_budget

    with pytest.raises(ProtocolError, match="nonnegative_integer"):
        validate_budget(budget)


def test_inference_high_budget_finishes_or_stops_at_limit():
    call = native({"queries": [{"span_id": 0, "query": "Meaning?"}]})
    final = {"role": "assistant", "content": FINAL_REPLY}
    result, searches, requests = infer([call] * 5 + [final], rounds=5)
    assert result["status"] == "ok" and result["search_rounds"] == len(searches) == 5
    assert len(requests) == 6
    assert json.loads(requests[-1]["messages"][-1]["content"])["search_rounds_remaining"] == 0
    result, searches, requests = infer([call] * 7, rounds=5)
    assert result["error"] == "search_round_budget_exhausted"
    assert result["translation"] is None and len(searches) == 5 and len(requests) == 7
