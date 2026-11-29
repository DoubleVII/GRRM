"""Exercise managed serving without loading GPU weights."""

import json
import os
import signal
import subprocess
import sys

import httpx
import pytest

from data import search_post_edit_server as server


@pytest.mark.parametrize("backend", ["inst", "oss"])
@pytest.mark.parametrize("failure", [None, RuntimeError, KeyboardInterrupt, SystemExit])
def test_managed_server_real_process_lifecycle(tmp_path, monkeypatch, failure, backend):
    original_popen = subprocess.Popen
    launches = []
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")
    monkeypatch.setenv("VLLM_API_KEY", "unrelated")

    def launch(args, **kwargs):
        config = json.loads(open(args[-1]).read())
        launches.append((args, kwargs, config))
        # Real HTTP subprocess, matching vLLM's model discovery endpoint and auth.
        program = '''
import http.server, json, sys
config = json.loads(sys.argv[1])
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get("Authorization") != "Bearer test-secret":
            self.send_error(401)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"data": [{"id": config["model"]}]}).encode())
http.server.HTTPServer((config["host"], config["port"]), Handler).serve_forever()
'''
        process = original_popen([sys.executable, "-c", program, json.dumps(config)], **kwargs)
        launches[-1] += (process,)
        return process

    monkeypatch.setattr(server.subprocess, "Popen", launch)
    old_handler = signal.getsignal(signal.SIGTERM)

    def run():
        with server.local_model_server(
            "weights", vllm_kwargs={"tensor_parallel_size": 2, "compilation_config": {"mode": 0}},
            startup_timeout=10, log_path=tmp_path / "serve.log", backend=backend,
        ) as url:
            assert httpx.get(url + "/models", headers={"Authorization": "Bearer test-secret"},
                             trust_env=False).status_code == 200
            if failure:
                raise failure()

    if failure:
        with pytest.raises(failure):
            run()
    else:
        run()
    args, kwargs, config, process = launches[0]
    assert args[:3] == [sys.executable, "-m", "vllm.entrypoints.openai.api_server"]
    assert config["enable-auto-tool-choice"] is True and config["tool-call-parser"] == ("openai" if backend == "oss" else "hermes")
    assert config["tensor-parallel-size"] == 2 and config["compilation-config"] == {"mode": 0}
    assert config["api-key"] == ["test-secret"]
    assert "VLLM_API_KEY" not in kwargs["env"]
    assert process.poll() is not None
    assert not os.path.exists(args[-1])
    assert signal.getsignal(signal.SIGTERM) == old_handler


@pytest.mark.parametrize("exit_code,expected", [(1, RuntimeError), (None, TimeoutError)])
def test_startup_failure_cleans_process(tmp_path, monkeypatch, exit_code, expected):
    from types import SimpleNamespace

    process = SimpleNamespace(poll=lambda: exit_code)
    stopped = []
    monkeypatch.setattr(server.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(server, "_stop_server", lambda proc: stopped.append(proc))
    monkeypatch.setattr(server.httpx.Client, "get", lambda *args, **kwargs: httpx.Response(
        503, request=httpx.Request("GET", "http://local/v1/models"),
    ))
    with pytest.raises(expected, match="see .*serve.log"):
        with server.local_model_server("weights", startup_timeout=0.01,
                                       log_path=tmp_path / "serve.log"):
            pytest.fail("Failed server must not be yielded")
    assert stopped == [process]


def test_owned_server_kills_workers_when_parent_exits(monkeypatch):
    from types import SimpleNamespace

    signals, waits = [], []
    monkeypatch.setattr(server.os, "killpg", lambda pid, sig: signals.append((pid, sig)))

    def wait(timeout=None):
        waits.append(timeout)
        if timeout is not None:
            raise subprocess.TimeoutExpired("serve", timeout)

    server._stop_server(SimpleNamespace(pid=1234, wait=wait), grace=0.01)
    assert signals == [(1234, signal.SIGTERM), (1234, signal.SIGKILL)]
    assert waits == [0.01, None]


@pytest.mark.parametrize("kwargs", [
    {"port": -1}, {"startup_timeout": 0}, {"vllm_kwargs": {"port": 8000}},
    {"vllm_kwargs": {"tool_call_parser": "other"}},
])
def test_invalid_server_configuration_does_not_spawn(tmp_path, monkeypatch, kwargs):
    monkeypatch.setattr(server.subprocess, "Popen", lambda *args, **kw: pytest.fail("Unexpected spawn"))
    with pytest.raises(ValueError):
        with server.local_model_server("weights", log_path=tmp_path / "log", **kwargs):
            pytest.fail("Invalid configuration")


@pytest.mark.parametrize("options,expected", [
    ({}, 4),
    ({"tensor_parallel_size": None}, 4),
    ({"tensor_parallel_size": 2}, 2),
    ({"tensor-parallel-size": 1}, 1),
])
def test_tensor_parallel_auto_default_and_override(tmp_path, monkeypatch, options, expected):
    from types import SimpleNamespace
    import utils.helpers as helpers

    detected, configs = [], []

    def detect():
        detected.append(True)
        return 4

    def launch(args, **kwargs):
        configs.append(json.loads(open(args[-1]).read()))
        return SimpleNamespace()

    monkeypatch.setattr(helpers, "get_auto_tp_size", detect)
    monkeypatch.setattr(server.subprocess, "Popen", launch)
    monkeypatch.setattr(server, "_wait_ready", lambda *args: None)
    monkeypatch.setattr(server, "_stop_server", lambda *args: None)
    with server.local_model_server("weights", vllm_kwargs=options, log_path=tmp_path / "log"):
        assert configs[0]["tensor-parallel-size"] == expected
    assert bool(detected) == (expected == 4)
