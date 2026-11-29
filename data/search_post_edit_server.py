"""Lifecycle for a temporary local vLLM OpenAI-compatible server."""

import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import httpx


def _stop_server(process, grace=30):
    """Stop the owned process group, including tensor-parallel workers."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    # Workers may outlive the parent even after it has exited.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def _wait_ready(process, base_url, model_path, api_key, startup_timeout, log_path):
    deadline = time.monotonic() + startup_timeout
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    with httpx.Client(trust_env=False, headers=headers) as client:
        while True:
            code = process.poll()
            if code is not None:
                raise RuntimeError(f"vLLM exited during startup (code {code}); see {log_path}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"vLLM startup timed out; see {log_path}")
            try:
                response = client.get(f"{base_url}/models", timeout=min(2, remaining))
                response.raise_for_status()
                if any(row.get("id") == model_path for row in response.json()["data"]):
                    return
            except (httpx.HTTPError, ValueError, KeyError, TypeError):
                pass
            time.sleep(min(0.5, max(0, deadline - time.monotonic())))


@contextmanager
def local_model_server(model_path, *, vllm_kwargs=None, port=0,
                       startup_timeout=600, log_path, backend="inst"):
    """Start only an owned localhost server; always clean up on context exit."""
    if backend not in ("inst", "oss"):
        raise ValueError("Unknown backend")
    if startup_timeout <= 0 or not 0 <= port <= 65535:
        raise ValueError("startup_timeout must be positive and port must be in [0, 65535]")
    options = {key.replace("_", "-"): value for key, value in (vllm_kwargs or {}).items()}
    reserved = {"model", "host", "port", "served-model-name", "api-key", "config",
                "enable-auto-tool-choice", "tool-call-parser"}
    conflicts = reserved & options.keys()
    if conflicts:
        raise ValueError(f"Managed server options cannot be overridden: {sorted(conflicts)}")
    if options.get("tensor-parallel-size") is None:
        from utils.helpers import get_auto_tp_size

        options["tensor-parallel-size"] = get_auto_tp_size()
    # Fail if an explicitly requested port is occupied, rather than reuse another server.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
        port = sock.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}/v1"
    api_key = os.environ.get("OPENAI_API_KEY", "")
    options.update({
        "model": model_path, "host": "127.0.0.1", "port": port,
        "served-model-name": [model_path], "enable-auto-tool-choice": True,
        "tool-call-parser": "openai" if backend == "oss" else "hermes", "trust-remote-code": options.get("trust-remote-code", True),
    })
    if api_key:
        options["api-key"] = [api_key]
    env = os.environ.copy()
    env.pop("VLLM_API_KEY", None)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # Handle SIGTERM like Ctrl-C so the finally block can release GPU workers.
    previous_handler = signal.getsignal(signal.SIGTERM)

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    process = None
    with tempfile.TemporaryDirectory(prefix="search-post-edit-") as directory, log_path.open("w") as log:
        config_path = Path(directory) / "serve.yaml"
        # JSON is valid YAML and preserves nested vLLM configuration values.
        config_path.write_text(json.dumps(options), encoding="utf-8")
        try:
            signal.signal(signal.SIGTERM, terminate)
            process = subprocess.Popen(
                [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
                 "--config", str(config_path)],
                stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True,
            )
            print(f"Starting vLLM at {base_url}; log: {log_path}", flush=True)
            _wait_ready(process, base_url, model_path, api_key, startup_timeout, log_path)
            print("vLLM is ready", flush=True)
            yield base_url
        finally:
            try:
                if process is not None:
                    _stop_server(process)
            finally:
                signal.signal(signal.SIGTERM, previous_handler)
