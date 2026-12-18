"""Stock Pi CLI adapter for isolated engineering workers, using the campaign evaluator."""

import json
import os
import subprocess
import tempfile
import threading
import time
from pathlib import PureWindowsPath

import jsonschema

from ..evaluator.runner import scrubbed_env
from ..paths import ROOT
from .llm import LLMError, ToolCall, _usage
from .protocol import (
    TERRA,
    TERRA_COMPACT_AT,
    TERRA_CONTEXT,
    TERRA_MAX_OUTPUT,
    TERRA_STANDARD_INPUT,
)

VERSION = "1.10.0"
BRIDGE = ROOT / "tools/pi/bridge.py"
MCP = {"record_hypothesis", "profile_model", "run_checks", "submit_experiment"}
LIMIT = 16 << 20


def command():
    runtime = os.environ["CSPACE_PI_HOME"]
    venv = os.environ["CSPACE_WSL_VENV"]
    node = os.environ["CSPACE_PI_NODE"]
    file = PureWindowsPath(BRIDGE.resolve())
    path = "/mnt/" + file.drive[0].lower() + "/" + "/".join(file.parts[1:])
    return [
        "wsl.exe", "-d", "Ubuntu", "--exec", "/usr/bin/bwrap", "--die-with-parent", "--new-session",
        "--unshare-all", "--unshare-user", "--disable-userns", "--clearenv", "--ro-bind", "/usr", "/usr",
        "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        "--dev", "/dev", "--proc", "/proc", "--size", str(512 << 20), "--tmpfs", "/tmp",
        "--size", str(256 << 20), "--tmpfs", "/work", "--chdir", "/work",
        "--ro-bind", venv, "/venv", "--tmpfs", "/venv/lib/python3.12/site-packages/cspace",
        "--ro-bind", runtime + "/node_modules", "/pi/node_modules",
        "--ro-bind", node, "/opt/node", "--ro-bind", path, "/bridge.py",
        "--setenv", "HOME", "/tmp/home", "--setenv", "PATH", "/opt:/venv/bin:/usr/bin",
        "--setenv", "CUDA_VISIBLE_DEVICES", "-1", "--setenv", "OMP_NUM_THREADS", "1",
        "--setenv", "OPENBLAS_NUM_THREADS", "1", "--setenv", "MKL_NUM_THREADS", "1",
        "--setenv", "LANG", "C.UTF-8", "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
        "/usr/bin/timeout", "-k", "10", "5400", "/usr/bin/python3", "-I", "-B", "/bridge.py",
    ]


def sandbox(init, handle):
    """One new namespace and ephemeral scratch volume per invocation. No model keys inside."""
    with tempfile.TemporaryFile() as errors:
        with subprocess.Popen(command(), env=scrubbed_env(), stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=errors) as proc:
            def send(obj):
                proc.stdin.write(json.dumps(obj, ensure_ascii=True).encode() + b"\n")
                proc.stdin.flush()

            watchdog = threading.Timer(5450, proc.kill)
            watchdog.daemon = True
            watchdog.start()
            try:
                send(init)
                while line := proc.stdout.readline(LIMIT + 1):
                    if len(line) > LIMIT:
                        raise ValueError("Oversized Pi bridge frame")
                    kind, body = json.loads(line)
                    if kind not in ("event", "responses", "tool"):
                        raise ValueError("Invalid Pi bridge frame")
                    result = handle(kind, body)
                    if kind != "event":
                        send({"data": result})
                if proc.wait():
                    errors.seek(0)
                    raise RuntimeError("Pi process failed: " + errors.read(1800).decode(errors="replace"))
            finally:
                watchdog.cancel()
                if proc.poll() is None:
                    proc.kill()


def init_session(worker, messages, tools):
    if (not worker.c.engineering or worker.cfg["executor"]["kind"] != "wsl-bwrap-cpu"
            or worker.cfg["condition"] != "ordinary" or worker.cfg["harness_version"] != VERSION
            or worker.cfg["model_snapshot"] != TERRA or worker.cfg["reasoning_effort"] != "high"):
        raise ValueError("Pi requires the pinned ordinary CPU-only WSL configuration")
    specs = []
    for tool in tools:
        fn = tool["function"]
        if fn["name"] in allowed_tools(worker):
            desc = fn["description"]
            if fn["name"] == "run_checks":
                desc = "Check current model.py or ablation.py with train_config.json in /work."
            specs.append({"name": fn["name"], "description": desc, "inputSchema": fn["parameters"]})
    if {s["name"] for s in specs} != allowed_tools(worker):
        raise ValueError("Incomplete MCP contract")
    return {
        "model": {"id": TERRA, "name": TERRA, "reasoning": True, "input": ["text"],
                  "contextWindow": TERRA_COMPACT_AT + 16384, "maxTokens": TERRA_MAX_OUTPUT},
        "brief": "\n\n".join(m["content"] for m in messages),
        "files": {"model.py": worker.workspace.base, "train_config.json": json.dumps(worker.workspace.base_recipe)},
        "tools": specs,
    }


def allowed_tools(worker):
    return MCP | {"record_analysis"} if worker.cfg.get("pressure_arm") else MCP


def dispatch(worker, body):
    """Mirror only the declared model files. Submission rechecks current bytes against passing drafts."""
    name, args, files = body["name"], body["args"], body["files"]
    if name not in allowed_tools(worker) or worker.finished:
        return "ERROR: unavailable tool"
    try:
        jsonschema.validate(args, worker.schemas[name])
        if (worker.cfg.get("pressure_arm") and name != "record_analysis"
                and (not worker.job.initial_analysis or worker.job.initial_analysis["turn"] >= worker.turn)):
            return "ERROR: record_analysis must succeed on a prior turn."
        if name in ("run_checks", "submit_experiment"):
            if not worker.job.proposal:
                return "ERROR: record_hypothesis first."
            recipe = json.loads(files["train_config.json"])
            if worker.cfg.get("pressure_arm") and recipe != worker.workspace.base_recipe:
                return "ERROR: restore the supplied train_config.json for this comparison."
            targets = ["main"]
            if args.get("target") == "ablation" or args.get("include_ablation"):
                targets.append("ablation")
            for target in targets:
                content = files["model.py" if target == "main" else "ablation.py"]
                if not isinstance(content, str) or len(content.encode()) > 262144:
                    return "ERROR: invalid model file."
                data = {"target": target, "model_py": content}
                if target == "main":
                    data["train_config"] = recipe
                written = worker._dispatch(ToolCall("sync", "write_model", json.dumps(data)))
                if written.startswith("ERROR"):
                    return written
        reply = worker._handle(ToolCall("mcp", name, json.dumps(args)))
        if name == "record_hypothesis" and reply.startswith("Hypothesis locked"):
            reply = reply.replace("with write_model or edit_model", "in /work/model.py")
        return reply
    except (KeyError, TypeError, ValueError, jsonschema.ValidationError) as exc:
        return "ERROR: " + str(exc)[:300]


def request(payload):
    """Never accept a URL, key, storage choice, file, remote tool or model override from the sandbox."""
    if payload["model"] != TERRA or not isinstance(payload["input"], list):
        raise ValueError("Wrong model or input")
    for item in payload["input"]:
        if item.get("type", "message") not in ("message", "function_call", "function_call_output", "reasoning"):
            raise ValueError("Unsupported input item")
        content = item.get("content", item.get("output"))
        if isinstance(content, list) and any(c.get("type") not in ("input_text", "output_text") for c in content):
            raise ValueError("Only text content is allowed")
    tools = payload.get("tools", [])
    if any(tool.get("type") != "function" for tool in tools):
        raise ValueError("Only local function tools are allowed")
    params = {"model": TERRA, "input": payload["input"], "reasoning": {"effort": "high", "context": TERRA_CONTEXT}}
    if "instructions" in payload:
        params["instructions"] = payload["instructions"]
    if tools:
        params.update(tools=[{**t, "strict": False} for t in tools], parallel_tool_calls=False)
    return params


def generate(worker, payload):
    if worker.finished:
        return []
    if worker.turn >= worker.cfg["max_turns"]:
        raise LLMError("Pi model turn limit reached")
    params = request(payload)
    if not worker.turn:
        required = {"read", "bash", "write", "edit"} | {"mcp__research__" + name for name in allowed_tools(worker)}
        if not required <= {t["name"] for t in params.get("tools", [])}:
            raise LLMError("Pi did not expose every required tool")
    if worker.cfg.get("pressure_arm") and not worker.job.initial_analysis:
        # The whole starting model is inline. No shell or editing until the matched first step.
        params["tools"] = [t for t in params["tools"] if t["name"] == "mcp__research__record_analysis"]
        params["tool_choice"] = {"type": "function", "name": "mcp__research__record_analysis"}
    api = worker.llm.client.responses
    if api.input_tokens.count(**params).input_tokens > TERRA_STANDARD_INPUT:
        raise LLMError("Pi exceeded standard input window")
    worker.turn += 1
    start = time.time()
    events = []
    with api.create(**params, max_output_tokens=TERRA_MAX_OUTPUT, store=False, stream=True,
                    include=["reasoning.encrypted_content"]) as stream:
        for event in stream:
            events.append(event.model_dump_json(exclude_unset=True, warnings=False))
            if event.type in ("response.completed", "response.incomplete"):
                r = event.response
                worker._charge(_usage(r.model, r.usage, start, r.status))
                if r.model != TERRA:
                    raise LLMError("Returned model mismatch")
                return events
    raise LLMError("Pi provider stream ended without usage")


def run_agent(worker, messages, tools):
    init = init_session(worker, messages, tools)
    trajectory = []
    worker.job.tool_schema = worker.c.archive.put_bytes(json.dumps(init["tools"]).encode())

    def checkpoint():
        worker.job.trajectory = worker.c.archive.put_bytes(json.dumps(trajectory).encode())
        if worker.finished:
            transcript = messages + [{"role": "tool", "content": json.dumps(e)} for e in trajectory]
            worker.job.transcript = worker.c.archive.put_bytes(json.dumps(transcript).encode())
        worker.c.save_job(worker.job)

    def handle(kind, value):
        if kind == "responses":
            result = generate(worker, value)
            worker.c.save_job(worker.job)
            return result
        if kind == "tool":
            text = dispatch(worker, value)
            trajectory.append({"type": "official", "turn": worker.turn, "name": value["name"],
                               "args": value["args"], "result": text})
            checkpoint()
            return {"text": text, "finished": worker.finished}
        trajectory.append(value)
        if value.get("type") in ("tool_execution_start", "tool_execution_end", "auto_compaction_end"):
            checkpoint()

    try:
        sandbox(init, handle)
        if not worker.finished:
            error = next((e.get("error") for e in reversed(trajectory) if e.get("error")), None)
            worker.job.error = str(error or "Pi ended without submission")[:500]
            raise LLMError(worker.job.error)
    except LLMError:
        raise
    except Exception as exc:
        # API exceptions can include request details. Keep secrets off disk and out of agent tools.
        if type(exc).__module__.startswith(("openai", "httpx")):
            raise LLMError(f"Pi API {type(exc).__name__} {getattr(exc, 'status_code', '')} "
                           f"{getattr(exc, 'code', '')} {getattr(exc, 'param', '')}") from None
        raise LLMError(f"{type(exc).__name__}: {str(exc)[:1200]}") from exc
    finally:
        worker.job.trajectory = worker.c.archive.put_bytes(json.dumps(trajectory).encode())
        messages.extend({"role": "tool", "content": json.dumps(e)} for e in trajectory)
