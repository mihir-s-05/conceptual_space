"""Runs INSIDE the disconnected worker. The only upstream channel is framed stdio.

The outer process treats every byte as untrusted, fixes the Responses endpoint
and model, owns budgets, and evaluates source in an independent sandbox.
"""

import json
import os
import resource
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

LIMIT = 16 << 20
lock = threading.Lock()


def emit(kind, value):
    with lock:
        print(json.dumps([kind, value], ensure_ascii=True), flush=True)


def upstream(kind, data):
    emit(kind, data)
    answer = json.loads(sys.stdin.readline())
    if "error" in answer:
        raise ValueError(answer["error"])
    return answer["data"]


def read_file(name):
    with open(name, "rb") as f:
        contents = f.read(262145)
    if len(contents) > 262144:
        raise ValueError("file exceeds 256 KiB")
    return contents.decode("utf-8")


class Relay(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_body(self, status, content, mime="application/json"):
        body = content.encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length", -1))
            if not 0 < size <= LIMIT:
                raise ValueError("invalid request length")
            body = json.loads(self.rfile.read(size))
            if self.path == "/v1/responses":
                # A CLI continuation can race SIGTERM after the final MCP response.
                if self.server.finished.is_set():
                    return self.send_body(200, "data: [DONE]\n\n", "text/event-stream")
                events = upstream("responses", body)
                stream = "".join("data: " + item + "\n\n" for item in events)
                return self.send_body(200, stream + "data: [DONE]\n\n", "text/event-stream")
            if self.path == "/mcp":
                return self.mcp(body)
            self.send_error(404)
        except Exception as exc:
            self.send_body(400, json.dumps({"error": {"message": str(exc)[:400]}}))

    def mcp(self, body):
        method = body["method"]
        if "id" not in body:
            return self.send_body(202, "")
        response = {"jsonrpc": "2.0", "id": body["id"]}
        if method == "initialize":
            response["result"] = {
                "protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
                "serverInfo": {"name": "research", "version": "1.0.0"},
            }
        elif method == "tools/list":
            response["result"] = {"tools": self.server.tools}
        elif method == "tools/call":
            params = body["params"]
            try:
                name, args = params["name"], params.get("arguments", {})
                files = {}
                if name in ("run_checks", "submit_experiment"):
                    files["train_config.json"] = read_file("train_config.json")
                    files["model.py"] = read_file("model.py")
                    if args.get("target") == "ablation" or args.get("include_ablation"):
                        files["ablation.py"] = read_file("ablation.py")
                info = upstream("tool", {"name": name, "args": args, "files": files})
                text = info["text"]
                if info["finished"]:
                    self.server.finished.set()
            except Exception as exc:
                text = "ERROR: " + str(exc)[:500]
            response["result"] = {"content": [{"type": "text", "text": text}], "isError": text.startswith("ERROR:")}
        elif method == "ping":
            response["result"] = {}
        else:
            response["error"] = {"code": -32601, "message": "Unknown method"}
        self.send_body(200, json.dumps(response))


def main():
    init = json.loads(sys.stdin.readline())
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (128 << 20, 128 << 20))
    home = Path("/tmp/home/.pi/agent")
    home.mkdir(parents=True)
    for key in ("model.py", "train_config.json"):
        Path(key).write_text(init["files"][key], encoding="utf-8")
    Path("brief.txt").write_text(init["brief"], encoding="utf-8")
    server = HTTPServer(("127.0.0.1", 0), Relay)
    server.tools = init["tools"]
    server.finished = threading.Event()
    base = f"http://127.0.0.1:{server.server_port}"
    provider = {"baseUrl": base + "/v1", "api": "openai-responses", "apiKey": "offline-bridge",
                "models": [init["model"]]}
    configs = {
        "models": {"providers": {"research": provider}},
        "settings": {"retry": {"enabled": False}, "compaction": {"enabled": True, "reserveTokens": 16384}},
        "mcp": {"mcpServers": {"research": {"url": base + "/mcp", "exposure": "direct", "timeout": 1900}}},
    }
    for key, value in configs.items():
        (home / (key + ".json")).write_text(json.dumps(value), encoding="utf-8")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    cmd = ["/pi/node_modules/.bin/pi", "--mode", "json", "--no-session", "--offline", "--no-approve",
           "--no-skills", "--no-context-files", "--no-prompt-templates",
           "--provider", "research", "--model", init["model"]["id"], "--thinking", "high", "--", init["brief"]]
    with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True) as pi:
        def stop_on_freeze():
            server.finished.wait()
            if pi.poll() is None:
                pi.terminate()
        threading.Thread(target=stop_on_freeze, daemon=True).start()
        for line in pi.stdout:
            event = json.loads(line)
            if event.get("type") in ("tool_execution_start", "tool_execution_end", "auto_compaction_start",
                                      "auto_compaction_end", "message_end", "agent_end"):
                if event["type"] == "agent_end":
                    event = {"type": "agent_end"}
                if event["type"] == "message_end":
                    msg = event["message"]
                    if msg.get("role") != "assistant":
                        continue
                    # Never persist encrypted reasoning or opaque provider metadata as transcript text.
                    event = {"type": "message_end", "stop": msg.get("stopReason"),
                             "error": msg.get("errorMessage"), "text": [
                                 c["text"] for c in msg.get("content", []) if c["type"] == "text"]}
                emit("event", event)
        if pi.wait() and not server.finished.is_set():
            raise SystemExit(pi.returncode)


if __name__ == "__main__":
    main()
