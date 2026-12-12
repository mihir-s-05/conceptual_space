"""Use upstream mini-SWE-agent's DefaultAgent with the campaign's research tools."""

import json
import os
from copy import copy
from dataclasses import asdict
from tempfile import TemporaryDirectory

from .llm import ToolCall
from .protocol import MINI_VERSION


def _load_mini():
    # Upstream reads a user .env and prints a banner at import. Keep CLI output
    # machine-readable and prevent workstation settings from changing a campaign.
    with TemporaryDirectory() as empty:
        settings = {"MSWEA_GLOBAL_CONFIG_DIR": empty, "MSWEA_SILENT_STARTUP": "1"}
        previous = {k: os.environ.get(k) for k in settings}
        os.environ.update(settings)
        try:
            from minisweagent import __version__
            from minisweagent.agents.default import DefaultAgent
            return DefaultAgent, __version__
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


DefaultAgent, VERSION = _load_mini()


def check_version(config):
    if VERSION != config.get("harness_version") or VERSION != MINI_VERSION:
        raise ValueError(f"mini-SWE-agent {VERSION} does not match the campaign and project pins")


def _history(messages):
    """Strip mini metadata while preserving native Responses items for the next call."""
    for message in messages:
        if message["role"] == "exit":
            continue
        if "extra" in message:
            message = copy(message)
            del message["extra"]
        yield message


class ResearchModel:
    def __init__(self, worker, tools):
        self.worker = worker
        self.tools = tools

    def get_template_vars(self):
        return {}

    def serialize(self):
        cfg = self.worker.cfg
        settings = {k: cfg[k] for k in ("reasoning_effort", "reasoning_context", "max_output_tokens",
                                        "compact_threshold") if k in cfg}
        return {"info": {"config": {"model": cfg.get("model_snapshot") or cfg["model"], **settings}}}

    def format_message(self, **kwargs):
        return kwargs

    def query(self, messages):
        reply = self.worker.query(list(_history(messages)), self.tools)
        reply.raw_message["extra"] = {"actions": [asdict(call) for call in reply.tool_calls], "usage": reply.usage}
        return reply.raw_message

    def format_observation_messages(self, message, outputs, template_vars=None):
        if not outputs:
            return [{"role": "user", "content": "Respond with a tool call."}]
        observations = [out for out in outputs if out]
        if self.worker.finished:
            status = "Submitted" if self.worker.job.final_candidate_id else "NoSubmission"
            observations.append({"role": "exit", "content": self.worker.job.status,
                                 "extra": {"exit_status": status,
                                           "submission": self.worker.job.final_candidate_id}})
        return observations


class ResearchEnvironment:
    """Dispatch through the existing schema and phase checks. No command runner."""

    def __init__(self, worker):
        self.worker = worker

    def get_template_vars(self):
        return {}

    def serialize(self):
        cfg = self.worker.cfg
        return {"info": {"config": {"environment": "cspace", "tool_schema": self.worker.job.tool_schema,
                                    "workflow": cfg.get("workflow", "direct"),
                                    "max_checks": cfg.get("max_checks") if self.worker.workspace else None}}}

    def execute(self, action, cwd=""):
        if self.worker.finished:
            return {}
        call = ToolCall(**action)
        return {"role": "tool", "tool_call_id": call.id, "content": self.worker._handle(call)}


def run_agent(worker, messages, tools):
    check_version(worker.cfg)
    if not worker.seed_only:
        raise ValueError("mini requires an independent seed job")
    # Only render the two placeholders. Seed code and task text can contain
    # literal Jinja expressions and must reach the model byte-for-byte.
    agent = DefaultAgent(ResearchModel(worker, tools), ResearchEnvironment(worker),
                         system_template="{{ system }}", instance_template="{{ task }}",
                         step_limit=int(worker.cfg["max_turns"]), cost_limit=0)
    try:
        agent.run(task=messages[1]["content"], system=messages[0]["content"])
    finally:
        messages[:] = _history(agent.messages)
        trajectory = agent.serialize()
        worker.job.trajectory = worker.c.archive.put_bytes(json.dumps(trajectory).encode("utf-8"))
