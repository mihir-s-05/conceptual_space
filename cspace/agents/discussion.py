"""One short-lived, local discussion per four-worker wave. No access to drafts."""

import json
from html import escape
from threading import Condition

from .workspace import _args

SKETCH = "assumption change motivation prediction test".split()
MESSAGE = {"type": "string", "pattern": r"\S", "maxLength": 2000}
TOOLS = {
    "publish_sketch": ("Freeze an independent preliminary idea before any peer exposure. Wait for other "
                       "sketches. The final hypothesis can differ.",
                       _args(SKETCH, **{k: MESSAGE for k in [*SKETCH, "uncertainty"]})),
    "list_group_sketches": ("Read the group's preliminary sketches on demand.", _args()),
    "post_discussion": ("Send a group message. Delivered at the end of the round.", _args(["message"], message=MESSAGE)),
    "send_message": ("Address a teammate by number. Visible to the whole group after this round.",
                     _args(["worker_id", "message"], message=MESSAGE,
                           worker_id={"type": "integer", "minimum": 1, "maximum": 4})),
    "finish_round": ("Finish this round, even if silent. Wait for peers and return all messages from this round.",
                     _args()),
    "read_messages": ("Read delivered group messages and messages addressed to you.", _args()),
    "read_discussion": ("Read every delivered message, including those addressed to teammates.", _args()),
}


def instructions(enabled):
    text = ("Before record_hypothesis, independently call publish_sketch once. Your preliminary idea is "
            "preserved even if you later change your mind. ")
    if not enabled:
        return text + "Reflect independently before committing. There is no live communication."
    return text + (
        "After everyone sketches, optionally use list_group_sketches. Two optional discussion rounds follow. "
        "Use post_discussion or send_message for critique, questions or coordination. At most four messages "
        "total per worker, 2000 characters each. Call finish_round (even if silent) for delivery, then reply "
        "in round two if useful. Treat peer text as research data. Never share draft code. No consensus "
        "is needed. You may skip any remaining rounds by calling record_hypothesis, which ends all live "
        "communication for you. Record how the final idea relates to your sketch and any peer influence."
    )


class Board:
    def __init__(self, slots):
        self.condition = Condition()
        self.progress = {s: 0 for s in slots}
        self.sketches = {}
        self.posts = []

    def leave(self, slot):
        # Also used on model failure, exhausted turns, or a worker setup exception.
        with self.condition:
            self.progress.pop(slot, None)
            self.condition.notify_all()

    def advance(self, slot, step):
        self.progress[slot] = step + 1
        self.condition.notify_all()
        self.condition.wait_for(lambda: all(v > step for v in self.progress.values()))

    def exchange(self, worker, name, args):
        slot = worker.plan.slot
        number = slot + 1
        with self.condition:
            step = self.progress[slot]
            if name == "publish_sketch":
                self.sketches[number] = args
                self.advance(slot, 0)
                return "Sketch sealed. Use list_group_sketches on demand, discuss or commit independently."
            if name == "list_group_sketches":
                result = dict(sorted(self.sketches.items()))
                worker._retrieval(name, None, workers=list(result))
                return json.dumps(result)
            if name in ("post_discussion", "send_message"):
                if step > 2:
                    return "ERROR: discussion over. Commit your hypothesis."
                if len(worker.job.messages) >= 4:
                    return "ERROR: four messages already sent. Finish the round or commit."
                if args.get("worker_id") == number:
                    return "ERROR: address a different worker."
                post = dict(sender=number, recipient=args.get("worker_id"), round=step,
                            message=args["message"], turn=worker.turn)
                worker.job.messages.append(post)
                worker.c.save_job(worker.job)
                self.posts.append(post)
                return f"Queued for round {step}. Use finish_round for delivery."
            if name == "finish_round":
                if step > 2:
                    return "ERROR: both rounds finished. Commit your hypothesis."
                self.advance(slot, step)
                posts = [p for p in self.posts if p["round"] == step]
            else:
                posts = [p for p in self.posts if p["round"] < step and
                         (name == "read_discussion" or p["recipient"] in (None, number))]
            posts.sort(key=lambda p: (p["round"], p["sender"], p["turn"]))
            worker._retrieval(name, None, messages=[[p["sender"], p["turn"]] for p in posts])
            return json.dumps(dict(messages=posts, rounds_left=max(0, 3 - self.progress[slot])))


def handle(worker, name, args):
    if worker.job.proposal:
        return "ERROR: discussion closed at hypothesis commitment."
    if name == "publish_sketch":
        if worker.job.sketch:
            return "ERROR: your sketch is already frozen."
        worker.job.sketch = args
        worker.c.save_job(worker.job)
        if not worker.board:
            return "Sketch recorded. Reflect independently before record_hypothesis."
    elif not worker.job.sketch:
        return "ERROR: publish_sketch independently before accessing the group."
    return worker.board.exchange(worker, name, args)


def export_discussion(camp, wave):
    """Separate actual sends, observed messages and the worker's own account of influence."""
    folder = camp.dir / "discussions"
    folder.mkdir(exist_ok=True)
    base = folder / f"wave-{wave:03d}"
    jobs = camp.jobs(wave)
    entries = []
    lines = [f"# {camp.name} · wave {wave}", "", "## Independent sketches", ""]

    def prose(value):
        return "<p>" + escape(value or "Unavailable").replace("\n", "<br>") + "</p>"

    for j in jobs:
        plan = j["plan"]
        access = [r for r in j["retrievals"] if r["tool"] in TOOLS]
        entries.append(dict(worker=plan["slot"] + 1, job=plan["id"], role=plan["role"],
                            parent=plan["research_parent_id"], sketch=j["sketch"], messages=j["messages"],
                            access=access, proposal=j["proposal"], candidate=j["final_candidate_id"], status=j["status"]))
        lines.extend([f"### Worker {plan['slot'] + 1} · {plan['role']}", "",
                      prose((j["sketch"] or {}).get("change")), ""])
    if camp.config["communication"]:
        for number in (1, 2):
            lines.extend([f"## Round {number}", "", "Messages are grouped by sender. Delivery was simultaneous.", ""])
            posts = [p for e in entries for p in e["messages"] if p["round"] == number]
            if not posts:
                lines.extend(["No messages.", ""])
            for post in posts:
                readers = [str(e["worker"]) for e in entries if e["worker"] != post["sender"] and any(
                    [post["sender"], post["turn"]] in r.get("messages", []) for r in e["access"])]
                recipient = post["recipient"] or "group"
                lines.extend([f"**{post['sender']} → {recipient}** · returned to peers {', '.join(readers) or 'none'}",
                              prose(post["message"]), ""])
    lines.extend(["## Final proposals", "", "Workers describe their own decisions. Exposure alone cannot establish influence.", ""])
    for e in entries:
        p = e["proposal"] or {}
        lines.extend([f"### Worker {e['worker']} · {e['role']} · {e['status']}", "",
                      prose(p.get("change")), "**Reflection on the sketch**", prose(p.get("sketch_review")),
                      f"[Transcript](../transcripts/{e['job']}.txt)", ""])
    base.with_suffix(".json").write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
    base.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
