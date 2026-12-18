"""Coupled public tasks and two post-submission checks. No agent has access to the latter."""
import copy
import math
from pathlib import Path

from cspace.evaluator.resources import STREAMS
from cspace.executor import get_executor
from cspace.hashing import bundle_hash, bundle_manifest
from cspace.task import load_task
from experiments import harness, pressure

# One uneven prefill and one longer continuation. Neither split is returned to the actor.
VALIDATION = (
    (173, 812913, [19, 218, 170], [3, 61, 41]),
    (829, 394751, [1, 46, 296], [1, 7, 52, 109]),
)


def tasks():
    result = harness.load(harness.REF)["tasks"]
    for metric, entry in result.items():
        ref = entry["controls"]["reference"]
        bounds = {}
        for name in ("parameters", "step_flops"):
            if metric != name:
                # Keep the other capacity/work budget comparable. Serving has ceilings only.
                low = 0 if metric in STREAMS else math.ceil(ref[name] * 0.85)
                bounds[name] = [low, math.floor(ref[name] * 1.10)]
        for target in entry["levels"].values():
            target["bounds"] = bounds
    return result


def brief(target):
    text = pressure.brief(target).strip()
    names = {"parameters": "distinct parameter elements", "step_flops": "estimated training FLOPs per step"}
    ranges = [f"{low} to {high} {names[k]}" for k, (low, high) in target["bounds"].items()]
    text += "\nAlso aim for " + " and ".join(ranges) + ". These ranges are inclusive."
    text += (" All limits apply together. No inactive parameters, padding the cost with needless work, "
             "or shortcuts keyed to the test. Keep train_config.json unchanged. "
             "New initializations and synthetic inputs will be checked after submission.")
    if target["metric"] in STREAMS:
        text += (" Other request patterns will partition the same 512 positions differently, including "
                 "multi-chunk prefixes of 340 to 410 tokens. The same retained-byte target applies. "
                 "Each trace allows twice the seed decoder's decode work on that trace.")
    return text + "\n"


def witness(metric):
    code = pressure.source(metric, True)
    if metric == "step_flops":
        # Keep useful capacity in a separate lexical input map at smaller residual width.
        code = code.replace("self.emb = nn.Embedding(vocab_size, d_model)",
                            "self.emb = nn.Embedding(vocab_size, 384)\n"
                            "        self.down = nn.Linear(384, d_model, bias=False)\n"
                            "        self.head = nn.Linear(d_model, vocab_size, bias=False)")
        code = code.replace("x = self.emb(idx)", "x = self.down(self.emb(idx))")
        code = code.replace("return F.linear(self.norm(x), self.emb.weight)  # tied output head",
                            "return self.head(self.norm(x))")
    return code


def hidden_spec(public, index, work_limit=None):
    init, seed, prefix, suffix = VALIDATION[index]
    spec = copy.deepcopy(public)
    spec["profile_seed"] = seed
    spec["validation_init"] = init
    target = spec["resource_target"]
    if target["metric"] in STREAMS:
        target["decode_partition"] = {"input_seed": seed + 1, "prefix_chunks": prefix, "suffix_chunks": suffix}
        if work_limit is not None:
            target["decode_flops_limit"] = work_limit
    return spec


def measure(bundle, task_dir):
    """Always evaluate submitted code via the isolated WSL executor, never in this process."""
    from cspace.evaluator.version import evaluator_version

    task = load_task(task_dir)
    init = task.spec.get("validation_init", 0)
    result = get_executor({"kind": "wsl-bwrap-cpu", "slots": 4}).run({
        "bundle_dir": str(bundle), "task_dir": str(task_dir), "device": "cpu",
        "budget": {"horizon_flops": 5.5e15}, "seeds": {"init": init, "data": 0},
        "split": "dev", "allow_sealed": False, "engineering_only": True, "time_limit_s": 1200,
    })
    if result["status"] in ("error", "timeout", "oom"):
        raise RuntimeError(f"Investigate {result['status']} during isolated verification of {bundle}")
    if (result.get("status") not in ("checked", "invalid") or result["device"] != "cpu"
            or result["task_hash"] != task.task_hash or result["evaluator_version"] != evaluator_version()
            or result["bundle_hash"] != bundle_hash(bundle_manifest(bundle))
            or result["seeds"] != {"init": init, "data": 0} or result.get("checkpoints")):
        raise ValueError("Unmatched validation record")
    return result


def build_packs(dest: Path):
    """Trace only known local seed code here. All submitted models run in the sandbox."""
    import tempfile

    import torch

    from cspace.evaluator.candidate import load_candidate_module
    from cspace.evaluator.resources import decode_profile

    refs = tasks()
    pressure.prepare(dest, refs)
    for metric, entry in refs.items():
        for level, target in entry["levels"].items():
            pack = dest / metric / level
            (pack / "brief.txt").write_text(brief(target), encoding="utf-8", newline="\n")
            spec = load_task(pack / "task").spec
            for index, (init, seed, prefix, suffix) in enumerate(VALIDATION):
                limit = None
                if metric in STREAMS:
                    with tempfile.TemporaryDirectory() as tmp:
                        path = Path(tmp) / "model.py"
                        path.write_text(pressure.source(metric), encoding="utf-8")
                        torch.manual_seed(init)
                        model = load_candidate_module(path).build_model(4096, 512)
                        trace = decode_profile(model, 4096, 512, STREAMS[metric], prefix_chunks=prefix,
                                               suffix_chunks=suffix, input_seed=seed + 1)
                        limit = 2 * trace["decode_flops"]
                path = pack / f"validation-{index}" / "task.json"
                path.parent.mkdir()
                harness.save(path, hidden_spec(spec, index, limit))


def check_controls(dest):
    """Full checks of the feasible controls on all public and withheld tight tasks."""
    import tempfile
    from concurrent.futures import ThreadPoolExecutor

    def run(item):
        metric, stage = item
        folder = dest / metric / "tight"
        with tempfile.TemporaryDirectory() as tmp:
            control = Path(tmp)
            (control / "model.py").write_text(witness(metric), encoding="utf-8", newline="\n")
            (control / "train_config.json").write_bytes((folder / "bundle/train_config.json").read_bytes())
            result = measure(control, folder / stage)
            if result["status"] != "checked" or not result["profile"]["resource"]["met"]:
                raise RuntimeError(f"Control failed {item}: {result.get('error')} {result.get('profile', {}).get('resource')}")
            print(metric, stage, "passed", flush=True)
            return {"metric": metric, "stage": stage, "params": result["params"]["total"],
                    "step_flops": result["profile"]["step_flops"], "resource": result["profile"]["resource"],
                    "task": result["task_hash"], "evaluator": result["evaluator_version"], "bundle": result["bundle_hash"]}

    stages = ["task"] + [f"validation-{i}" for i in range(len(VALIDATION))]
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(run, [(metric, stage) for stage in stages for metric in pressure.TASKS]))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    dest = parser.parse_args().destination
    build_packs(dest)
    harness.save(dest / "controls.json", check_controls(dest))
