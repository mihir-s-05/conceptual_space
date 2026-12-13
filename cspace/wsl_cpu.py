"""Run generated research code on CPU inside a Bubblewrap sandbox on WSL."""

import json
import os
import subprocess
from pathlib import Path

from .evaluator.runner import scrubbed_env
from .evaluator.version import evaluator_version
from .executor import Executor, pack_request, register_executor


@register_executor
class SandboxCPU(Executor):
    kind = "wsl-bwrap-cpu"

    def _execute(self, request, timeout_s):
        if not request["engineering_only"] or request["device"] != "cpu" or request["allow_sealed"]:
            raise ValueError("WSL sandbox only accepts CPU engineering checks")
        venv = os.environ["CSPACE_WSL_VENV"]
        wsl = ["wsl.exe", "-d", "Ubuntu", "--exec"]
        manifest = str(Path(request["task_dir"]).resolve() / "task.json")
        task = subprocess.check_output([*wsl, "wslpath", "-a", manifest], text=True, env=scrubbed_env()).strip()
        command = [
            *wsl, "/usr/bin/bwrap", "--die-with-parent", "--unshare-all", "--new-session",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
            "--ro-bind", venv, "/venv", "--ro-bind", task, "/task/task.json", "--chdir", "/tmp",
            "--clearenv", "--setenv", "PATH", "/venv/bin:/usr/bin", "--setenv", "HOME", "/tmp",
            "--setenv", "CUDA_VISIBLE_DEVICES", "-1", "--setenv", "OMP_NUM_THREADS", "1",
            "--setenv", "MKL_NUM_THREADS", "1", "--setenv", "OPENBLAS_NUM_THREADS", "1",
            "--", "/venv/bin/python", "-c",
            "import json,sys; from cspace.executor import execute_packed; "
            "print(json.dumps(execute_packed(json.load(sys.stdin),'/task')))",
        ]
        out = subprocess.run(command, input=json.dumps(pack_request(request)).encode(), env=scrubbed_env(),
                             capture_output=True, timeout=timeout_s + 30)
        if out.returncode:
            raise RuntimeError(out.stderr.decode(errors="replace")[:600])
        result = json.loads(out.stdout)
        if result.get("device", "cpu") != "cpu" or result.get("evaluator_version", evaluator_version()) != evaluator_version():
            raise RuntimeError("Unexpected WSL evaluator version or device")
        return result
