import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

from gemma4_e4b_npu.config import (
    FLM_NAME,
    HOST,
    MIN_DRIVER,
    PORT,
    TAG,
    WEIGHT_FILES,
)
from gemma4_e4b_npu import npu


def find_exe():
    override = os.environ.get("FLM_EXE")
    if override and Path(override).is_file():
        return Path(override)

    on_path = shutil.which("flm")
    if on_path:
        return Path(on_path)

    for candidate in (
        Path(r"C:\Program Files\flm\flm.exe"),
        Path(r"C:\Program Files (x86)\flm\flm.exe"),
    ):
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "flm.exe not found. Install FastFlowLM: https://fastflowlm.com"
    )


def model_dir():
    root = Path(os.environ.get("FLM_MODEL_PATH") or (Path.home() / ".flm"))
    return root / "models" / FLM_NAME


def weight_status():
    root = model_dir()
    files = {}
    for name in WEIGHT_FILES:
        path = root / name
        ok = path.is_file()
        files[name] = {
            "path": str(path),
            "present": ok,
            "bytes": path.stat().st_size if ok else 0,
        }
    return files


def weights_ready():
    return all(f["present"] and f["bytes"] > 0 for f in weight_status().values())


def _cmd(*args):
    return [str(find_exe()), *args]


def pull():
    return subprocess.call(_cmd("pull", TAG))


def serve(host, port, ctx_len, pmode, q_len):
    if not weights_ready():
        raise FileNotFoundError("Gemma 4 E4B weights missing. Run: gemma4-e4b-npu pull")
    return subprocess.call(
        _cmd(
            "serve",
            TAG,
            "--host",
            host,
            "--port",
            str(port),
            "--pmode",
            pmode,
            "--ctx-len",
            str(ctx_len),
            "--q-len",
            str(q_len),
        )
    )


def run(ctx_len, pmode):
    if not weights_ready():
        raise FileNotFoundError("Gemma 4 E4B weights missing. Run: gemma4-e4b-npu pull")
    return subprocess.call(
        _cmd("run", TAG, "--pmode", pmode, "--ctx-len", str(ctx_len))
    )


def _server_up(host, port):
    req = urllib.request.Request(
        f"http://{host}:{port}/v1/models",
        headers={"Authorization": "Bearer flm"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            json.loads(resp.read().decode("utf-8") or "{}")
        return True
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return False


def status():
    exe = None
    exe_error = None
    try:
        exe = str(find_exe())
    except FileNotFoundError as e:
        exe_error = str(e)

    port = int(os.environ.get("FLM_SERVE_PORT") or PORT)
    ready = _server_up(HOST, port)
    if not ready and _server_up(HOST, 52626):
        ready = True
        port = 52626
    driver = npu.driver_version()

    return {
        "flm_exe": exe,
        "flm_exe_error": exe_error,
        "flm_tag": TAG,
        "weights_ready": weights_ready(),
        "weights": weight_status(),
        "npu_driver": driver,
        "npu_driver_ok": npu.driver_ok(MIN_DRIVER),
        "min_npu_driver": MIN_DRIVER,
        "server_port": port if ready else None,
        "server_ready": ready,
    }
