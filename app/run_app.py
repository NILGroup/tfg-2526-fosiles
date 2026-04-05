"""Orquestador de procesos: lanza FastAPI y Streamlit como subprocesos
y los supervisa hasta que uno termine o se reciba Ctrl+C."""

import sys
import time
from pathlib import Path
from subprocess import Popen


def _terminate(proc: Popen, timeout: float = 5.0) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    start = time.time()
    while proc.poll() is None and time.time() - start < timeout:
        time.sleep(0.1)
    if proc.poll() is None:
        proc.kill()


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]

    fastapi_proc = Popen(
        [sys.executable, "-m", "fastapi", "dev", "app/main.py"],
        cwd=project_root,
    )
    streamlit_proc = Popen(
        [sys.executable, "-m", "streamlit", "run", "app/ui.py"],
        cwd=project_root,
    )

    procs = [fastapi_proc, streamlit_proc]
    try:
        while True:
            for proc in procs:
                if proc.poll() is not None:
                    return proc.returncode or 0
            time.sleep(0.2)
    except KeyboardInterrupt:
        return 0
    finally:
        for proc in procs:
            _terminate(proc)


if __name__ == "__main__":
    raise SystemExit(main())
