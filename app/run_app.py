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
    fastapi_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "app.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
    ]

    fastapi_proc = Popen(
        fastapi_cmd,
        cwd=project_root,
    )
    streamlit_proc = Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app/ui.py",
            "--server.runOnSave",
            "false",
            "--server.fileWatcherType",
            "none",
        ],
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
