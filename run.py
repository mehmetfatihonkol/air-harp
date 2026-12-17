"""Start Music Maker With Hand:  python run.py  (add --help for options, --verbose for library logs)."""
import faulthandler
import os
import sys


def silence_native_logs():
    """Hide C++ log spam from MediaPipe/TensorFlow Lite. Python's own messages and errors still show.

    Native libraries write straight to the process's stderr, so we point that at the null
    device and give Python a private copy of the real console stream.
    """
    os.environ.setdefault("GLOG_minloglevel", "3")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    try:
        sys.stderr.flush()
        console = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
        os.close(devnull)
        if sys.platform.startswith("win"):
            import ctypes
            import msvcrt
            ctypes.windll.kernel32.SetStdHandle(-12, msvcrt.get_osfhandle(2))   # STD_ERROR_HANDLE
        sys.stderr = os.fdopen(console, "w", encoding=sys.stdout.encoding or "utf-8",
                               errors="replace", buffering=1)
    except Exception:
        pass


if "--verbose" in sys.argv:
    sys.argv.remove("--verbose")
else:
    silence_native_logs()
faulthandler.enable(file=sys.stderr)
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(errors="replace")
    except Exception:
        pass
print(f"Music Maker starting (Python {sys.version.split()[0]}, {sys.executable})", flush=True)

from music_maker.app import run  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run())
