"""A complete training run: train, validate, evaluate, build the website.

Run:  .venv\\Scripts\\python scripts\\run_training.py --retrain standard,maxent_0.01 --minutes 60
      .venv\\Scripts\\python scripts\\run_training.py --pause     (stop now, keep everything)
      .venv\\Scripts\\python scripts\\run_training.py --resume    (go on exactly where it stopped;
                                                                    --minutes 180: with a new time limit)
A run that was killed or ended with the computer can be resumed too: it loses at most a minute.
Takes the options of train_neural.py (--retrain all: every network, the pre-trained one included). Overview: training-progress.txt (live, and kept when the run
is over); loss curves: loss-curves.png. Raw output: logs/details.txt; memory (the RAM guard, which pauses a run when memory is
short): logs/ram.txt.
"""

import argparse
import importlib
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

from vitacast import config, progress

HERE = Path(__file__).parent
EVERY = 5  # seconds between updates of the overview


def running() -> bool:
    """Is a run going on now?"""
    try:
        return "run_training" in " ".join(psutil.Process(progress.load().get("pid") or -1).cmdline())
    except (psutil.Error, ValueError):
        return False


def ask_pause() -> int:
    if not running():
        print("No training run is going on.")
        return 1
    progress.PAUSE.write_text("", encoding="utf-8")
    print("Pausing: saving the network in training ...")
    for _ in range(300):
        if not running():
            print("Paused. Continue any time with:", progress.COMMAND, "--resume")
            return 0
        time.sleep(1)
    print("Still busy with a step that cannot be interrupted; it pauses right after.")
    return 0


def training_options(a, rest: list[str]) -> list[str]:
    """The options for train_neural.py: as asked, or for --resume what is left of the last run."""
    if not a.resume:
        return (["--retrain", a.retrain] if a.retrain else []) + (["--continue", a.cont] if a.cont else []) + rest
    s = progress.load()
    saved = s.get("args", {})
    retrain, cont = saved.get("retrain", ""), saved.get("cont", "")
    if s["rows"]:
        left = [r["id"] for r in s["rows"] if r["status"] != "done"]
        more = {k.strip() for k in cont.split(",")}
        retrain = ",".join(k for k in left if k not in more)
        cont = ",".join(k for k in left if k in more)
    return ["--retrain", retrain, "--continue", cont, *(rest or saved.get("rest", []))]


def run_step(cmd: list[str], cwd: Path, env: dict, log, training: bool) -> int:
    """Runs one step. Asked to pause, a step after the training is simply broken off (it is redone
    on --resume), while the training saves itself and stops."""
    p = psutil.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
    while p.poll() is None:
        if not training and progress.pause_asked():
            try:
                for c in [*p.children(recursive=True), p]:
                    c.kill()
            except psutil.NoSuchProcess:
                pass
        time.sleep(0.5)
    return p.wait()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pause", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--retrain", default="")
    ap.add_argument("--continue", dest="cont", default="")
    ap.add_argument("--minutes", type=float, help="time limit per network; with --resume: a new limit")
    a, rest = ap.parse_known_args()
    if a.minutes is not None:
        rest = [*rest, "--minutes", f"{a.minutes:g}"]
    if a.pause:
        return ask_pause()
    if running():
        sys.exit("A training run is already going on (see training-progress.txt).")
    if a.resume and not progress.STATE.exists():
        sys.exit("There is no run to resume.")
    npm = shutil.which("npm")
    if npm is None:
        sys.exit("npm not found: install Node.js to build the website")
    py = [sys.executable, "-u"]
    steps = [(None, [*py, str(HERE / "train_neural.py"), *training_options(a, rest)], config.PROJECT_ROOT),
             ("Validation", [*py, str(HERE / "validate_models.py")], config.PROJECT_ROOT),
             ("Evaluation", [*py, str(HERE / "evaluate_models.py")], config.PROJECT_ROOT),
             ("Website", [npm, "run", "build"], config.WEB_DIR)]
    os.environ["VITACAST_RUNNER"] = "1"
    if os.name == "nt":  # keep the computer from going to sleep while the run goes on (the screen may turn off)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    progress.PAUSE.unlink(missing_ok=True)
    if a.resume:
        env["VITACAST_RESUME"] = "1"
        progress.resume(a.minutes)
    else:
        progress.start([s for s, *_ in steps if s], {"retrain": a.retrain, "cont": a.cont, "rest": rest})
    (progress.LOGS / "ram.txt").write_text("", encoding="utf-8")
    guard = subprocess.Popen([*py, str(HERE / "ram_guard.py"), str(progress.LOGS / "ram.txt"), "--parent", str(os.getpid()),
                              "--match", "train_neural.py", "validate_models.py", "evaluate_models.py"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    over = threading.Event()

    def redraw() -> None:
        points, source = 0, Path(progress.__file__)
        version = source.stat().st_mtime
        while not over.wait(EVERY):
            if source.stat().st_mtime != version:  # the layout was edited: use it in this run too
                version = source.stat().st_mtime
                try:
                    importlib.reload(progress)
                except Exception as e:  # half-saved file: keep the old layout
                    print(f"progress.py not reloaded: {e}")
            state = progress.load()
            progress.draw(state)
            n = sum(len(r.get("curve", [])) for r in state["rows"])
            if n != points:  # a new point (every 100 epochs)
                points = n
                progress.plot(state)
    drawing = threading.Thread(target=redraw, daemon=True)
    drawing.start()
    error, paused = None, False
    try:
        with open(progress.LOGS / "details.txt", "a" if a.resume else "w", encoding="utf-8") as log:
            for title, cmd, cwd in steps:
                if title:
                    progress.step(title, "running")
                code = run_step(cmd, cwd, env, log, training=title is None)
                if progress.pause_asked() and not (code == 0 and title == steps[-1][0]):
                    paused = True
                    break
                if code:
                    error = f"{title or 'Training'} stopped with exit code {code}"
                    break
                if title:
                    progress.step(title, "done")
    except KeyboardInterrupt:
        error = "stopped by hand"
    finally:
        guard.terminate()
        over.set()
        drawing.join()
        progress.finish(error, paused)
        progress.PAUSE.unlink(missing_ok=True)
        progress.draw()
        progress.plot(progress.load())
    return 1 if error else 0


if __name__ == "__main__":
    sys.exit(main())
