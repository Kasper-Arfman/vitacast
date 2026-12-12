"""RAM guard for long runs: pause (not kill) the vitacast scripts when free memory runs low.

Run next to a training or evaluation job:
    python scripts/ram_guard.py <log file> [--match train_neural.py evaluate_models.py]

Every few seconds it writes one line to the log: "[ram] HH:MM:SS python X GB, peak Y GB, free Z GB"
and the state. Below PAUSE_GB free it suspends the matching Python processes (they keep their
memory, Windows can page it out, nothing is lost) and resumes them once RESUME_GB is free again,
so a short spike from another program only pauses the run. Only if free memory stays below
KILL_GB for KILL_AFTER seconds while paused (the run itself is too big, the machine would hang)
are they stopped, with "STOPPED" in the log. Ends with the parent job (or Ctrl+C), resuming
anything it paused. With --parent it only ever touches that job's own processes (its
descendants), so two jobs side by side never pause each other's runs.
"""

import argparse
import os
import time

import psutil

PAUSE_GB, RESUME_GB = 0.8, 1.5   # pause below, resume above (a gap, so it does not flicker)
KILL_GB, KILL_AFTER = 0.3, 60    # last resort: this little free for this long while paused
EVERY = 3                        # seconds between checks
GB = 1024 ** 3


def targets(patterns: list[str], parent: int | None = None) -> list[psutil.Process]:
    """The running Python processes whose command line names one of the scripts; with parent,
    only those started by that job (its descendants)."""
    out = []
    if parent is not None:
        try:
            procs = psutil.Process(parent).children(recursive=True)
        except psutil.NoSuchProcess:
            return []
    else:
        procs = psutil.process_iter()
    for p in procs:
        try:
            cmd = " ".join(p.cmdline() or [])
            if p.pid != os.getpid() and "python" in (p.name() or "").lower() and any(s in cmd for s in patterns):
                out.append(p)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return out


def each(procs: list[psutil.Process], action: str) -> None:
    for p in procs:
        try:
            getattr(p, action)()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--match", nargs="+", default=["train_neural.py", "evaluate_models.py"])
    ap.add_argument("--parent", type=int, help="stop when this process (the job) ends")
    args = ap.parse_args()
    paused, low_since, peak = [], None, 0.0
    try:
        while args.parent is None or psutil.pid_exists(args.parent):
            procs = targets(args.match, args.parent)
            used = sum(p.memory_info().rss for p in procs if p.is_running()) / GB
            peak = max(peak, used)
            free = psutil.virtual_memory().available / GB
            state = ""
            if not paused and procs and free < PAUSE_GB:
                each(procs, "suspend")
                paused, state = procs, f"PAUSED (free < {PAUSE_GB} GB)"
            elif paused and free > RESUME_GB:
                each(paused, "resume")
                paused, low_since, state = [], None, "RESUMED"
            elif paused:
                low_since = (low_since or time.time()) if free < KILL_GB else None
                state = "PAUSED, waiting for memory"
                if low_since and time.time() - low_since > KILL_AFTER:
                    each(paused, "kill")
                    paused, low_since, state = [], None, f"STOPPED: free RAM {free:.1f} GB for {KILL_AFTER} s while paused"
            with open(args.log, "a", encoding="utf-8") as f:
                f.write(f"[ram] {time.strftime('%H:%M:%S')} python {used:.1f} GB, peak {peak:.1f} GB, "
                        f"free {free:.1f} GB{'  ' + state if state else ''}\n")
            time.sleep(EVERY)
    finally:
        each(paused, "resume")  # never leave a run frozen


if __name__ == "__main__":
    main()
