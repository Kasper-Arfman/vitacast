"""The overview of a training run in training-progress.txt: one row per network and per step after it.

The training (scripts/train_neural.py) reports to logs/progress.json; the overview is drawn from
it, and the loss curves in loss-curves.png. scripts/run_training.py redraws them every few seconds, so the clock keeps running, and leaves
the finished overview behind. The raw output of a run is in logs/details.txt.
"""

import json
import os
import time

from vitacast import config

FILE = config.PROJECT_ROOT / "training-progress.txt"
GRAPH = config.PROJECT_ROOT / "loss-curves.png"
LOGS = config.PROJECT_ROOT / "logs"
GRAPH_LINEAR = LOGS / "loss-curves-linear.png"
STATE = LOGS / "progress.json"
PAUSE = LOGS / "pause"  # this file asks the run to pause (run_training.py --pause)
PAUSED = 75  # exit code of a paused training
COMMAND = r".venv\Scripts\python scripts\run_training.py"
BAR = 16
EPOCHS = (100, 1_000_000)  # the x axis of the loss curves (an hour is up to about 350,000 epochs)
POINT = 100  # epochs between the points of the live graph
SKIPPED = 100  # epochs after a change of the learning rate that are not measured (neural.NeuralSurvival.LR_SETTLE)
RECENT, RECENT_POINT = 1000, 5  # the inset: the latest epochs (what the learning rate is decided on), a point every 5
QUIET = 45  # seconds without a sign of life before the overview says so
_last = 0.0


def name(label: str) -> str:
    """"Both (T=0.01, λ=0.3)" -> "Combined T=0.01 λ=0.3": the names of the website."""
    return (label.replace("Both", "Combined").replace("Regu ", "Regularized ")
            .replace("(", "").replace(")", "").replace(",", ""))


def load() -> dict:
    for _ in range(5):
        try:
            return json.loads(STATE.read_text(encoding="utf-8"))
        except FileNotFoundError:
            break
        except (OSError, ValueError):  # being written right now
            time.sleep(0.05)
    return {"started": time.time(), "rows": [], "steps": [], "beat": time.time()}


def save(state: dict) -> None:
    LOGS.mkdir(exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    for _ in range(20):
        try:
            os.replace(tmp, STATE)
            break
        except PermissionError:  # being read right now
            time.sleep(0.05)
    if not os.environ.get("VITACAST_RUNNER"):  # no run_training.py around it to draw the overview
        draw(state)


def full_speed() -> bool:
    """Windows slows down programs without a visible window to save power, which made training 5x
    slower (35,000 instead of 175,000 epochs per hour). Switches that off for this process."""
    if os.name != "nt":
        return True
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    # PROCESS_POWER_THROTTLING_STATE: version 1, control execution speed (1), throttling off (0)
    state = (wintypes.ULONG * 3)(1, 1, 0)
    return bool(kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, state, ctypes.sizeof(state)))


def pause_asked() -> bool:
    return PAUSE.exists()


def resuming() -> bool:
    return bool(os.environ.get("VITACAST_RESUME"))


def start(steps: list[str], args: dict) -> None:
    """A new run, with the steps that follow the training."""
    save({"started": time.time(), "session": time.time(), "beat": time.time(), "rows": [], "args": args,
          "pid": os.getpid(), "steps": [{"name": s, "status": "waiting"} for s in steps]})


def resume(minutes: float | None = None) -> None:
    """Goes on with the last run: what is done stays done, the rest waits for its turn. minutes: a
    new time limit for the networks that are not done yet (the pre-training keeps its own)."""
    s = load()
    if minutes is not None:
        s["args"]["rest"] = ["--minutes", f"{minutes:g}"]
        for r in s["rows"]:
            if r["status"] != "done" and "pre-training" not in r["name"]:
                r["max"] = minutes
    s["worked"] = worked(s, s.get("ended") or s["beat"])
    s.update(session=time.time(), beat=time.time(), pid=os.getpid(), ended=None, error=None, paused=False)
    for r in s["rows"]:
        if r["status"] != "done":
            r["status"] = "paused" if r.get("epochs") else "waiting"
    for r in s["steps"]:
        r.update(status="waiting")
        r.pop("from", None)
        r.pop("to", None)
    save(s)


def worked(s: dict, until: float) -> float:
    """Seconds the run has been going, without the time it was paused."""
    return s.get("worked", 0) + until - s.get("session", s["started"])


def plan(networks: list[tuple[str, str, float]]) -> None:
    """The networks this run trains, in order: (id, label, maximum minutes)."""
    if resuming():  # the rows are already there; drop waiting networks that are no longer trained
        s, ids = load(), {k for k, *_ in networks}
        s["rows"] = [r for r in s["rows"] if r["status"] == "done" or r["id"] in ids]
        save(s)
        return
    if not networks:
        return
    s = load() if os.environ.get("VITACAST_RUNNER") else {"started": time.time(), "steps": []}
    s.update(beat=time.time(), rows=[{"id": k, "name": name(lb), "max": m, "status": "waiting"} for k, lb, m in networks])
    save(s)


def network(key: str, force: bool = False, **values) -> None:
    """New values of one network (at most every 2 seconds, unless force)."""
    global _last
    if not force and time.time() - _last < 2:
        return
    _last = time.time()
    s = load()
    for r in s["rows"]:
        if r["id"] == key:
            if r["status"] != "training":
                r["from"] = time.time()
            r.update(values)
            if values.get("status") == "done":
                r["to"] = time.time()
    s["beat"] = time.time()
    save(s)


def step(title: str, status: str) -> None:
    s = load()
    for r in s["steps"]:
        if r["name"] == title:
            r["status"] = status
            r["from" if status == "running" else "to"] = time.time()
    s["beat"] = time.time()
    save(s)


def finish(error: str | None = None, paused: bool = False) -> None:
    s = load()
    s["ended"], s["error"], s["paused"] = time.time(), error, paused
    for r in s["rows"] + s["steps"]:
        if r["status"] in ("training", "running"):
            r["status"] = "paused" if paused else "stopped"
    save(s)


def _dur(seconds: float) -> str:
    m = int(seconds / 60 + 0.5)
    return f"{m // 60} h {m % 60:02d} min" if m >= 60 else f"{m} min" if m else f"{seconds:.0f} s"


def _bar(share: float) -> str:
    full = round(BAR * max(0.0, min(1.0, share)))
    return "█" * full + "░" * (BAR - full)


def plot(s: dict) -> None:
    """The training loss of every network of the run so far, one panel each, in two images.
    loss-curves.png: the loss, with the epochs on a log scale (the fast start gets room).
    logs/loss-curves-linear.png: the same with the epochs on a linear scale, and an
    inset of the latest RECENT epochs.
    Dashed lines: the learning rate was halved (orange) or raised (green). Grey parts of the curve: the
    epochs after a change that the next decision skips."""
    rows = [r for r in s["rows"] if len(r.get("curve", [])) > 1]
    if rows:
        _figure(rows, GRAPH, log_x=True)
        _figure(rows, GRAPH_LINEAR, log_x=False)


def _figure(rows: list[dict], path, log_x: bool) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    cols = min(3, len(rows))
    lines = -(-len(rows) // cols)
    fig, axes = plt.subplots(lines, cols, figsize=(5.2 * cols, 3.4 * lines), squeeze=False)
    for ax in axes.flat[len(rows):]:
        ax.axis("off")
    for ax, r in zip(axes.flat, rows):
        x, y = zip(*r["curve"])
        ax.plot(x, y, color="#13294d", lw=1.2, zorder=4)
        _skipped(ax, r, r["curve"], 1.2)
        if log_x:
            ax.set_xscale("log")
            ax.set_xlim(EPOCHS[0], max(EPOCHS[1], x[-1]))  # the same for every network
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        else:
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.set_xlabel("Epoch (log scale)" if log_x else "Epoch")
        ax.set_ylabel("Training loss")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_title(r["name"], fontsize=13, fontweight="bold", color="#13294d")
        rates = r.get("rates", [])
        for (_, before), (epoch, rate) in zip(rates, rates[1:]):  # every change of the learning rate
            ax.axvline(epoch, ls="--", zorder=1, **(dict(color="#12a53a", lw=0.8, alpha=0.8) if rate > before
                                         else dict(color="#d9772b", lw=0.8, alpha=0.8)))
        ax.grid(alpha=0.25)
        if not log_x:
            _inset(ax, r)
    fig.tight_layout()
    tmp = path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=110)
    plt.close(fig)
    try:
        os.replace(tmp, path)
    except OSError:  # open in another program: next time
        tmp.unlink(missing_ok=True)


def _skipped(ax, r: dict, points: list, lw: float) -> None:
    """Draws the epochs that no decision about the learning rate uses in grey, over the curve.
    The y axis fits the other epochs: a bump in the skipped ones may run off the graph."""
    if r.get("snr") is None:  # trained with the older rules, which skipped nothing
        return
    changes = [epoch for epoch, _ in r.get("rates", [])[1:]]
    used = [v for e, v in points if not any(c < e < c + SKIPPED for c in changes)]
    if len(used) > 1 and max(used) > min(used):
        room = 0.05 * (max(used) - min(used))
        ax.set_ylim(min(used) - room, max(used) + room)
    for start in [0] + changes:
        part = [p for p in points if start <= p[0] <= start + SKIPPED]
        if len(part) > 1:
            ax.plot(*zip(*part), color="white", lw=lw + 0.6, zorder=5)  # hides the dark line below
            ax.plot(*zip(*part), color="#a3abb8", lw=lw, zorder=6)


def _inset(ax, r: dict) -> None:
    """The latest RECENT epochs of one network, top right in its panel."""
    points = r.get("recent") or r["curve"]  # (networks trained before "recent" was kept: fewer points)
    points = [p for p in points if p[0] > points[-1][0] - RECENT]
    box = ax.inset_axes([0.47, 0.5, 0.5, 0.43], zorder=10)
    box.plot(*zip(*points), color="#13294d", lw=0.8, zorder=4)
    _skipped(box, r, points, 0.8)
    rates = r.get("rates", [])
    for (_, before), (epoch, rate) in zip(rates, rates[1:]):
        if points[0][0] <= epoch <= points[-1][0]:
            box.axvline(epoch, ls="--", color="#12a53a" if rate > before else "#d9772b", lw=0.8, alpha=0.8, zorder=1)
    box.set_title(f"Last {RECENT:,} epochs (grey: skipped)" if r.get("snr") is not None else f"Last {RECENT:,} epochs", fontsize=8, pad=3)
    box.set_xticks([])
    box.set_yticks([])


def render(s: dict, now: float | None = None) -> str:
    now = now or time.time()
    clock = lambda t: time.strftime("%H:%M", time.localtime(t))
    day = lambda t: time.strftime("%a %d %b %H:%M", time.localtime(t))
    rows, ended = s["rows"], s.get("ended")
    done = sum(r["status"] == "done" for r in rows)
    state = ("PAUSED" if s.get("paused") else "STOPPED" if s.get("error") else "FINISHED") if ended else "RUNNING"
    out = [f"VITACAST TRAINING: {state}", "=" * 60]
    if ended:
        out += [f"Started    {day(s['started'])}", f"Ended      {day(ended)}",
                f"Worked     {_dur(worked(s, ended))}"]
    else:
        out += [f"Now        {time.strftime('%a %d %b %H:%M:%S', time.localtime(now))}",
                f"Started    {day(s['started'])}  ({_dur(worked(s, now))} of work so far)"]
    if rows:
        out.append(f"Networks   {done} of {len(rows)} done")
    if rows and not ended and done < len(rows):
        left = sum(max(0.0, 60 * r["max"] - r.get("seconds", 0)) for r in rows if r["status"] != "done")
        out.append(f"Training done by {day(now + left)} at the latest (most networks stop earlier)")
    if not ended:
        out.append(f"To pause:    {COMMAND} --pause")
    elif s.get("paused") or s.get("error"):
        out.append(f"To continue: {COMMAND} --resume")
    if s.get("error"):
        out += ["", f"Problem: {s['error']}", "Details: logs/details.txt"]
    if not ended and now - s["beat"] > QUIET and any(r["status"] == "training" for r in rows):
        out += ["", f"No sign of life for {_dur(now - s['beat'])}: paused for low memory, or the computer slept."]
    if rows:
        w = max(len(r["name"]) for r in rows)
        out += ["", f"{'NETWORK':<{w}}  {'PROGRESS':<{BAR}}  {'MINUTES':>9}  {'EPOCHS':>7}  {'EPOCHS/H':>8}  "
                    f"{'TRAIN LOSS':>10}  {'LEARN RATE':>10}  {'SNR':>5}  STATUS"]
        for r in rows:
            sec, ep, st = r.get("seconds", 0), r.get("epochs", 0), r["status"]
            num = lambda v, f: "-" if v is None else format(v, f)
            if st == "waiting":
                out.append(f"{r['name']:<{w}}  {_bar(0)}  {'-':>9}  {'-':>7}  {'-':>8}  {'-':>10}  {'-':>10}  {'-':>5}  Waiting")
                continue
            if st == "done":
                status = r.get("why", "done").capitalize()
            elif st == "training":
                status = f"Training (last improved: {r.get('wait', 0):,} epochs ago)"
            else:
                status = st.capitalize()
            used = f"{sec / 60:.0f} / {r['max']:.0f}"
            out.append(f"{r['name']:<{w}}  {_bar(1 if st == 'done' else sec / (60 * r['max']))}  {used:>9}  {ep:>7,}  "
                       f"{(f'{3600 * ep / sec:,.0f}' if sec else '-'):>8}  {num(r.get('loss'), '.5f'):>10}  "
                       f"{num(r.get('lr'), '.1e'):>10}  {num(r.get('snr'), '.1f'):>5}  {status}")
    if s["steps"]:
        w = max(len(r["name"]) for r in s["steps"])
        out += ["", "AFTER TRAINING" if rows else "STEPS"]
        for r in s["steps"]:
            t = (f"  {_dur((r.get('to') or now) - r['from'])}" if r.get("from") else "")
            out.append(f"{r['name']:<{w}}  {_bar(r['status'] == 'done')}  {r['status'].capitalize()}{t}")
    if rows:
        out += ["", "Minutes: used / maximum. The bar fills up once a network is finished. Loss: the best so far,",
                "including the network's own T and λ terms, so compare it within a row, not between networks. Graph: loss-curves.png",
                "SNR: how clearly the loss fell over the latest 1,000 epochs (slope / its standard error). 0 = flat, below 0 = rising,",
                "3 or more = clearly falling: the learning rate stays. Below 3: it is halved",
                "(checked every 100 epochs, from 1,100 epochs after the last halving)."]
    return "\n".join(out) + "\n"


def draw(state: dict | None = None) -> None:
    text = render(state or load())
    for _ in range(5):
        try:
            FILE.write_text(text, encoding="utf-8")
            return
        except OSError:  # open in another program: next time
            time.sleep(0.05)
