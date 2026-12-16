# Copyright (c) Meta Platforms, Inc. and affiliates.

"""The demo app's look and its run chrome: theme, header, credits, Run/Stop, status lines.

The look is ``style.py``'s, after 3DView. The status line and the steps read the run
itself (its log banners, its ``config.yaml``). Nothing here names a method: the startup
markers and the block list come from ``demo/method.py``.
"""
import contextlib
import functools
import html
import json
import re
import signal
import subprocess
from pathlib import Path

import gradio as gr

from . import style


def theme():
    """The app theme: Gradio's base with 3DView's palette and font (``style.TOKENS``)."""
    return gr.themes.Base(font=style.FONT, font_mono=style.FONT_MONO,
                          text_size=gr.themes.Size(**style.TEXT_SIZE)).set(**style.TOKENS)


# The Stop button is red the hard way (Gradio aliases `button_cancel_*` to the secondary
# style), and Gradio's streaming indicators are silenced: a run streams for minutes, and the
# status line already says what is happening.
CSS = style.CSS + """
.stop-btn { background: #dc2626 !important; border-color: #dc2626 !important;
            color: #fff !important; }
.stop-btn:hover { background: #b91c1c !important; border-color: #b91c1c !important; }

.generating { border: none !important; animation: none !important;
              box-shadow: none !important; }
.progress-bar, .progress-bar-wrap, .progress-level, .progress-level-inner,
.progress-text, .eta-bar { display: none !important; }
.gd-off { display: none !important; }
"""


def off(shown: bool) -> list[str]:
    """A container's ``elem_classes`` for its first state under ``toggle_js``."""
    return [] if shown else ["gd-off"]


def toggle_js(on_ids, off_ids=()) -> str:
    """A browser-only listener showing the containers ``on_ids`` (and hiding ``off_ids``)
    when given True, the reverse when given False, and as True when given nothing.

    Containers are never shown or hidden by a ``visible`` update: Gradio 6 (6.17) passes any
    update of a mounted container on to every component inside it, so showing one also
    showed what was hidden in it (the Stop button, the report button), and hiding one hid
    what should stay. They stay mounted and visible to Gradio; a class hides them."""
    return ("(on = true) => { %s }" % " ".join(
        f"document.getElementById({i!r})?.classList.toggle('gd-off', {neg}on);"
        for ids, neg in ((on_ids, "!"), (off_ids, "!!")) for i in ids))


@contextlib.contextmanager
def header(title: str, brand: str = ""):
    """The title bar, a 3DView glass panel; what is built inside lands on its right.
    ``brand``, the title's first word(s), gets a ``span.title-brand`` for the method to
    style."""
    rest = title.removeprefix(brand)
    logo = (f'<span class="title-brand">{html.escape(brand)}</span>'
            if brand and rest != title else "")
    with gr.Row(elem_classes=["app-header"]):
        gr.HTML(
            '<div class="app-header-brand">'
            f'<span class="app-header-title">{logo}{html.escape(rest if logo else title)}</span>'
            '</div>',
            padding=False,
        )
        with gr.Row(elem_classes=["app-header-nav"]):
            yield


#: The header's theme button (a host's ``THEME_BUTTON``): light -> dark -> extra dark (dark
#: on black, ``style.extra_dark_css``) -> light, as the page's ``dark`` and ``extra-dark``
#: classes, which the app's style and the 3D view both follow. Kept in the URL so a reload
#: keeps it: ``?__theme=`` (Gradio reads it at load) and ``?extra_dark=1``
#: (:data:`THEME_LOAD_JS`).
THEME_TOGGLE_JS = """() => {
  const body = document.body;
  const mode = body.classList.contains("extra-dark") ? "extra"
             : body.classList.contains("dark") ? "dark" : "light";
  const next = { light: "dark", dark: "extra", extra: "light" }[mode];
  body.classList.toggle("dark", next !== "light");
  body.classList.toggle("extra-dark", next === "extra");
  const url = new URL(location.href);
  url.searchParams.set("__theme", next === "light" ? "light" : "dark");
  if (next === "extra") url.searchParams.set("extra_dark", "1");
  else url.searchParams.delete("extra_dark");
  history.replaceState(null, "", url);
}"""
#: The extra-dark mode back on a reload (``?extra_dark=1``); Gradio restores the dark one.
#: Executed directly as a ``<script>`` body by Gradio 6's ``launch(js=...)``.
THEME_LOAD_JS = """if (new URL(location.href).searchParams.get("extra_dark") === "1")
  document.body.classList.add("dark", "extra-dark");"""
#: The selected scene's enlarged view (``.scene-tiles .preview``): a click outside the image or
#: Esc closes it, the arrow keys change the view. Ahead of Gradio's own keys, which work only
#: while the preview has the focus. A script body, as :data:`THEME_LOAD_JS`.
LIGHTBOX_JS = """
const lightbox = () => [...document.querySelectorAll(".scene-tiles .preview")]
  .find((e) => e.getClientRects().length);
const closeLightbox = (box) => box.querySelector("button[aria-label=Close]").click();
document.addEventListener("click", (e) => {
  if (e.target.matches?.(".scene-tiles .preview")) closeLightbox(e.target);
});
document.addEventListener("keydown", (e) => {
  const box = lightbox(), step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
  if (!box || !(step || e.key === "Escape")) return;
  e.preventDefault(); e.stopImmediatePropagation();
  if (!step) return closeLightbox(box);
  const views = [...box.querySelectorAll(".thumbnail-small")];
  views[views.findIndex((v) => v.classList.contains("selected")) + step]?.click();
}, true);
"""


#: Icons of the header's links, 16 px, in the text's colour: a globe (any page) and GitHub's
#: mark (a link to github.com).
_GLOBE = ('<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" '
          'stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" '
          'r="9"/><path d="M3 12h18M12 3c2.5 2.7 3.8 5.7 3.8 9s-1.3 6.3-3.8 9c-2.5-2.7-3.8-5.7-'
          '3.8-9S9.5 5.7 12 3z"/></svg>')
_GITHUB = ('<svg viewBox="0 0 16 16" width="16" height="16" fill="currentColor" '
           'aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07'
           '.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82'
           '-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52'
           '.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08'
           '-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82'
           ' 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29'
           '.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0'
           '-4.42-3.58-8-8-8z"/></svg>')


def header_links(links) -> str:
    """The header's links (``[(label, url)]``) as one row of pill buttons, each with an
    icon; below 900 px wide, icons only (the label stays for screen readers)."""
    return '<nav class="header-links">' + "".join(
        f'<a class="header-link" href="{html.escape(url)}" target="_blank" '
        f'rel="noopener noreferrer" title="{html.escape(label)}">'
        f'{_GITHUB if "github.com" in url else _GLOBE}'
        f'<span>{html.escape(label)}</span></a>' for label, url in links) + "</nav>"


def credits(version: str = "", reports: bool = False):
    """The footer: what happens to a visitor's data, the 3D view's credit (the look the page
    takes from it is 3DView's too) and, when given, the demo's ``version`` (e.g. "GenIA demo
    1.0.0"), which tells a hosted copy's version apart. ``reports``: a failed run's report
    can be sent (``ui/report.py``), said too."""
    sent = (" If a run fails, you may send its log and settings (never your images) to the "
            "authors; nothing is sent otherwise." if reports else "")
    return gr.HTML('<div class="app-credits">Your uploads and results are yours alone and '
                   'temporary: deleted when you close the page, or at the latest 60 min after '
                   f'your last use, and never recorded.{sent}<br>3D view and look: '
                   '<a href="https://github.com/'
                   's-esposito/3DView" target="_blank" rel="noopener noreferrer">3DView</a>'
                   + (f' · {html.escape(version)}' if version else '') + '</div>',
                   padding=False)


def run_stop_buttons(label: str):
    """The Run button and the red Stop that takes its place while a run is in flight."""
    run = gr.Button(label, variant="primary", elem_classes=["run-btn"])
    # "hidden" keeps the button mounted (Gradio 6's visible=False defers mount and replays
    # stale hide updates on first show).
    stop = gr.Button("⏹ Stop", variant="stop", visible="hidden", elem_classes=["stop-btn"])
    return run, stop


def wire_run(run, stop, handler, inputs, outputs, halt, start=None, lock=()):
    """Swap Run for Stop, stream ``handler`` into ``outputs``, swap back (also on failure).

    The swaps and ``halt`` are ``queue=False``: they answer at once, never queued behind
    other requests. ``halt`` reports into the status line, ``outputs[1]``, which the first
    swap also sets to "Starting…". The run itself is queued, so Stop shows before it begins:
    ``start(request)``, called with that first swap, is what lets ``halt`` stop it already
    then. ``lock`` goes non-interactive for the run's duration.
    """
    def swap(running: bool):
        return (gr.update(visible=not running), gr.update(visible=running),
                *(gr.update(interactive=not running) for _ in lock))

    def begin(request: gr.Request):
        if start:
            start(request)
        return *swap(True), "Starting…"

    swapped = [run, stop, *lock]
    ev = run.click(begin, outputs=[*swapped, outputs[1]], queue=False)
    ev = ev.then(handler, inputs=inputs, outputs=outputs)
    ev.then(lambda: swap(False), outputs=swapped, queue=False)
    stop.click(halt, outputs=outputs[1], queue=False)


@functools.lru_cache(maxsize=1)
def gpu_error() -> str | None:
    """A message if this machine has no usable GPU, else None (``nvidia-smi``: no import)."""
    try:
        probe = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
        if probe.returncode == 0 and probe.stdout.strip():
            return None
        why = f"`nvidia-smi -L` exited {probe.returncode}"
    except OSError:
        why = "`nvidia-smi` not found"
    return (f"No usable GPU here ({why}): reconstruction needs CUDA. "
            "Launch this app on a GPU machine.")


def gpu_memory_gib() -> tuple[float, float] | None:
    """``(total, free)`` GiB of the first GPU, or None (``nvidia-smi``, so this process
    opens no CUDA context of its own)."""
    try:
        probe = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,memory.free",
             "--format=csv,noheader,nounits"], capture_output=True, text=True)
        total, free = (float(v) / 1024 for v in probe.stdout.splitlines()[0].split(","))
        return total, free
    except (OSError, IndexError, ValueError):
        return None


def mmss(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


# --- what the run is doing, read off its own log and config ---------------------------

#: A block starts with a rule naming it, e.g. ``──── SHAPE_INIT: Shape Init (…) ────``;
#: FINAL starts with the ``EVALUATION`` one, or its own.
_BANNER = re.compile(r"─ ([A-Z][A-Z0-9_]+): (\S*)")
_DONE = "Pipeline complete!"


def _steps(run_dir: Path, blocks) -> list[str] | None:
    """The run's steps in order: preprocessing, each enabled block of ``blocks`` (``(block,
    config section)`` in run order, or a function of the run's config giving the enabled
    blocks), final; None before its ``config.yaml`` lands (it is written before the first
    block)."""
    cfg_path = Path(run_dir) / "config.yaml"
    if not cfg_path.is_file():
        return None
    import yaml
    try:
        cfg = yaml.safe_load(cfg_path.read_text()) or {}
    except yaml.YAMLError:
        return None   # caught mid-write
    enabled = (blocks(cfg) if callable(blocks) else
               [b for b, section in blocks if (cfg.get(section) or {}).get("enabled")])
    return ["preprocessing", *enabled, "final"]


def starts_block(line: str) -> bool:
    """Whether ``line`` is the banner a block starts with."""
    return bool(_BANNER.search(line))


def _running_step(log: str, steps: list[str]) -> str | None:
    """The last of ``steps`` whose banner ``log`` has, None before the first; any other banner
    (a disabled block's "SKIPPED") is no step of this run."""
    # A block's own evaluation ("EVALUATION: After <block>") is still that block's step;
    # only "EVALUATION: Final state" is FINAL's.
    started = ("final" if name == "EVALUATION" else name.lower()
               for name, word in reversed(_BANNER.findall(log))
               if name != "EVALUATION" or word == "Final")
    return next((name for name in started if name in steps), None)


def _position(run_dir: Path, log: str, blocks):
    """``(index, steps)`` of the running block among the run's steps, or None before the
    first block."""
    steps = _steps(run_dir, blocks)
    current = steps and _running_step(log, steps)
    return (steps.index(current), steps) if current else None


def _phase(log: str, phases=(), run_dir=None, blocks=(), labels=None, tasks=None,
           shown_tasks=()) -> str:
    """What the run is doing: its step ("Placing the objects · step 3 of 8") and, while one of
    ``shown_tasks`` runs, that loop; or before the first step, the last of ``phases`` seen in
    ``log`` and the loop it is in (``tasks``: ``startup_task``)."""
    phase, loop = "Starting", startup_task(log, tasks or {})
    for marker, label in phases:
        if marker in log:
            phase = label
    if run_dir is not None and (at := _position(run_dir, log, blocks)):
        index, steps = at
        name = steps[index]
        phase = (f"{(labels or {}).get(name) or name.replace('_', ' ').capitalize()} · "
                 f"step {index + 1} of {len(steps)}")
        loop = shown_tasks and running_task(tasks or {}, shown_tasks)
    if loop:
        task, n, total = loop
        phase += f" · {task} {round(100 * n / total)}%"
    return phase


def status_text(finished: bool, returncode, log: str, elapsed: float, phases=(),
                run_dir=None, blocks=(), labels=None, tasks=None, shown_tasks=()) -> str:
    """The one-line run status, with an elapsed clock as the liveness cue. ``phases`` are
    ``(log marker, label)`` pairs naming the startup work before the first block; ``labels``
    name the blocks (``{block: text}``), ``run_dir`` and ``blocks`` count them; ``tasks``, the
    reported loops, add the one running before the first block, or in a block one named in
    ``shown_tasks`` (parts of loop names). A failure says why, in words (``failure_text``)."""
    phase = _phase(log, phases, run_dir, blocks, labels, tasks, shown_tasks)
    if not finished:
        return f"{phase} · {mmss(elapsed)}"
    if returncode == 0:
        return f"Done in {mmss(elapsed)}"
    if returncode in (-signal.SIGTERM, -signal.SIGKILL):
        return "Stopped"
    return failure_text(log, phase.rstrip("…"), returncode)


#: Failures a visitor can act on, by what their error says: ``(pattern, what to tell them)``.
_KNOWN_FAILURES = (
    (r"ZeroGPUTaskAborted|GPU task aborted|exceeding its requested duration",
     "It needed more GPU time than it was given, and ZeroGPU stopped it. A scene with fewer "
     "objects or views takes less."),
    (r"OutOfMemoryError|CUDA out of memory|CUBLAS_STATUS_ALLOC_FAILED",
     "The GPU ran out of memory. A scene with fewer objects or views needs less."),
    (r"GPU quota",
     "Your GPU time on this Space is used up for now: Hugging Face gives each visitor a "
     "daily amount, more when signed in. Try again later; recorded runs play without a GPU."),
    (r"No GPU (?:is |was )?available|queue is full",
     "No GPU is free at the moment. Try again in a minute."),
    (r"No space left on device",
     "The server ran out of disk space. Try again later."),
    (r"URLError|HTTPError|ConnectionError|ReadTimeout|ConnectTimeout",
     "A download failed (a network problem). Try again in a moment."),
)
#: An exception's last line in a traceback: ``(type, message)``.
_RAISED = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Aborted|Interrupt)): ?(.*)$", re.M)


def explain(text: str):
    """What to tell a visitor about an error whose text (a traceback, or an exception's
    ``"Type: message"``) is ``text``; None when it is none of ``_KNOWN_FAILURES``."""
    return next((said for pattern, said in _KNOWN_FAILURES if re.search(pattern, text)), None)


def failure_text(log: str, where: str = "", returncode=None) -> str:
    """Why a run failed, for a visitor (who sees no log): a known cause in words
    (``explain``), else the error itself. ``where``: the step it failed in. Only the log's
    last traceback is read: an earlier error was one the run got past."""
    last = log.rfind("Traceback (most recent call last)")
    tail = log[last:] if last >= 0 else "\n".join(log.splitlines()[-40:])
    head = f"Failed ({where})." if where else "Failed."
    if said := explain(tail):
        return f"{head} {said}"
    if raised := _RAISED.findall(tail):
        kind, message = raised[-1]
        message = re.sub(r"/(?:[^/\s'\"]+/)+", "", message)   # a server path: its name
        detail = f"{kind.rsplit('.', 1)[-1]}: {message}"[:240].replace("`", "'")
        return (f"{head} The error: `{detail}`. Try again; if it fails again, a different "
                "upload or fewer objects may get through.")
    return f"{head} It ended with no error message (exit code {returncode}). Try again."


#: A line a method prints to report a loop's progress (GenIA: ``core/utils/progress.py``):
#: the prefix, then JSON ``{"task", "n", "total"}``, plus ``"stopped": true`` for a loop that
#: ended short of its total. A method that prints none gets no bars.
PROGRESS_PREFIX = "@@progress "


def read_progress(line: str):
    """``(task, n, total, stopped)`` from a progress line, or None for any other line."""
    if not line.startswith(PROGRESS_PREFIX):
        return None
    try:
        msg = json.loads(line[len(PROGRESS_PREFIX):])
        return str(msg["task"]), int(msg["n"]), msg.get("total"), bool(msg.get("stopped"))
    except (ValueError, KeyError, TypeError):
        return None


#: A loop working on one object names it first: "Object 2 · Stage 2 (2 frames)".
_OBJECT_TASK = re.compile(r"Object (\d+) · ")


def _block_part(tasks: dict, objects: int) -> float:
    """How far the running block is, from its reported loops (``{task: (n, total, stopped)}``,
    in report order): the last loop's share, or where a block works object by object (its
    loops named ``Object k · …``), the objects done (one with a later object begun) and the
    current one's share, out of ``objects``."""
    def share(n, total, stopped):
        return 1.0 if stopped else min(n / total, 1.0) if total else 0.0

    if not tasks:
        return 0.0
    last = list(tasks.items())[-1]
    current = _OBJECT_TASK.match(last[0])
    if not current:
        return share(*last[1])
    seen = sorted({int(m[1]) for task in tasks if (m := _OBJECT_TASK.match(task))})
    done = seen.index(int(current[1]))   # the objects begun before the current one
    total = max(objects, len(seen))
    return min((done + share(*last[1])) / total, 1.0)


def running_task(tasks: dict, shown=None):
    """The last reported loop while it runs, ``(task, n, total)``, or None: any loop, or with
    ``shown``, one whose name contains one of them. A finished loop is not one, so a bar does
    not stay full through what follows it unreported."""
    if not tasks:
        return None
    task, (n, total, stopped) = list(tasks.items())[-1]
    if stopped or not total or n >= total or (shown and not any(s in task for s in shown)):
        return None
    return task, n, total


def startup_task(log: str, tasks: dict):
    """Before the run's first step (no step banner in ``log`` yet), its running loop
    (``running_task``): the work a run does before its steps reports there."""
    return None if _BANNER.search(log) else running_task(tasks)


def run_progress(run_dir: Path, log: str, tasks: dict, blocks, objects: int = 0) -> float:
    """How far the run is, 0..1: the steps done, plus the running block's share
    (``_block_part``; ``objects``: how many the scene has)."""
    at = _position(run_dir, log, blocks)
    return (at[0] + _block_part(tasks, objects)) / len(at[1]) if at else 0.0


def progress_bar(done: float) -> str:
    """The run's one bar, after 3DView's slider tracks, ``done`` (0..1) filled."""
    return ('<div class="task-list"><div class="task-track">'
            f'<div class="task-fill" style="width:{100 * done:.1f}%"></div></div></div>')


def block_progress(run_dir: Path, log: str, name: str, blocks) -> str:
    """The run's steps as HTML: how many are done, then a chip per step (``.steps``);
    empty before they are known."""
    steps = _steps(run_dir, blocks)
    if steps is None:
        return ""
    index = len(steps) if _DONE in log else steps.index(_running_step(log, steps) or steps[0])
    chips = "".join(
        f'<span class="{"done" if i < index else "running" if i == index else "pending"}">'
        f'{html.escape(step.replace("_", " "))}</span>' for i, step in enumerate(steps))
    return (f'<div class="steps"><b>{html.escape(name)} · {index}/{len(steps)} steps</b>'
            f'{chips}</div>')
