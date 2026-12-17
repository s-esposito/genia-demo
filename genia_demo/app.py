#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""The demo app: pick or upload a scene, mask its objects with SAM3, reconstruct it.

    python demo/app.py                    # http://127.0.0.1:7860
    python demo/app.py --dev              # also the steps, the log, the Low-VRAM menu,
                                          # extra overrides and the method's DEV_MODES
    python demo/app.py --share            # also a public Gradio link
    python demo/app.py --work-dir DIR     # sessions and recordings (default: results/demo_app)
    python demo/app.py --in-process       # the method in this process (ZeroGPU), no worker
    python demo/app.py --intermediate     # "Show intermediate results" ticked (a run option)

This package names no method. The one it runs is the host's ``demo/method.py``, imported as
``method`` (the README lists what it reads there): its modes (``run_demo.py`` settings), run
options and choices, and steps. Each mode starts from the bundled scenes in ``demo/data``;
"Add your own" masks an upload with SAM3, by naming the objects or by clicking them on any
view (SAM3 carries the clicks to the other views; further clicks on a found object refine
it), when Segment is pressed, with a bar following SAM3's work; and adds it to the scenes.
**Reconstruct** runs ``demo/run_demo.py``'s recipe on the selected scene, ``--low-vram``
included, in a warm worker (``ui/worker.py``): one process that loads the method's models
as the app starts and keeps them between runs, so a click starts reconstructing at once.
The 3D view shows the input cameras and depth cloud as soon as preprocessing has run, then
the reconstruction. For a bundled example with a recorded run (``demo/record_examples.py``,
into ``<work-dir>/replays``) Reconstruct plays that recording instead, in ~15 s and without
a GPU, unless **Play recorded runs** is unticked or a run option or choice differs from the
recording's.

What a visitor makes stays theirs and temporary: their uploads, SAM3's masks and their runs
(examples included) go into a folder of their session (``<work-dir>/sessions/<session>``),
listed only to them, and deleted when the session ends (the tab closes), at the latest 60 min
after it was last touched (``MAX_AGE_SECONDS``), or when the app restarts; Gradio's own copies
of uploaded and served files are deleted within 60 min too. Nothing a visitor makes is recorded
or kept: the recordings are of the bundled examples only, made offline
(``record_examples.py``). Gradio's usage telemetry is off.

The 3D view is 3DView (the host's ``submodules/3DView``, built by its ``install.sh``), and
the look is 3DView's own (``ui/style.py``).

SAM3 runs in a child process, started on the first segmentation. On a GPU under
``ROOMY_GPU_GIB`` it is ended before each reconstruction (the two would not fit a 24 GB GPU
together); a larger one keeps it, and the method keeps more of its own models loaded too.
"""
import argparse
import contextvars
import functools
import html
import json
import math
import multiprocessing
import os
import queue
import re
import shlex
import shutil
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw, ImageOps

import method   # the host method's demo/method.py, on the import path (see the package's README)
from genia_demo.ui import common as gc
from genia_demo.ui import replay as replay_mod
from genia_demo.ui import report
from genia_demo.ui import viewer as gv
from genia_demo.ui.inprocess import InProcess, gpu
from genia_demo.ui.worker import Command, Worker

# Gradio's usage telemetry (on by default) is off: nothing about the app goes to Gradio's
# servers. Read as the app's Blocks are made.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

#: The example scenes: the host's ``EXAMPLES``, by default ``ROOT/demo/data``.
DATA = Path(getattr(method, "EXAMPLES", method.ROOT / "demo" / "data"))
#: From this much GPU memory, SAM3 and every model the method can keep stay loaded between
#: runs; below it only what fits next to a run does (a 24 GB card).
ROOMY_GPU_GIB = 40
#: A ZeroGPU Space's GPU (its default size, half an RTX Pro 6000 Blackwell), which
#: ``nvidia-smi`` cannot see there outside a run.
ZEROGPU_GIB = 48

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".avif"}
#: The only image formats Pillow reads in this process, Gradio's own decoding of an upload
#: included: a visitor's file never reaches its other decoders (TIFF, PSD, PDF, EPS, ...),
#: where most of Pillow's security fixes land.
_IMAGE_FORMATS = ("JPEG", "PNG", "WEBP", "AVIF")
Image.init()   # every plugin registered first, so none is registered after the cut
Image.ID[:] = [f for f in Image.ID if f in _IMAGE_FORMATS]
#: A dynamic scene can be uploaded as one video, sampled to ``method.CLIP_FRAMES`` frames.
_VIDEO_EXTS = {".mp4", ".mov", ".webm", ".avi", ".mkv"}
#: Uploads are downscaled to this long side (the bundled scenes are at most 1024 px).
MAX_SIDE = 1024
_PREVIEW_MAX = 512     # longest side shipped to the browser
_THUMB_MAX = 480       # longest side of an example-grid thumbnail
_GRID_COLS = 4
_CARD_PX = 112         # height of an example-scene card; its width follows the image's shape
LOG_LINES = 200
#: Where the run's output splits into lines: after "\n", or after a "\r" not followed by "\n".
_LINE_END = re.compile(r"(?<=\n)|(?<=\r)(?!\n)")
#: Outline thickness of a mask preview in DISPLAYED pixels.
_OUTLINE_PX = 2
#: Display height of the first-view canvas in "Add your own".
_CANVAS_PX = 440
#: Click marker radius, as a fraction of the image's short side.
_MARKER_FRAC = 0.012
_POSITIVE_RGB, _NEGATIVE_RGB = (60, 220, 90), (240, 70, 70)
#: How often (seconds) the segmentation's progress bar is redrawn while SAM3 works.
_BAR_TICK = 0.25
#: "Add your own"'s line under the image: before any segmentation, and after a change to the
#: prompt the masks shown do not reflect yet.
_FIRST_PROMPT = "Type names above or click objects on the image, then press **Segment**."
_PENDING = "Changed: press **Segment** to update the masks."
#: "Add your own"'s explanation of the two ways to mark objects, once, beside the upload.
_HOW_IT_WORKS = """**A name** finds every match: “mug” finds both mugs.

**A click** makes one object, or refines the one you pick: Add grows, Carve cuts.

Mix both freely: nothing runs until **Segment**."""

#: About the width of the left column, in px (the selected scene's gallery fills it).
_PANEL_PX = 370
#: The most height the selected scene's views take.
_SELECTED_MAX_PX = 340
#: Mask outlines are drawn for an image shown at least this big: thinner ones would vanish in
#: the enlarged view, thicker ones cover a small tile.
_OUTLINE_MIN_SHOWN_PX = 256
def palette():
    """The DAVIS palette: instance id -> colour, as the bundled masks use."""
    pal = []
    for i in range(256):
        c, cid = [0, 0, 0], i
        for j in range(8):
            for k in range(3):
                c[k] |= ((cid >> k) & 1) << (7 - j)
            cid >>= 3
        pal += c
    return pal


#: CSS giving the k-th object chip ("Add your own") the palette colour of object id k, as its
#: mask has on the image (ids run 1..N in chip order).
_CHIP_COLOURS = "\n".join(
    f".gradio-container .seg-chips label:nth-child({k})::before {{ background: "
    f"rgb({', '.join(map(str, palette()[3 * k:3 * k + 3]))}); }}" for k in range(1, 25))
_CSS = f"""
/* The selected scene: every view whole, in as many columns as their number asks (_columns),
   each numbered. A click enlarges one. */
.scene-summary, .scene-summary p, .live-note, .live-note p {{ text-align: center; }}
.summary {{ display: flex; flex-wrap: wrap; justify-content: center; align-items: center;
  gap: 6px 10px; }}
.summary > span {{ color: var(--body-text-color-subdued); }}
.summary .chip {{ display: inline-flex; align-items: center; gap: 6px; padding: 1px 9px;
  border-radius: 99em; background: var(--block-background-fill);
  border: 1px solid var(--block-border-color); color: var(--body-text-color); }}
.summary .chip i {{ width: 8px; height: 8px; border-radius: 50%; }}
.scene-tiles .grid-wrap {{ height: auto !important; min-height: 0 !important;
  max-height: none !important; overflow: hidden !important; }}
.scene-tiles .grid-wrap:has(.grid-container > :nth-child(17)) {{
  max-height: {_SELECTED_MAX_PX + 24}px !important; overflow-y: auto !important; }}
.scene-tiles .grid-container {{ grid-template-columns: minmax(0, 1fr) !important;
  grid-template-rows: none !important; grid-auto-rows: auto !important; gap: 6px !important; }}
.scene-tiles .grid-container:has(> :nth-child(2)) {{
  grid-template-columns: repeat(2, minmax(0, 1fr)) !important; }}
.scene-tiles .grid-container:has(> :nth-child(5)) {{
  grid-template-columns: repeat(3, minmax(0, 1fr)) !important; }}
.scene-tiles .grid-container:has(> :nth-child(10)) {{
  grid-template-columns: repeat(4, minmax(0, 1fr)) !important; }}
.scene-tiles .grid-container .gallery-item, .scene-tiles .grid-container .thumbnail-item {{
  width: 100%; height: auto !important; aspect-ratio: auto !important; }}
.scene-tiles .grid-container .thumbnail-item {{ position: relative; border-radius: 8px;
  overflow: hidden; }}
.scene-tiles .grid-container .thumbnail-item img {{ width: 100%; height: auto !important;
  display: block; }}
/* Every view whole under one cap on the gallery's height (a portrait one would take the
   page): a tile's share of it, by the rows its columns make (up to 16 views; more scroll). */
.scene-tiles .grid-container img {{ object-fit: contain; max-height: {_SELECTED_MAX_PX}px; }}
.scene-tiles .grid-container:has(> :nth-child(3)) img {{
  max-height: {(_SELECTED_MAX_PX - 6) // 2}px; }}
.scene-tiles .grid-container:has(> :nth-child(5)) img {{
  max-height: {(_SELECTED_MAX_PX - 12) // 3}px; }}
.scene-tiles .grid-container:has(> :nth-child(10)) img {{
  max-height: {(_SELECTED_MAX_PX - 18) // 4}px; }}
.gradio-container .scene-tiles .grid-container .thumbnail-item {{ cursor: zoom-in;
  transition: box-shadow .15s ease; }}
.gradio-container .scene-tiles .grid-container .thumbnail-item:hover {{
  box-shadow: 0 0 0 2px var(--color-accent) !important; }}
/* A clicked view enlarged over the dimmed page, the tiles left as they are: Gradio's preview,
   lifted out of the panel (its keys and the click outside: LIGHTBOX_JS). */
.gradio-container .scene-tiles .preview {{ position: fixed; inset: 0; z-index: 1000;
  width: auto; height: auto; padding: 56px 24px 20px; gap: 12px; cursor: zoom-out;
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  border-radius: 0; background: rgba(0, 0, 0, .72); backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px); }}
.gradio-container .scene-tiles .preview::before,   /* Gradio's own wash */
.gradio-container .scene-tiles .preview::after {{ content: none !important; }}
.gradio-container .scene-tiles .preview .media-button {{ flex: 0 1 auto; min-height: 0;
  width: auto; height: auto !important; max-width: 100%; display: flex; cursor: default; }}
.gradio-container .scene-tiles .preview .media-button img {{ width: auto; height: auto;
  min-width: min(60vw, 560px); max-width: min(100%, 1100px); max-height: calc(100vh - 190px);
  object-fit: contain; border-radius: 12px; }}
.gradio-container .scene-tiles .preview .caption {{ flex: none; padding: 2px 12px;
  border-radius: 99em; background: rgba(0, 0, 0, .55); color: #fff; font-size: 12px;
  font-weight: 600; font-variant-numeric: tabular-nums; }}
.gradio-container .scene-tiles .preview .thumbnails {{ position: static; flex: none;
  width: auto; max-width: 100%; height: auto; padding: 4px; gap: 8px; cursor: default; }}
.gradio-container .scene-tiles .preview .thumbnail-small {{ width: 52px; height: 52px;
  border: 0; border-radius: 8px; opacity: .6; overflow: hidden; }}
.gradio-container .scene-tiles .preview .thumbnail-small:hover {{ opacity: 1; }}
.gradio-container .scene-tiles .preview .thumbnail-small.selected {{ opacity: 1;
  box-shadow: 0 0 0 2px var(--color-accent) !important; }}
.gradio-container .scene-tiles .preview:not(:has(.thumbnail-small + .thumbnail-small))
  :is(.thumbnails, .caption) {{ display: none; }}   /* a single image */
.gradio-container .scene-tiles .preview .icon-button-wrapper {{ position: absolute; top: 14px;
  right: 16px; padding: 2px; gap: 2px; border: 1px solid var(--block-border-color);
  border-radius: 99em; background: var(--background-fill-primary); box-shadow: none; }}
.gradio-container .scene-tiles .preview .icon-button-wrapper button {{ width: 28px;
  height: 28px; border-radius: 99em; }}
.scene-tiles .grid-container .caption-label {{ position: absolute; top: 4px; left: 4px;
  right: auto; bottom: auto;
  max-width: calc(100% - 8px); padding: 1px 6px; border: 0; border-radius: 99em;
  background: rgba(0, 0, 0, .62); color: #fff; font-size: 10px; font-weight: 600;
  font-variant-numeric: tabular-nums; line-height: 1.5; pointer-events: none; }}
.scene-card button, .scene-card .image-frame {{ width: 100%; height: 100%; }}
/* The canvas fills its box as Gradio's click position assumes ("contain"): its default,
   scale-down, leaves a smaller image at its own size, and every click lands off. */
.gradio-container .mask-canvas img {{ object-fit: contain !important; width: 100%;
  height: 100%; }}
.scene-card img {{ object-fit: contain !important; width: 100%; height: 100%; }}
/* "Add your own": a dashed card of the examples' height. */
.gradio-container button.add-card {{ width: {_CARD_PX}px; height: {_CARD_PX}px;
  font-size: 13px; font-weight: 600; white-space: normal;
  border: 1.5px dashed var(--body-text-color-subdued) !important;
  border-radius: 12px; background: transparent !important; box-shadow: none !important; }}
.gradio-container button.add-card:hover, .gradio-container button.add-card.selected {{
  border-color: var(--color-accent) !important; color: var(--color-accent) !important; }}
/* The cards: one row, scrolled sideways, each at its own width so every image shows whole
   (Gradio would stretch a row's children to equal shares). */
.gradio-container .scene-row {{ flex-wrap: nowrap !important; justify-content: flex-start;
  overflow-x: auto; overflow-y: hidden; scrollbar-width: thin;
  padding: 8px 10px 14px; margin: -8px -10px -14px; }}   /* room for the cards' shadows */
.gradio-container .scene-row > .scene-cell {{ flex: 0 0 auto !important; min-width: 0 !important;
                                            max-width: 100%; }}
/* An example's name on its card, as the views are numbered. */
.gradio-container .scene-card label.float {{ top: auto; bottom: 5px; left: 5px;
  max-width: calc(100% - 10px); padding: 1px 7px; border-radius: 99em; border: 0;
  background: rgba(0, 0, 0, .62) !important; color: #fff; font-size: 11px; font-weight: 600;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; box-shadow: none; }}
.gradio-container .scene-card label.float span {{ display: none; }}
.gradio-container .scene-card [data-testid="block-label"] svg {{ display: none; }}
/* The scene gallery and "Add your own", each one panel like the settings. */
.gradio-container .tile-panel, .gradio-container .add-panel {{ padding: 14px;
  border-radius: 12px; border: 1px solid var(--block-border-color);
  background: var(--block-background-fill); box-shadow: var(--glass-shadow); gap: 8px; }}
/* The scene gallery's title, and on its line the modes as its tabs: text with the active
   one underlined. */
.gradio-container .gallery-tabs {{ gap: 2px !important; flex-wrap: wrap; align-items: center;
  margin-bottom: -6px; }}
.gradio-container .gallery-tabs > * {{ flex: 0 0 auto !important; min-width: 0 !important;
  width: auto !important; }}
.gradio-container .gallery-tabs .section-title {{ margin: 0 10px 0 0; line-height: 24px; }}
.gradio-container .gallery-tabs > button.gallery-tab {{
  background: transparent !important; box-shadow: none !important;
  border: 0 !important; border-bottom: 2px solid transparent !important; border-radius: 0;
  padding: 2px 8px; min-height: 0; line-height: 18px; font-size: 13px; font-weight: 600;
  color: var(--body-text-color-subdued) !important; }}
.gradio-container .gallery-tabs > button.gallery-tab:hover {{
  color: var(--body-text-color) !important; }}
.gradio-container .gallery-tabs > button.gallery-tab.primary {{
  color: var(--color-accent) !important; border-bottom-color: var(--color-accent) !important; }}
.gradio-container .gallery-tabs > button.gallery-tab:disabled {{ opacity: .45; }}
/* The folders the scenes come from (--dev), a segmented control at the end of that line, no
   taller than its tabs. */
.gradio-container .gallery-tabs > .scene-source {{ margin-left: auto; max-width: 100%; }}
.gradio-container .scene-source .segmented .wrap {{ height: auto; }}
.gradio-container .scene-source .segmented label {{ height: 22px; padding: 0 11px;
  font-size: 12px; }}
/* On a phone the gallery's title takes its own line, the tabs one line under it, the
   sources the next. */
@media (max-width: 520px) {{
  div.gallery-tabs.gallery-tabs > div:first-child {{ flex-basis: 100% !important;
    width: 100% !important; }}
  div.gallery-tabs.gallery-tabs > .scene-source {{ margin: 6px 0 2px; }}
  div.gallery-tabs.gallery-tabs > .scene-source .segmented label {{ padding: 0 8px; }}
}}
/* Under the 3D view (--dev): its two switches, then one panel with the run's steps and log,
   the log a line high until there is one. */
.gradio-container .view-toggles {{ flex-wrap: wrap; gap: 4px 20px; padding: 0 2px; }}
.gradio-container .view-toggles > * {{ flex: 0 0 auto !important; min-width: 0 !important;
  width: auto !important; margin: 0 !important; }}
.gradio-container .view-toggles label span {{ font-size: 12px; color: var(--body-text-color-subdued); }}
.gradio-container .run-details {{ padding: 12px 14px 14px; gap: 12px; border-radius: 12px;
  border: 1px solid var(--block-border-color); background: var(--block-background-fill);
  box-shadow: var(--glass-shadow); }}
.gradio-container .run-steps:not(:has(.steps)) {{ display: none; }}
.steps {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px; font-size: 11px; }}
.steps > b {{ margin-right: 4px; font-size: 12px; font-weight: 600;
  font-variant-numeric: tabular-nums; }}
.steps > span {{ display: inline-flex; align-items: center; gap: 6px; padding: 2px 9px;
  border-radius: 99em; border: 1px solid var(--block-border-color);
  color: var(--body-text-color); }}
.steps > span::before {{ content: ""; width: 6px; height: 6px; border-radius: 50%;
  background: var(--color-accent); }}
.steps > .running {{ border-color: var(--color-accent); font-weight: 600;
  background: color-mix(in srgb, var(--color-accent) 14%, var(--block-background-fill)); }}
.steps > .pending {{ color: var(--body-text-color-subdued); }}
.steps > .pending::before {{ background: none;
  box-shadow: inset 0 0 0 1px var(--body-text-color-subdued); }}
.gradio-container .block.run-log {{ padding: 0; border: 0 !important; background: none;
  box-shadow: none !important; border-radius: 0 !important; overflow: visible !important; }}
.gradio-container .run-details .form {{ border-radius: 0; overflow: visible !important; }}
.gradio-container .run-log .icon-button-wrapper {{ top: -5px; right: 0; border: 0;
  background: none; box-shadow: none; }}
.gradio-container .run-log [data-testid="block-info"] {{ margin-bottom: 6px; font-size: 11px;
  font-weight: 600; letter-spacing: .7px; text-transform: uppercase;
  color: var(--body-text-color-subdued); }}
.gradio-container .run-log textarea {{ padding: 10px 12px; border-radius: 8px;
  background: var(--demo-surface) !important;
  font: 11px/1.55 var(--font-mono); white-space: pre; overflow: auto !important;
  scrollbar-width: thin; resize: none; color: var(--body-text-color);
  -webkit-text-fill-color: currentColor; }}
.gradio-container .run-log textarea:placeholder-shown {{ height: 38px !important;
  min-height: 0; overflow: hidden !important; }}
/* A long run's note under Reconstruct. */
.long-note, .long-note p, .upload-note, .upload-note p {{ font-size: 12px;
  color: var(--body-text-color-subdued); }}
/* A failed run's report button, its note beside it (hidden while its children are). */
.gradio-container .report-row {{ align-items: center; gap: 10px; flex-wrap: wrap; }}
.gradio-container .report-row:not(:has(> :not(.hidden))) {{ display: none; }}
.gradio-container .report-row > * {{ flex: 0 1 auto !important; min-width: 0 !important; }}
.report-note, .report-note p {{ color: var(--body-text-color-subdued); font-size: 12px; }}
/* Nothing to say yet under the 3D view: no room taken. */
.gradio-container .view-column .run-status:not(:has(p)) {{ display: none; }}
.gradio-container .add-panel .block:not(.hide-container) {{ box-shadow: none; }}
.gradio-container .add-panel [data-testid="block-label"] {{ background: transparent !important;
  box-shadow: none !important; }}
/* The strip of an upload's views: each whole, in tiles of one height. */
.gradio-container .strip .thumbnail-item {{ height: 120px !important;
  aspect-ratio: auto !important; }}
.gradio-container .strip .thumbnail-item img {{ object-fit: contain !important; width: 100%;
  height: 100%; }}
.field-title {{ font-size: 12px; color: var(--body-text-color-subdued); margin: 2px 0; }}
/* "Add your own"'s controls, one system: every control 34 px high and a pill; secondary
   buttons, chips and the Add / Carve switch outlined on the panel's colour; the selected chip
   and switch side tinted with the accent; the primary actions (Segment, Add to scenes)
   filled with it; the text boxes outlined like the buttons. */
.gradio-container .seg-tools {{ flex-wrap: wrap; align-items: center; gap: 8px; }}
.gradio-container .seg-tools > * {{ flex: 0 0 auto !important; min-width: 0 !important;
  width: auto !important; max-width: 100%; }}
.gradio-container .seg-tools > button.seg-go {{ margin-left: auto; }}
/* The row over the image: what a click does, then Segment at its end. */
.gradio-container .seg-run {{ flex-wrap: nowrap; }}
.gradio-container .seg-run > .pt-note {{ flex: 1 1 auto !important; }}
.gradio-container button.seg-go, .gradio-container button.seg-quiet {{ height: 34px;
  min-height: 0; padding: 0 16px; border-radius: 99em; font-size: 13px; line-height: 1;
  box-shadow: none !important; transform: none !important; }}
.gradio-container button.seg-go {{ min-width: 120px; font-weight: 600; }}
.gradio-container button.seg-quiet {{ background: var(--block-background-fill) !important;
  border: 1px solid var(--block-border-color) !important; color: var(--body-text-color);
  font-weight: 500; }}
.gradio-container button.seg-quiet:hover {{
  background: var(--background-fill-secondary) !important; }}
.gradio-container .segmented .wrap, .gradio-container .seg-chips .wrap {{ display: flex;
  flex-wrap: wrap; align-items: center; }}
.gradio-container .segmented .wrap {{ gap: 2px; padding: 2px; height: 34px;
  box-sizing: border-box; border-radius: 99em; background: var(--block-background-fill);
  border: 1px solid var(--block-border-color); }}
.gradio-container .seg-chips .wrap {{ gap: 6px; padding: 2px; }}   /* a selected chip's ring */
.gradio-container .segmented label, .gradio-container .seg-chips label {{ display: inline-flex;
  align-items: center; gap: 7px; margin: 0; padding: 0 14px; border-radius: 99em;
  cursor: pointer; font-size: 13px; font-weight: 500; box-shadow: none !important;
  color: var(--body-text-color); flex: 0 0 auto !important; width: auto !important;
  min-width: 0 !important; justify-content: flex-start !important; }}
.gradio-container .segmented label span, .gradio-container .seg-chips label span {{
  margin: 0 !important; }}
.gradio-container .segmented label {{ height: 28px; border: 0 !important;
  background: transparent !important; }}
.gradio-container .seg-chips label {{ height: 34px; box-sizing: border-box;
  border: 1px solid var(--block-border-color) !important;
  background: var(--block-background-fill) !important; }}
.gradio-container .segmented label.selected, .gradio-container .seg-chips label.selected {{
  background: color-mix(in srgb, var(--color-accent) 14%, var(--block-background-fill))
    !important; color: var(--body-text-color); font-weight: 600; }}
.gradio-container .seg-chips label.selected {{ border-color: var(--color-accent) !important; }}
/* The radio itself takes no room (the label stays its click target): Gradio's own rule would
   keep it in the flow, a gap before each label's text. */
.gradio-container .segmented label input, .gradio-container .seg-chips label input {{
  position: absolute !important; opacity: 0; width: 0 !important; height: 0 !important;
  margin: 0 !important; pointer-events: none; }}
/* Each mark as the image draws it: Add a filled green dot, Carve a red ring; each object chip
   its mask's colour (ringed, or a dark one would vanish on a dark chip); "+ New object"
   dashed, with no dot. */
.gradio-container .seg-mode label::before, .gradio-container .seg-chips label::before {{
  content: ""; width: 10px; height: 10px; border-radius: 50%; box-sizing: border-box; }}
.gradio-container .seg-mode label:nth-child(1)::before {{ background: rgb{_POSITIVE_RGB}; }}
.gradio-container .seg-mode label:nth-child(2)::before {{
  border: 2px solid rgb{_NEGATIVE_RGB}; }}
{_CHIP_COLOURS}
.gradio-container .seg-chips label::before {{ box-shadow: 0 0 0 1px rgba(128, 128, 128, .55); }}
.gradio-container .seg-chips label:last-child {{ border-style: dashed !important; }}
.gradio-container .seg-chips label:last-child::before {{ content: none; }}
/* The text boxes (names; a new object's name) as the controls: no block around them. */
.gradio-container .seg-tools > .seg-names, .gradio-container .seg-tools > .seg-name {{
  margin: 0 !important; padding: 0 !important; border: 0 !important;
  background: transparent !important; box-shadow: none !important; min-width: 0 !important; }}
.gradio-container .seg-tools > .seg-names {{ flex: 1 1 auto !important; }}
.gradio-container .seg-tools > .seg-name {{ width: 150px !important; }}
.gradio-container .seg-names input, .gradio-container .seg-names textarea,
.gradio-container .seg-name input, .gradio-container .seg-name textarea {{
  height: 34px !important; min-height: 0 !important; padding: 6px 16px !important;
  box-sizing: border-box; border-radius: 99em; font-size: 13px; line-height: 20px;
  resize: none; background: var(--block-background-fill) !important;
  border: 1px solid var(--block-border-color) !important; box-shadow: none !important; }}
.gradio-container .seg-names input:focus, .gradio-container .seg-names textarea:focus,
.gradio-container .seg-name input:focus, .gradio-container .seg-name textarea:focus {{
  border-color: var(--color-accent) !important; }}
.pt-note, .pt-note p {{ font-size: 13px; margin: 0; color: var(--body-text-color-subdued); }}
.seg-or {{ font-size: 13px; color: var(--body-text-color-subdued); white-space: nowrap;
  line-height: 34px; }}
.gradio-container .seg-tools > .seg-or-wrap {{ align-self: center; }}
/* Segment with nothing new to segment: grey, as the quiet buttons, and inactive. */
.gradio-container button.seg-go:disabled {{ opacity: 1; cursor: default;
  background: var(--block-background-fill) !important;
  border: 1px solid var(--block-border-color) !important;
  color: var(--body-text-color-subdued) !important; }}
/* The steps of "Add your own", numbered. */
.seg-step {{ display: flex; align-items: center; gap: 8px; margin: 2px 0;
  font-size: 13px; font-weight: 600; color: var(--body-text-color); }}
.seg-step b {{ display: inline-grid; place-items: center; width: 20px; height: 20px;
  border-radius: 50%; background: var(--color-accent); color: #fff; font-size: 11px; }}
/* "How it works", beside the upload. */
.gradio-container .add-panel .block.seg-guide {{ padding: 10px 14px; border: 0;
  border-radius: 10px; background: var(--background-fill-secondary); }}
.gradio-container .seg-guide .prose {{ background: none; padding: 0; }}
.seg-guide p {{ margin: 0 0 4px; font-size: 13px; line-height: 1.5;
  color: var(--body-text-color-subdued); }}
.seg-guide strong {{ color: var(--body-text-color); }}
/* Step 3, under both columns: its title, then its buttons at the end. */
.gradio-container .seg-final {{ align-items: center; gap: 8px; flex-wrap: wrap;
  border-top: 1px solid var(--block-border-color); padding-top: 12px; margin-top: 4px; }}
.gradio-container .seg-final > * {{ flex: 0 0 auto !important; min-width: 0 !important;
  width: auto !important; }}
.gradio-container .seg-final > :first-child {{ flex: 1 1 auto !important; }}
/* A phone: Segment a full line over the image; the image box as tall as its image, not a
   fixed height with bands; step 3's title on its own line, its two buttons sharing the
   next. (Inside @media, a selector must not name .gradio-container: Gradio prefixes it.) */
@media (max-width: 600px) {{
  div.seg-run.seg-run {{ flex-wrap: wrap; }}
  div.seg-run.seg-run > button {{ flex: 1 1 100% !important; }}   /* Segment, a full line */
  div.seg-final.seg-final > :first-child {{ flex: 1 1 100% !important; }}
  div.seg-final.seg-final > button {{ flex: 1 1 0 !important; }}
  div.mask-canvas.mask-canvas, div.mask-canvas.mask-canvas .image-container,
  div.mask-canvas.mask-canvas .image-frame {{ height: auto !important; }}
  div.mask-canvas.mask-canvas img {{ height: auto !important; }}
}}
/* SAM3's progress under the image while it segments: an accent fill (a sliding stripe while
   it loads or waits), the stage on it. */
.seg-bar {{ position: relative; height: 22px; border-radius: 99em; overflow: hidden;
  background: var(--block-border-color); }}
.seg-bar .seg-fill {{ position: absolute; inset: 0 auto 0 0; background: var(--color-accent);
  opacity: .85; transition: width {_BAR_TICK}s linear; }}
.seg-bar .seg-busy {{ width: 30%; animation: seg-slide 1.2s ease-in-out infinite; }}
@keyframes seg-slide {{ from {{ left: -30%; }} to {{ left: 100%; }} }}
.seg-bar span {{ position: relative; display: block; padding: 0 12px; line-height: 22px;
  font-size: 12px; font-weight: 600; color: var(--body-text-color);
  font-variant-numeric: tabular-nums; white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; }}
/* The 3D view stays beside the settings as they scroll, filling the window's height. (Inside
   @media, a selector must not name .gradio-container: Gradio prefixes it.) */
@media (min-width: 900px) {{
  div.view-column.view-column {{ position: sticky; top: 72px; align-self: flex-start; }}
}}
/* The results: one panel under the status, its downloads sharing the width. */
.view-column .section-title {{ margin-top: 2px; }}
.downloads {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 10px; margin-top: 14px; padding: 14px; border-radius: 12px;
  border: 1px solid var(--block-border-color); background: var(--block-background-fill);
  box-shadow: var(--glass-shadow); }}
.downloads a.download {{ display: flex; align-items: center; gap: 10px; padding: 10px 14px;
  border-radius: 8px; background: var(--button-secondary-background-fill);
  box-shadow: var(--glass-shadow-sm); color: var(--body-text-color) !important;
  text-decoration: none !important; font-weight: 500;
  transition: background .15s ease, transform .1s ease; }}
.downloads a.download:hover {{ background: var(--button-secondary-background-fill-hover);
  transform: translateY(-1px); }}
.downloads a.download svg {{ flex: none; color: var(--color-accent); }}
.downloads a.download > * {{ margin-top: 0; margin-bottom: 0; line-height: 20px; }}
.downloads small {{ margin-left: auto; color: var(--body-text-color-subdued); font-weight: 400;
  font-variant-numeric: tabular-nums; white-space: nowrap; }}
/* Advanced follows the settings above it at once: their own padding is the gap. */
.gradio-container .controls-tile {{ gap: 0; }}
.gradio-container .block.advanced {{ background: transparent; border: none !important;
  box-shadow: none !important; padding: 0 12px 10px !important; margin-top: -4px !important;
  overflow: visible !important; }}
.gradio-container .advanced > button.label-wrap {{ padding: 0; }}
.gradio-container .advanced .block:not(.advanced) {{ padding-left: 0; padding-right: 0; }}
{gc.CSS}
"""


def _shown(on: bool):
    """A component's ``visible`` that a handler may change later: ``"hidden"``, not False, when
    off (Gradio 6 leaves a ``visible=False`` component unmounted, and replays earlier hide
    updates on it when it is first shown)."""
    return True if on else "hidden"


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


# --- images and masks ------------------------------------------------------------------

def _downscaled(img: Image.Image):
    """An RGB array, downscaled to ``MAX_SIDE`` on its long side."""
    img = img.convert("RGB")
    scale = MAX_SIDE / max(img.size)
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    return np.array(img)


def load_view(path):
    """An RGB image, upright (a phone photo's EXIF orientation applied), downscaled to
    ``MAX_SIDE`` on its long side."""
    try:   # decoding happens as it is converted: a damaged file fails there
        return _downscaled(ImageOps.exif_transpose(Image.open(path)))
    except (OSError, ValueError, Image.DecompressionBombError):   # OSError: unidentified too
        raise gr.Error(f"{Path(path).name} could not be read as an image: upload JPEG, PNG, "
                       "WebP or AVIF.") from None


def same_size(views):
    """``views`` (RGB arrays) at one size: as they are when they already share one, else each
    cropped at its centre to the views' median aspect ratio and resized to the smallest long
    side among them (SAM3 and the reconstruction take one size for all views)."""
    if len({v.shape for v in views}) <= 1:
        return views
    aspect = float(np.median([v.shape[1] / v.shape[0] for v in views]))
    side = min(max(v.shape[:2]) for v in views)
    size = (side, round(side / aspect)) if aspect >= 1 else (round(side * aspect), side)
    return [np.array(ImageOps.fit(Image.fromarray(v), size, Image.LANCZOS)) for v in views]


def load_clip(path, n: int):
    """Up to ``n`` frames evenly spaced over a video, as ``load_view`` loads an image."""
    import cv2
    cap, total = cv2.VideoCapture(str(path)), 0
    while cap.grab():   # counted: a container's own count can be missing (WebM)
        total += 1
    cap.release()
    keep = set(np.linspace(0, total - 1, min(n, total)).round().astype(int).tolist())
    cap, frames = cv2.VideoCapture(str(path)), []
    try:
        for i in range(total):
            if cap.grab() and i in keep and (frame := cap.retrieve()[1]) is not None:
                frames.append(_downscaled(Image.fromarray(frame[..., ::-1])))
    finally:
        cap.release()
    if not frames:
        raise gr.Error(f"{Path(path).name} could not be read as a video: upload MP4, MOV or "
                       "WebM, or its frames as images.")
    return frames


def _clip_note() -> str:
    """How an uploaded clip becomes frames, said under its upload box (``load_clip``,
    ``load_view``; the host's ``CLIP_FRAMES``, and ``CLIP_FRAME_RANGE`` when it limits a
    clip's frames)."""
    n = method.CLIP_FRAMES
    span = getattr(method, "CLIP_FRAME_RANGE", None)
    return (f"A video is read as {n} frames, evenly spaced from its first frame to its last "
            f"(a 4-second clip: one about every {4 / max(n - 1, 1):.2g} s), so a short clip of one "
            "motion works best. Frames uploaded as images are used as they are, in file-name "
            f"order{f' ({span[0]} to {span[1]} of them)' if span else ''}. Each frame is "
            f"downscaled to at most {MAX_SIDE} px on its long side.")


def _is_video(path) -> bool:
    return Path(path).suffix.lower() in _VIDEO_EXTS


def save_mask(mask, path):
    img = Image.fromarray(mask.astype(np.uint8)).convert("P")   # ids kept; palette below
    img.putpalette(palette())
    img.save(path)


def _fit(im: Image.Image, size=None, resample=Image.BILINEAR, max_side=_PREVIEW_MAX):
    """Downscale to ``size``, or to fit ``max_side``, for the browser."""
    if size is None:
        if max(im.size) <= max_side:
            return im
        s = max_side / max(im.size)
        size = tuple(max(1, round(d * s)) for d in im.size)
    return im if im.size == size else im.resize(size, resample)


def _instance_borders(ids: np.ndarray, shown_px: int) -> np.ndarray:
    """True on the object side of every instance boundary: an outline per instance, about
    ``_OUTLINE_PX`` thick where the image is shown ``shown_px`` on its long side."""
    from scipy.ndimage import grey_dilation, grey_erosion
    width = max(1, round(_OUTLINE_PX * max(ids.shape) / shown_px))
    size = 2 * width + 1
    return (grey_dilation(ids, size=size) != grey_erosion(ids, size=size)) & (ids > 0)


def _columns(n: int) -> int:
    """Columns of the selected scene's gallery for ``n`` views (as ``_CSS`` lays it out)."""
    return 1 if n == 1 else 2 if n <= 4 else 3 if n <= 9 else 4


def _preview(rgb_path: Path, mask_path: Path, shown_px: int):
    """``(overlay, ids)``: the RGB outlined in its instances' palette colours, and the ids.
    ``mask_path`` is ``rgb_path`` where the mask is the image's alpha: one object."""
    rgb_im = Image.open(rgb_path)
    mask_im = (rgb_im.getchannel("A").point(lambda a: int(a > 127)) if mask_path == rgb_path
               else Image.open(mask_path))
    rgb_im = _fit(rgb_im.convert("RGB"))
    mask_im = _fit(mask_im, rgb_im.size, Image.NEAREST)
    rgb = np.array(rgb_im, dtype=np.float32)
    ids = np.array(mask_im)
    colours = np.zeros((256, 3), np.uint8)
    pal = mask_im.getpalette()
    if pal:
        flat = np.array(pal, np.uint8).reshape(-1, 3)
        colours[:len(flat)] = flat
    else:
        colours[1:] = (255, 0, 0)
    overlay = np.where(_instance_borders(ids, shown_px)[..., None],
                       colours[ids].astype(np.float32), rgb)
    return overlay.astype(np.uint8), {int(i) for i in np.unique(ids) if i}


def _live_overlay(base, ids: np.ndarray):
    """``base`` with each instance tinted and outlined in its palette colour (the live preview)."""
    rgb = np.asarray(base, np.float32)
    colours = np.array(palette(), np.uint8).reshape(-1, 3)[ids].astype(np.float32)
    out = np.where((ids > 0)[..., None], 0.6 * rgb + 0.4 * colours, rgb)
    out = np.where(_instance_borders(ids, _CANVAS_PX)[..., None], colours, out)
    return out.astype(np.uint8)


def _legend(masks, classes) -> str:
    """The objects the masks hold, each a chip of its overlay colour and its name."""
    ids = sorted({int(i) for m in masks for i in np.unique(m) if i})
    colours = np.array(palette(), np.uint8).reshape(-1, 3)
    chips = (f'<span style="color:rgb({",".join(map(str, colours[i]))})">⬤</span> '
             f'{html.escape(str(classes.get(str(i), {}).get("class", i)))}' for i in ids)
    return f"{_count(len(ids), 'object')}: " + " · ".join(chips)


_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth",
             "ninth", "tenth")


def _partial_objects(masks, classes) -> dict[int, str]:
    """A clip's objects not visible in every frame, ``{id: note}`` ("a second “camel”, seen
    in 6 of 16 frames"). A dynamic scene takes only objects visible throughout: its motion is
    fitted from every frame."""
    notes = {}
    for key, c in classes.items():
        seen = sum(bool((m == int(key)).any()) for m in masks)
        if seen < len(masks):
            nth = c.get("instance", 1)
            who = (f"a {_ORDINALS[nth - 1]} “{c['class']}”" if 1 < nth <= len(_ORDINALS)
                   else f"“{c['class']}” #{nth}" if nth > 1 else f"“{c['class']}”")
            notes[int(key)] = f"{who}, seen in {seen} of {len(masks)} frames"
    return notes


def _left_out(notes) -> str:
    """What ``_partial_objects`` found, as the line saying they are left out."""
    text = "; ".join(notes.values())
    return (f"{text[0].upper()}{text[1:]}: left out, as a clip's objects must be visible in "
            "every frame.")


def _keep_objects(masks, classes, keep):
    """``(masks, classes)`` with only the ids in ``keep``, renumbered 1..N in order (each
    name's instances too)."""
    lut, kept, counts = np.zeros(256, np.uint8), {}, {}
    for new_id, old_id in enumerate(sorted(keep), start=1):
        lut[old_id] = new_id
        name = classes[str(old_id)]["class"]
        counts[name] = counts.get(name, 0) + 1
        kept[str(new_id)] = {"class": name, "instance": counts[name]}
    return [lut[m] for m in masks], kept


def _upload_list(uploads):
    return [uploads] if isinstance(uploads, str) else list(uploads or [])


def _names(classes) -> list[str]:
    """The comma-separated object names typed."""
    return [n.strip() for n in (classes or "").split(",") if n.strip()]


def _upload_frames(uploads):
    """``(views, why not)``: an upload's views (a video's frames, sampled as ``prepare``
    samples them) at preview size, for the live masks; ``[]`` and the reason when they cannot
    be read."""
    paths = sorted(_upload_list(uploads), key=lambda p: _natural_key(Path(p).name))
    try:
        views = (load_clip(paths[0], method.CLIP_FRAMES) if paths and _is_video(paths[0])
                 else same_size([load_view(f) for f in paths]))
    except gr.Error as exc:
        return [], exc.message
    return [np.asarray(_fit(Image.fromarray(v))) for v in views], ""


# --- prompts by clicks: a plain list of entries, the last one being clicked ---------------
# An object: {"name", "view", "points" (relative x, y on that view), "labels" (1 adds, 0
# carves), "target"}: ``target`` None for a new object, else ``[view, x, y]``, a point inside
# the found object the clicks refine. A removal: {"remove": True, "view", "points": [one
# point], "labels": []}, which drops the object covering that point.

def _copy(entries):
    return [dict(e, points=list(e["points"]), labels=list(e["labels"])) for e in entries or []]


def _pt_add(entries, rel_xy, kind: str, name: str, view: int, target):
    """``entries`` with a click of ``kind`` ("add", "carve") at ``rel_xy`` on ``view``, for
    ``target`` (None: the new object being clicked). It joins the last entry when that one is
    for the same object on the same view, else starts one."""
    entries = _copy(entries)
    last = entries[-1] if entries else None
    if (last is None or last.get("remove") or last.get("target") != target
            or (last["points"] and last["view"] != view)):
        entries.append({"name": name or "object", "view": view, "points": [], "labels": [],
                        "target": target})
    entries[-1]["view"] = view
    entries[-1]["points"].append([float(rel_xy[0]), float(rel_xy[1])])
    entries[-1]["labels"].append(1 if kind == "add" else 0)
    return entries


def _pt_new_object(entries, name: str, view: int):
    """``entries`` with an empty new object last, which the next clicks build."""
    entries = _copy(entries)
    last = entries[-1] if entries else None
    if last and not last.get("remove") and not last["points"] and last.get("target") is None:
        return entries
    return entries + [{"name": name or "object", "view": view, "points": [], "labels": [],
                       "target": None}]


def _pt_remove(entries, target):
    return _copy(entries) + [{"remove": True, "view": target[0], "points": [target[1:]],
                              "labels": []}]


def _pt_undo(entries):
    entries = _copy(entries)
    while entries and not entries[-1]["points"]:
        entries.pop()
    if entries:
        entries[-1]["points"].pop()
        if entries[-1]["labels"]:
            entries[-1]["labels"].pop()
        if not entries[-1]["points"]:
            entries.pop()
    return entries


def _clicked(entries):
    """The clicks that change a segmentation: a new object's adding ones, any of a found
    object's."""
    return [e for e in entries or [] if not e.get("remove") and e["points"]
            and (e.get("target") or 1 in e["labels"])]


def _prompt_of(classes, entries):
    """What a segmentation reads of the prompt: the names, the clicks that change it, the
    removals. Two prompts equal in this give the same masks."""
    return _names(classes), _clicked(entries), _removed(entries)


def _segment_button(classes, entries, ran):
    """``(status line, Segment)``: Segment active (the accent) while the prompt differs from
    the one the masks shown come from (``ran``, None before any), else grey and inactive; the
    line says the masks are behind, and is left as it is otherwise."""
    prompt = _prompt_of(classes, entries)
    if prompt == ran or (ran is None and not any(prompt)):
        return gr.skip(), gr.update(interactive=False, variant="secondary")
    return _PENDING, gr.update(interactive=True, variant="primary")


def _removed(entries):
    """``[(view, x, y)]``: the removal clicks."""
    return [(e["view"], *e["points"][0]) for e in entries or [] if e.get("remove")]


def _object_at(ids, point) -> int:
    """The object id under ``point`` ``[view, x, y]`` (relative), or 0."""
    if not ids or point is None or point[0] >= len(ids):
        return 0
    m = np.asarray(ids[point[0]])
    h, w = m.shape
    return int(m[min(int(point[2] * h), h - 1), min(int(point[1] * w), w - 1)])


def _inside(ids, obj_id: int, view: int):
    """``[view, x, y]``: the point deepest inside ``obj_id`` on ``view``, or on the first view
    that shows it; None if none does."""
    from scipy.ndimage import distance_transform_edt
    for v in [view, *range(len(ids))]:
        m = np.asarray(ids[v]) == obj_id
        if m.any():
            d = distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
            y, x = np.unravel_index(np.argmax(d), d.shape)
            return [v, (x + 0.5) / m.shape[1], (y + 0.5) / m.shape[0]]
    return None


def _object_name(index, obj_id: int) -> str:
    c = (index or {}).get(str(obj_id), {})
    name = c.get("class", f"object {obj_id}")
    same = sum(o.get("class") == name for o in (index or {}).values())
    return f"{name} {c.get('instance', 1)}" if same > 1 else name


#: The last object chip: the clicks make a new object (named in the box beside it).
_NEW_CHIP = ("+ New object", "new")


def _targets(ids, index, target, name, entries):
    """``(target, selector, status, name box, Remove)`` for the clicks' target: the found
    objects to pick from, the one the clicks edit (None: a new object), and a line saying so.
    A new object, once found, becomes the target, which "+ New object" leaves for another."""
    last = entries[-1] if entries else None
    if (target is None and last and not last.get("remove") and last.get("target") is None
            and 1 in last["labels"]):
        point = [last["view"], *last["points"][last["labels"].index(1)]]
        if _object_at(ids, point):
            target = point
    found = sorted({int(i) for m in ids or [] for i in np.unique(m) if i})
    picked = _object_at(ids, target)
    choices = [(_object_name(index, i), str(i)) for i in found] + [_NEW_CHIP]
    if picked:
        note = (f"Clicks refine **{html.escape(_object_name(index, picked))}** (outlined): "
                "Add grows it, Carve cuts it, on any view.")
    elif found:
        note = ("Clicks make a **new object**: pick a found one above, or click it on the "
                "image, to refine it instead.")
    else:
        note = "Clicks make a **new object**, named in the box beside “+ New object”."
    return (target, gr.update(choices=choices, value=str(picked) if picked else _NEW_CHIP[1]),
            note, gr.update(visible=not picked), gr.update(visible=bool(picked)))


def _pt_draw(base, entries, view: int = 0, selected=None):
    """``base`` with ``view``'s clicks marked (filled to add, ringed to carve) and the outline
    of ``selected`` (a mask of the object the clicks refine) in white."""
    if base is None:
        return None
    base = np.asarray(base)
    if selected is not None and np.shape(selected) == base.shape[:2] and np.any(selected):
        base = base.copy()
        base[_instance_borders(np.asarray(selected, np.uint8), _CANVAS_PX)] = 255
    im = Image.fromarray(base).convert("RGB")
    draw = ImageDraw.Draw(im)
    r = max(3, round(min(im.size) * _MARKER_FRAC))
    w = max(2, r // 3)
    for e in entries or []:
        if e["view"] != view or e.get("remove"):
            continue
        for (rx, ry), label in zip(e["points"], e["labels"], strict=True):
            x, y = rx * im.width, ry * im.height
            colour = _POSITIVE_RGB if label == 1 else _NEGATIVE_RGB
            draw.ellipse((x - r, y - r, x + r, y + r), fill=colour if label == 1 else None,
                         outline=(255, 255, 255) if label == 1 else colour, width=w)
    return np.asarray(im)


# --- SAM3 ------------------------------------------------------------------------------


def _seg_bar(fraction, text: str) -> str:
    """The segmentation's progress bar (HTML): filled to ``fraction`` (0-1; None: still
    starting, a sliding stripe), with ``text`` on it."""
    if fraction is None:
        fill = '<i class="seg-fill seg-busy"></i>'
    else:
        fill = f'<i class="seg-fill" style="width:{100 * min(max(fraction, 0), 1):.1f}%"></i>'
    return f'<div class="seg-bar" role="progressbar">{fill}<span>{html.escape(text)}</span></div>'


def _segment_guess(prompts: int, n_frames: int) -> float:
    """A segmentation's likely length (seconds) where SAM3 cannot report progress: about a
    second per pass, and a fifth of one per further view."""
    return max(1, prompts) * (1 + 0.2 * n_frames)

def _propagated(n_frames: int, start: int) -> int:
    """The views ``_sam3_masks`` propagates over from ``start``: forward to the last, and
    backward to the first when ``start`` is not the first."""
    return n_frames - start + (start + 1 if start else 0)


def _sam3_masks(predictor, frames_dir, prompts, start, step=None):
    """``{frame: {obj_id: bool mask}}`` on every view, from SAM3 given ``prompts`` (add_prompt
    requests, without the session) and propagated from view ``start``: forward, and backward
    in a session of its own when ``start`` is not the first. (One session's second pass finds
    nothing new: SAM3's "both" left the views before ``start`` without masks, and a backward
    pass first the views after it.) ``step()`` is called after each view propagated."""
    from sam3.visualization_utils import prepare_masks_for_visualization
    out = {}
    for direction in ("forward", "backward") if start else ("forward",):
        sid = predictor.handle_request(
            request=dict(type="start_session", resource_path=frames_dir))["session_id"]
        try:
            for prompt in prompts:
                predictor.handle_request(request=dict(type="add_prompt", session_id=sid,
                                                      **prompt))
            for r in predictor.handle_stream_request(request=dict(
                    type="propagate_in_video", session_id=sid, start_frame_index=start,
                    propagation_direction=direction)):
                out.setdefault(r["frame_index"], r["outputs"])
                if step:
                    step()
        finally:
            predictor.handle_request(request=dict(type="close_session", session_id=sid))
    return prepare_masks_for_visualization(out)


#: Refining a found object, SAM3 gets up to this many positive points spread over its mask (the
#: deepest first), none closer to a Carve click than ``_ANCHOR_CARVE_GAP`` (relative to the
#: image's short side), so they hold the object without overruling the carving.
_ANCHORS = 6
_ANCHOR_CARVE_GAP = 0.08


def _anchors(mask: np.ndarray, carves) -> list:
    """``[[x, y], ...]`` (relative): up to ``_ANCHORS`` points well inside ``mask``, the deepest
    first, then each the farthest from those taken, none near a point of ``carves``."""
    from scipy.ndimage import distance_transform_edt
    if not mask.any():
        return []
    h, w = mask.shape
    depth = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    ys, xs = np.nonzero(depth >= max(1.0, 0.25 * depth.max()))   # inside, off the edges
    cand = np.stack([(xs + 0.5) / w, (ys + 0.5) / h], axis=1)
    deep = depth[ys, xs]
    scale = np.array([w, h]) / min(h, w)   # relative -> fractions of the short side
    if carves:
        near = np.linalg.norm((cand[:, None] - np.asarray(carves)[None]) * scale, axis=2)
        far = near.min(axis=1) > _ANCHOR_CARVE_GAP
        cand, deep = cand[far], deep[far]
    if not len(cand):
        return []
    keep = [int(np.argmax(deep))]
    dist = np.linalg.norm((cand - cand[keep[0]]) * scale, axis=1)
    while len(keep) < _ANCHORS and dist.max() > 0:
        keep.append(int(np.argmax(dist)))
        dist = np.minimum(dist, np.linalg.norm((cand - cand[keep[-1]]) * scale, axis=1))
    return [[float(x), float(y)] for x, y in cand[keep]]


def _segment(predictor, frames_dir, n_frames, shape, names, entries, progress=None):
    """Instance-id masks (one per view) and the ``classes.json`` index.

    ``names``: open-vocabulary prompts on the first view, each finding every instance it
    matches. ``entries``: the clicks (see "prompts by clicks"). A new clicked object with an
    adding click is one more, from all its clicks. A found object (named, or clicked) the
    clicks refine is segmented again as one, from all its clicks together, Adds positive and
    Carves negative, beside anchors spread over its mask as found (``_anchors``: from the
    clicks alone SAM3 shrank a statue to the part under one), and takes only free pixels or
    its own. (Each click alone, joined or cut, grew an object over the whole table, and a
    Carve inside the object lost every pixel to the object's own click: SAM3 lets no two of
    a pass's objects share one.) Then every object covering a removal click is dropped.

    ``progress(done, total, what)``, if given, follows SAM3's work: views propagated so far,
    over every pass planned (one per name, one for the new objects, one for the refinements),
    and what the pass is for.
    """
    masks = [np.zeros(shape, np.uint8) for _ in range(n_frames)]
    classes = {}
    clicked = [o for o in entries or [] if not o.get("remove") and o["points"]]
    new = [o for o in clicked if o.get("target") is None and 1 in o["labels"]]
    refining = [o for o in clicked if o.get("target")]
    plan = ([(f"“{name}”", 0) for name in names or []]
            + ([("the clicked objects", min(o["view"] for o in new))] if new else [])
            + ([("the refinements", min(o["view"] for o in refining))] if refining else []))
    total = sum(_propagated(n_frames, start) for _, start in plan)
    done = 0

    def session(prompts, start, what):
        def step():
            nonlocal done
            done += 1
            if progress:
                progress(min(done, total), total, what)
        if progress:
            progress(min(done, total), total, what)   # each pass says so as it starts
        return _sam3_masks(predictor, frames_dir, prompts, start, step)

    def parts(found, obj_id):
        return {f: objs[obj_id] for f, objs in found.items() if obj_id in objs}

    def add_class(name):
        new_id = max(map(int, classes), default=0) + 1
        n_same = sum(c["class"] == name for c in classes.values())
        classes[str(new_id)] = {"class": name, "instance": n_same + 1}
        return new_id

    def at(view, point):
        h, w = masks[view].shape
        return int(masks[view][min(int(point[1] * h), h - 1), min(int(point[0] * w), w - 1)])

    for name in names or []:
        found = session([dict(frame_index=0, text=name)], 0, f"“{name}”")
        for sam_id in sorted({i for objs in found.values() for i in objs}):
            new_id = add_class(name)
            for f, part in parts(found, sam_id).items():
                masks[f][part] = new_id
    if new:
        found = session([dict(frame_index=o["view"], points=o["points"], point_labels=o["labels"],
                              obj_id=j, rel_coordinates=True)
                         for j, o in enumerate(new, start=1)], min(o["view"] for o in new),
                        "the clicked objects")
        for j, o in enumerate(new, start=1):
            new_id = add_class(o["name"])
            for f, part in parts(found, j).items():
                masks[f][part] = new_id
    # The refined objects (see above), each with its clicks per view (SAM3 takes no box with
    # points: the anchors hold the object instead).
    edits: dict = {}   # object id -> {view: ([points], [labels])}
    for o in clicked:
        if o.get("target") and (target := at(o["target"][0], o["target"][1:])):
            pts, labels = edits.setdefault(target, {}).setdefault(o["view"], ([], []))
            pts += o["points"]
            labels += o["labels"]
    if edits:
        prompts = []
        for k, (target, views) in enumerate(edits.items(), start=1):
            for view, (pts, labels) in views.items():
                carves = [p for p, label in zip(pts, labels, strict=True) if not label]
                anchors = _anchors(masks[view] == target, carves)
                prompts.append(dict(frame_index=view, points=anchors + pts,
                                    point_labels=[1] * len(anchors) + labels, obj_id=k,
                                    rel_coordinates=True))
        found = session(prompts, min(p["frame_index"] for p in prompts), "the refinements")
        for k, target in enumerate(edits, start=1):
            refined = parts(found, k)
            for f, m in enumerate(masks):
                m[m == target] = 0
                if f in refined:
                    m[refined[f] & (m == 0)] = target
    for view, *point in _removed(entries):
        if gone := at(view, point):
            for m in masks:
                m[m == gone] = 0
            del classes[str(gone)]
    # Ids 1..N again, in order.
    renumber = np.zeros(256, np.uint8)
    for new_id, old in enumerate(sorted(map(int, classes)), start=1):
        renumber[old] = new_id
    classes = {str(renumber[int(k)]): v for k, v in classes.items()}
    return [renumber[m] for m in masks], classes


def _sam3_worker(conn):
    """SAM3 in its own process: answers ``_segment`` requests until it is killed."""
    import torch
    from sam3.model_builder import build_sam3_video_predictor
    with torch.autocast("cuda", dtype=torch.bfloat16):
        predictor = build_sam3_video_predictor()
        while True:
            args = conn.recv()
            try:
                conn.send(("ok", _segment(predictor, *args, progress=lambda *p: conn.send(
                    ("progress", p)))))
            except Exception as exc:
                conn.send(("error", f"{type(exc).__name__}: {exc}"))


class Segmenter:
    """SAM3's video predictor over a folder of views, in a child process started on first use.

    ``release`` ends that process: the only way to get all of SAM3's GPU memory back, since
    its ``shutdown()`` leaves ~1.2 GB behind per load, which a demo session would pile up.
    """

    def __init__(self):
        self.proc = self.conn = None

    def segment(self, frames_dir, n_frames, shape, names=None, entries=None, progress=None):
        """``(masks, index)``; ``progress(done, total, what)`` as ``_segment`` calls it."""
        if self.proc is None:
            ctx = multiprocessing.get_context("spawn")
            self.conn, child = ctx.Pipe()
            self.proc = ctx.Process(target=_sam3_worker, args=(child,), daemon=True)
            self.proc.start()
            child.close()   # else a dead worker's end stays open here and recv() never returns
        try:
            self.conn.send((frames_dir, n_frames, shape, names, entries))
            while (reply := self.conn.recv())[0] == "progress":
                if progress:
                    progress(*reply[1])
            status, out = reply
        except (EOFError, OSError) as exc:   # the worker died, e.g. out of memory
            self.release()
            raise gr.Error("SAM3 stopped unexpectedly; see the server log.") from exc
        if status == "error":
            raise gr.Error(f"SAM3 failed: {out}")
        return out

    def release(self):
        if self.proc is not None:
            self.proc.kill()
            self.proc.join()
            self.proc = self.conn = None


#: SAM3, loaded in this process by ``InProcessSegmenter``.
_predictor = None


#: Whether a segmentation has run since the app started: the first one waits for ZeroGPU to
#: place the process's models on the GPU (over a minute).
_segmented = False


def _segment_seconds(frames_dir, n_frames, shape, names, entries):
    """The GPU time a segmentation asks ZeroGPU for: SAM3 runs one session per name, one for
    the new objects and one for the refinement clicks, each over every frame (~1-3 s for one image, ~0.2 s a further frame, on
    the Space). As short as that allows: ZeroGPU refuses a call asking for more than the
    visitor's quota left, and queues a long one behind shorter ones."""
    prompts = len(names or ()) + len(entries or ())
    return (45 if _segmented else 150) + max(1, prompts) * (3 + n_frames)


@gpu(_segment_seconds)
def _segment_on_gpu(frames_dir, n_frames, shape, names, entries):
    import torch

    with torch.autocast("cuda", dtype=torch.bfloat16):
        return _segment(_predictor, frames_dir, n_frames, shape, names, entries)


class InProcessSegmenter:
    """``Segmenter`` for the in-process app (ZeroGPU): SAM3 loads into this process as the app
    starts (placed on the GPU at start-up, as ZeroGPU wants) and stays, and each segmentation is
    one short GPU call (``_segment_on_gpu``). Nothing else here holds a GPU.

    Two things ZeroGPU refuses outside a GPU call are avoided: SAM3's multi-GPU predictor calls
    ``torch.cuda.set_device`` (the single-GPU one is used), and SAM3 makes its rotary tables
    (``freqs_cis``, plain attributes) on the GPU as it builds the layers holding them, then
    deep-copies those layers (built with CUDA reported absent, the tables are made on the CPU
    and moved after)."""

    def __init__(self):
        global _predictor
        from unittest import mock

        import sam3.model_builder  # noqa: F401 - first: it reads the GPU as it is imported
        import torch
        from sam3.model.sam3_video_predictor import Sam3VideoPredictor

        with mock.patch("torch.cuda.is_available", return_value=False), \
                torch.autocast("cuda", dtype=torch.bfloat16):
            _predictor = Sam3VideoPredictor()
        for module in _predictor.model.modules():
            for name in ("freqs_cis", "freqs_cis_real", "freqs_cis_imag"):
                if isinstance(table := getattr(module, name, None), torch.Tensor):
                    setattr(module, name, table.cuda())

    def segment(self, frames_dir, n_frames, shape, names=None, entries=None, progress=None):
        """``(masks, index)``. No ``progress``: the GPU call runs where it cannot be followed
        (the page estimates it instead)."""
        global _segmented
        try:
            result = _segment_on_gpu(frames_dir, n_frames, shape, names, entries)
        except Exception as exc:   # noqa: BLE001 — said in the app, as the worker's are
            said = gc.explain(f"{type(exc).__name__}: {exc}")
            raise gr.Error(said or (exc.message if isinstance(exc, gr.Error) else
                                    f"SAM3 failed: {type(exc).__name__}: {exc}")) from exc
        _segmented = True
        return result

    def release(self):
        pass   # kept loaded: ZeroGPU's GPU has room for it beside the method's models


# --- scenes on disk ----------------------------------------------------------------------

def stage(root, setting, scene, views, masks, classes):
    """Write a scene where ``run_demo.py --data-root root`` reads it, laid out as demo/data."""
    scene_dir = Path(root) / setting / scene
    if setting == "image":
        scene_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(views[0]).save(scene_dir / "0000.png")
        save_mask(masks[0], scene_dir / "0000_mask.png")
        classes_path = scene_dir / "0000_classes.json"
    else:
        for sub in ("rgbs", "segmentations"):
            (scene_dir / sub).mkdir(parents=True, exist_ok=True)
        for i, (view, mask) in enumerate(zip(views, masks, strict=True)):
            Image.fromarray(view).save(scene_dir / "rgbs" / f"{i:05d}.png")
            save_mask(mask, scene_dir / "segmentations" / f"{i:05d}.png")
        classes_path = scene_dir / "segmentations" / "classes.json"
    classes_path.write_text(json.dumps(classes, indent=2))
    return scene_dir


#: The name of the host's examples (and the visitor's uploads) among the scene sources.
_EXAMPLES = "Examples"


def _sources(mode: str) -> dict:
    """``{label: folder}``: the host's other scene folders (``DEV_SOURCES``), with ``--dev``."""
    return {label: Path(d) for label, d in getattr(method, "DEV_SOURCES", {}).get(mode, {}).items()}


def _source(mode: str, scene_dir) -> str | None:
    """The label of the ``_sources`` folder ``scene_dir`` is in; None for an example or upload."""
    return next((label for label, d in _sources(mode).items() if d == Path(scene_dir).parent), None)


def _scene_pairs(mode: str, scene_dir: Path):
    """``([(rgb, mask), …], classes_json)`` of a scene: a staged one (bundled or uploaded), or
    one of the host's ``_sources``, laid out as the host says. A mask that is the image itself
    is its alpha."""
    scene_dir = Path(scene_dir)
    if source := _source(mode, scene_dir):
        pairs, classes = method.source_files(source, scene_dir.name)
        return pairs[:1] if mode == "image" else pairs, classes
    if mode == "image":
        rgb = next((f for f in sorted(scene_dir.iterdir()) if f.suffix.lower() in _IMAGE_EXTS
                    and not f.stem.endswith("_mask")), None) if scene_dir.is_dir() else None
        if rgb is None:
            return [], None
        return [(rgb, scene_dir / f"{rgb.stem}_mask.png")], scene_dir / f"{rgb.stem}_classes.json"
    rgbs, seg = scene_dir / "rgbs", scene_dir / "segmentations"
    if not rgbs.is_dir():
        return [], None
    views = sorted(rgbs.iterdir(), key=lambda f: _natural_key(f.name))
    return ([(f, seg / f"{f.stem}.png") for f in views if f.suffix.lower() in _IMAGE_EXTS],
            seg / "classes.json")


def _view_noun(mode: str) -> str:
    return "frame" if mode == "dynamic" else "view"


def default_ticks(mode: str) -> list[bool]:
    """The option boxes as they start: ticked, those the method names in ``DEFAULT_ON``."""
    on = getattr(method, "DEFAULT_ON", ())
    return [label in on for label, *_ in method.options(mode)]


def recorded_ticks(mode: str) -> list[bool]:
    """The option boxes as the bundled examples were recorded: ticked, those the method
    names in ``RECORDED_OPTIONS``."""
    ticked = getattr(method, "RECORDED_OPTIONS", ())
    return [label in ticked for label, *_ in method.options(mode)]


def offered_names(mode: str, scene_dir, menu) -> list[str]:
    """The choices of ``menu`` (one of ``method.choices(mode)``) the scene has: all, but for
    those the host's ``offered`` refuses it."""
    label, _, names = menu
    offered = getattr(method, "offered", lambda *_: True)
    source = scene_dir and _source(mode, scene_dir)
    return [name for name in names if offered(label, name, source)]


#: What an unavailable choice's label ends with; ``style.py`` grays the options that do.
NOT_INSTALLED = " (not installed)"


def unavailable(label: str, name: str) -> bool:
    """Whether the host's ``unavailable`` says this choice of the menu ``label`` cannot run
    on this machine: listed, grayed out, and refused by a run."""
    return getattr(method, "unavailable", lambda *_: False)(label, name)


def labelled(menu_label: str, names) -> list[tuple[str, str]]:
    """``names`` of a menu as its dropdown lists them: ``(shown, name)``."""
    return [(name + NOT_INSTALLED * unavailable(menu_label, name), name) for name in names]


def default_picks(mode: str) -> list[str]:
    """Each menu's first choice that can run here (its first, if none can)."""
    return [next((name for name in names if not unavailable(label, name)), next(iter(names)))
            for label, _, names in method.choices(mode)]


def check_available(mode: str, picked) -> None:
    """Raises ValueError for a shown menu set to an unavailable choice: the page does not let
    one be clicked, the keyboard does."""
    shown = shown_settings(mode, picked)
    for pick, (label, *_) in zip(picked, method.choices(mode), strict=True):
        if (shown is None or label in shown) and unavailable(label, pick):
            raise ValueError(f"{label}: {pick} is not installed on this machine, pick another.")


#: The box showing the blocks' previews in the 3D view: a setting ``shown`` may list, as the
#: options and menus (a host with ``shown`` lists it for the methods that write previews).
INTERMEDIATE = "Show intermediate results"


def shown_settings(mode: str, picked) -> set[str] | None:
    """The labels of the settings shown with the menus set to ``picked``: the host's
    ``shown(mode, menu args)``; None (all of them) for a host without one."""
    if not hasattr(method, "shown"):
        return None
    return set(method.shown(mode, [arg for pick, (_, _, names) in
                                   zip(picked, method.choices(mode), strict=True)
                                   for arg in names[pick]]))


def settings_args(mode: str, ticked, picked) -> list[str]:
    """What the option boxes and choice menus, set so, add to a run's command line: those
    shown (``shown_settings``), a hidden one adding nothing."""
    shown = shown_settings(mode, picked)

    def on(label):
        return shown is None or label in shown

    return [*(arg for tick, (label, _, yes, no) in zip(ticked, method.options(mode), strict=True)
              if on(label) for arg in (yes if tick else no)),
            *(arg for pick, (label, _, names) in zip(picked, method.choices(mode), strict=True)
              if on(label) for arg in names[pick])]


def recording_key(mode: str, scene_dir) -> dict:
    """What a recording of this bundled scene must be of: its inputs as they are now, run
    with the recordings' settings."""
    pairs, index_path = _scene_pairs(mode, scene_dir)
    files = [f for pair in pairs for f in pair] + ([index_path] if index_path else [])
    return {"inputs": replay_mod.digest(files),
            "settings": settings_args(mode, recorded_ticks(mode), default_picks(mode))}


#: What the page offers to download of a run: ``(suffix of the file's name, label)``.
_DOWNLOADS = ((".ply", "Splats (.ply)"), (".zip", "Splats, every frame (.zip)"),
              ("poses.json", "Poses (.json)"))


def _size(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 1e5 else f"{max(1, round(n / 1e3))} kB"


#: The arrow into a tray on a download button.
_DOWNLOAD_ICON = ('<svg viewBox="0 0 24 24" width="16" height="16" fill="none" '
                  'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
                  'stroke-linejoin="round" aria-hidden="true">'
                  '<path d="M12 3v12m0 0-4.5-4.5M12 15l4.5-4.5M4 20h16"/></svg>')


def _downloads(files) -> str:
    """The results panel: a download button per file, with its size."""
    buttons = "".join(
        f'<a class="download" href="{gv._url(f)}" download="{html.escape(f.name)}">'
        f'{_DOWNLOAD_ICON}'
        f'<span>{next((label for end, label in _DOWNLOADS if f.name.endswith(end)), f.name)}'
        f'</span><small>{_size(f.stat().st_size)}</small></a>' for f in files)
    return f'<div class="section-title">Results</div><div class="downloads">{buttons}</div>'


def _object_count(mode: str, scene_dir) -> int:
    """How many objects a staged scene's index names."""
    _, index_path = _scene_pairs(mode, scene_dir)
    try:
        return len(json.loads(index_path.read_text()))
    except (OSError, ValueError, AttributeError):
        return 0


def _title(scene: str) -> str:
    """A scene folder's name as the page shows it: ``lab_duo`` -> "Lab duo"."""
    return "Your upload" if scene.startswith("upload_") else scene.replace("_", " ").capitalize()


def _chips(ids, names) -> str:
    """The objects, each a chip of its mask outline's colour and its name (``names``: the
    class index, an id's entry its name or ``{"class": name}``)."""
    colours = np.array(palette(), np.uint8).reshape(-1, 3)

    def name(i):
        entry = names.get(str(i), i)
        return entry.get("class", i) if isinstance(entry, dict) else entry

    return "".join(
        f'<span class="chip"><i style="background:rgb({",".join(map(str, colours[i]))})"></i>'
        f'{html.escape(str(name(i)))}</span>' for i in sorted(ids))


#: A scene's views shown at most, evenly spaced: a host's scene may have hundreds.
_MAX_SHOWN = 12


def describe(mode: str, scene_dir):
    """``(gallery, summary)`` for a scene: its views outlined by their masks, ``_MAX_SHOWN``
    of them at most."""
    if not scene_dir:
        return [], ""
    scene = Path(scene_dir).name
    pairs, index_path = _scene_pairs(mode, scene_dir)
    if not pairs:
        return [], f"Error: `{scene}` has no input images."
    if missing := [m for _, m in pairs if not m.is_file()]:
        return [], f"Error: `{scene}` has no mask for {missing[0].name}."
    gallery, ids = [], set()
    picked = (range(len(pairs)) if len(pairs) <= _MAX_SHOWN or not _source(mode, scene_dir)
              else np.linspace(0, len(pairs) - 1, _MAX_SHOWN).round().astype(int).tolist())
    shown_px = max(_PANEL_PX // _columns(len(picked)), _OUTLINE_MIN_SHOWN_PX)
    with ThreadPoolExecutor() as pool:   # reading full-resolution images is most of the time
        previews = list(pool.map(lambda i: _preview(*pairs[i], shown_px), picked))
    for i, (overlay, view_ids) in zip(picked, previews, strict=True):
        gallery.append((overlay, f"{_view_noun(mode)} {i}"))
        ids |= view_ids
    if not ids:
        return gallery, f"Error: `{scene}` has empty masks: nothing to reconstruct."
    names = json.loads(index_path.read_text()) if index_path.is_file() else {}
    some = f" ({len(picked)} shown)" if len(picked) < len(pairs) else ""
    counts = f"{_count(len(pairs), _view_noun(mode))}{some} · {_count(len(ids), 'object')}"
    return gallery, (f'<div class="summary"><b>{html.escape(_title(scene))}</b>'
                     f'<span>{counts}</span>{_chips(ids, names)}</div>')


# --- the app -----------------------------------------------------------------------------

#: A failed run's report button (``ui/report.py``), and the note beside it.
_REPORT = "Send this error to the authors"
_REPORT_NOTE = "Sends the run's log and settings (never your images), to help fix it. Optional."
#: The status of a request waiting for other GPU work to end.
_WAITING = "Waiting for the GPU (a run or another segmentation is using it)…"
#: A session hash as Gradio makes them (it comes from the browser: checked before it names a
#: folder).
_SESSION = re.compile(r"[A-Za-z0-9_-]{1,64}")
#: Nothing a visitor made outlives 60 min (the footer says so): Gradio's copies of uploaded and
#: served files, and a session folder untouched as long, are deleted once older than
#: ``MAX_AGE_SECONDS``, checked every ``SWEEP_SECONDS``.
SWEEP_SECONDS = 300
MAX_AGE_SECONDS = 3600 - SWEEP_SECONDS
#: A session's folder is deleted again this long after it ended, after its run has stopped.
FORGET_AGAIN_SECONDS = 30
#: On ZeroGPU, a live run expected to take longer than this (``method.run_estimate``) is
#: announced as a long one under its Reconstruct button, before it is started.
LONG_RUN_SECONDS = 300


def _with_session(fn, mode):
    """``fn(mode, first, session, *rest)`` as a Gradio handler of ``(first, *rest)``: the
    visitor's session comes from each request, so it survives the app restarting under an
    open page (a value kept in ``gr.State`` would not). A closure, not a partial: Gradio
    passes the request only to a parameter it can read the annotation of."""
    def handler(first, request: gr.Request, *rest):
        yield from fn(mode, first, request.session_hash, *rest)
    return handler


def gpu_policy(in_process: bool = False) -> tuple[bool, bool]:
    """``(roomy, auto_low_vram)`` for this machine's GPU, read before the runner takes any:
    whether models stay loaded between runs (``ROOMY_GPU_GIB``), and the Auto low-VRAM mode.
    In process with no GPU to see, it is ZeroGPU's (``ZEROGPU_GIB``)."""
    memory = gc.gpu_memory_gib() or ((ZEROGPU_GIB,) * 2 if in_process else None)   # (total, free)
    return (bool(memory) and memory[0] >= ROOMY_GPU_GIB,
            bool(memory) and memory[1] < method.LOW_VRAM_BELOW_GIB)


def new_runner(roomy: bool, in_process: bool = False):
    """What runs the method: a warm worker process (``ui/worker.py``), or, for ZeroGPU, this
    process itself (``ui/inprocess.py``)."""
    if in_process:
        os.environ.update(method.ENV)   # read once per process: before the models load
        return InProcess(warm=method.worker_overrides(roomy))
    return Worker(method.ENTRY, {**os.environ, **method.ENV},
                  warm=method.worker_overrides(roomy), cwd=method.ROOT)


def build_demo(work_dir: Path, dev: bool = False, in_process: bool = False,
               show_intermediate: bool = False) -> gr.Blocks:
    """``dev`` adds the steps and the log (and toggles to hide them), the Low-VRAM menu
    (without it, Auto) and the extra-overrides box;
    ``in_process`` runs the method in this process (ZeroGPU), not in a worker process.
    ``method.DEV_MODES`` are offered with ``dev``. ``show_intermediate``: the "Show
    intermediate results" box's default."""
    modes = {**method.MODES, **(method.DEV_MODES if dev else {})}
    segmenter = InProcessSegmenter() if in_process else Segmenter()
    roomy, auto_low_vram = gpu_policy(in_process)
    runner = new_runner(roomy, in_process)
    # On ZeroGPU there is no GPU to see outside a run: it comes with each run.
    gpu_error = (lambda: None) if in_process else gc.gpu_error
    if not gpu_error():
        runner.start()   # loads while the visitor picks a scene (in process: before launch)
    # Per session (Gradio's session hash): its live run, as the callable that stops it, and
    # each mode panel's replay in progress, so Stop reaches only the visitor's own; and the
    # Event its Stop sets (``arm``), which the run reads until it has one of those to stop.
    running: dict = {}
    replaying: dict = {}
    halted: dict = {}
    thumb_root = work_dir / "thumbs"   # the bundled scenes' (each session's are its own)
    replay_root = work_dir / "replays"   # demo/record_examples.py writes them
    recordings = getattr(method, "RECORDINGS", True)   # False: every run is live
    session_root = work_dir / "sessions"
    shutil.rmtree(session_root, ignore_errors=True)   # what a previous process left behind

    def sweep():
        """Delete every session folder untouched for ``MAX_AGE_SECONDS`` that runs
        nothing: one whose tab closed without the app hearing of it would otherwise stay until
        a restart."""
        while True:
            time.sleep(SWEEP_SECONDS)
            # Snapshots: the request threads change both dicts meanwhile.
            busy = set(running) | {session for session, _ in list(replaying)}
            for folder in session_root.glob("*"):
                try:   # forget() may be deleting the same folder
                    touched = max((f.stat().st_mtime for f in folder.rglob("*")),
                                  default=folder.stat().st_mtime)
                except OSError:
                    continue
                if folder.name not in busy and time.time() - touched > MAX_AGE_SECONDS:
                    shutil.rmtree(folder, ignore_errors=True)

    threading.Thread(target=sweep, daemon=True).start()

    def session_dir(session) -> Path:
        """The folder of one visitor's session: their uploads, masks and runs. The session
        hash comes from the browser, so it is checked before it names a folder."""
        if not session or not _SESSION.fullmatch(session):
            raise gr.Error("This page has no session: reload it.")
        return session_root / session

    def scenes(mode, source=_EXAMPLES):
        """The bundled scenes, as scene-dir paths (a session adds its uploads to its own list),
        or those of another of the host's sources."""
        d = DATA / mode if source == _EXAMPLES else _sources(mode)[source]
        return [str(p) for p in sorted(d.iterdir()) if p.is_dir()] if d.is_dir() else []

    def scene_cards(mode, names):
        def card(scene_dir):
            pairs, _ = _scene_pairs(mode, scene_dir)
            if not pairs:
                return None
            rgb = pairs[0][0]
            # An upload's thumbnail stays in its session (<session>/data/<mode>/<scene>).
            folder = Path(scene_dir).parent
            ours = folder == DATA / mode or _source(mode, scene_dir)
            root = thumb_root if ours else folder.parents[1] / "thumbs"
            thumb = root / folder.name / f"{Path(scene_dir).name}.png"
            if not thumb.is_file() or thumb.stat().st_mtime < rgb.stat().st_mtime:
                thumb.parent.mkdir(parents=True, exist_ok=True)
                _fit(Image.open(rgb).convert("RGB"), max_side=_THUMB_MAX).save(thumb)
            with Image.open(thumb) as im:
                width = round(_CARD_PX * im.width / im.height)
            return {"dir": scene_dir, "name": Path(scene_dir).name, "thumb": str(thumb),
                    "width": width, "views": len(pairs)}

        with ThreadPoolExecutor() as pool:   # a dataset's first thumbnails: large images to read
            return [c for c in pool.map(card, names) if c]

    # The GPU's work takes turns: live runs (``run_slots``: as many at once as the runner
    # can, several on ZeroGPU, where each gets a GPU of its own) and SAM3 segmentations
    # (``seg_lock``), which share the one turn where the GPU has no room for both (below
    # ROOMY_GPU_GIB). Everything else (replays, picking a scene, clicks) never waits.
    run_slots = threading.BoundedSemaphore(runner.concurrency)
    #: The host's ``worker_key`` of the runs the warm worker serves: a run of another key
    #: gets a fresh worker (e.g. one method per process).
    warm_key = [None]
    seg_lock = threading.Lock() if roomy else run_slots
    live_latest: dict = {}   # session -> its newest live preview request (``live_masks``)
    segmenting: set = set()   # sessions whose live preview SAM3 is running (clicks wait)

    def wait_for_gpu(lock, session, waiting):
        """Take ``lock`` (the caller releases it), yielding ``waiting`` (the outputs that
        say so) each second meanwhile: each yield also lets Gradio drop the request of a page
        that has gone. With a ``session``, its Stop ends the wait: False, without the lock."""
        stop = halted.get(session) or threading.Event()
        while not lock.acquire(timeout=1):
            if stop.is_set():
                return False
            yield waiting
        if stop.is_set():
            lock.release()
            return False
        return True

    def _checked_upload(mode, uploads, classes, entries):
        """``(views, names)`` of an upload about to be added; gr.Error saying what is amiss."""
        files = sorted(_upload_list(uploads), key=lambda p: _natural_key(Path(p).name))
        if not files:
            raise gr.Error("Upload the image first." if mode == "image"
                           else f"Upload the {_view_noun(mode)}s first.")
        if videos := [f for f in files if _is_video(f)]:
            if mode != "dynamic" or len(files) > 1:
                raise gr.Error("Upload one video, or images only.")
            views = load_clip(videos[0], method.CLIP_FRAMES)
        else:
            views = same_size([load_view(f) for f in files])
        if mode != "image" and len(views) < 2:
            raise gr.Error(f"{modes[mode]} needs at least two {_view_noun(mode)}s.")
        names = _names(classes)
        if not names and not _clicked(entries):
            raise gr.Error("Name the objects (e.g. 'mug, plush toy'), or click them with Adds.")
        return views, names

    def prepare(mode, uploads, session, classes, entries, scene_list):
        """Segment an upload with SAM3 and add it to this session's scenes, selected. The
        last two outputs: whether it was added, and the add panel's line (its progress or
        why it failed: the selected scene's summary is hidden while the panel is open)."""
        try:
            views, names = _checked_upload(mode, uploads, classes, entries)
        except gr.Error as exc:   # said on the panel's line: not raised, as it would also
            gr.Warning(exc.message)   # mark the selected scene's summary (an output) failed
            yield *[gr.skip()] * 4, False, f"Error: {exc.message}"
            return
        scene = time.strftime("upload_%Y%m%d_%H%M%S")
        frames_dir = session_dir(session) / "sam3" / scene
        frames_dir.mkdir(parents=True, exist_ok=True)
        for i, view in enumerate(views):
            Image.fromarray(view).save(frames_dir / f"{i:05d}.png")
        live_latest.pop(session, None)   # this visitor's pending previews give way
        yield from wait_for_gpu(seg_lock, None, (*[gr.skip()] * 4, False, _WAITING))
        try:
            yield *[gr.skip()] * 4, False, "Segmenting with SAM3…"
            masks, index = segmenter.segment(str(frames_dir), len(views), views[0].shape[:2],
                                             names, entries)
        except gr.Error as exc:
            yield *[gr.skip()] * 4, False, f"Error: {exc.message}"
            return
        finally:
            seg_lock.release()
        if not index:
            yield (*[gr.skip()] * 4, False, "Error: SAM3 found nothing to segment: name the "
                   "objects differently, or click them.")
            return
        if mode == "dynamic" and (partial := _partial_objects(masks, index)):
            if len(partial) == len(index):
                yield *[gr.skip()] * 4, False, f"Error: {_left_out(partial)}"
                return
            masks, index = _keep_objects(masks, index, {int(k) for k in index} - set(partial))
            gr.Warning(_left_out(partial))
        scene_dir = str(stage(session_dir(session) / "data", mode, scene, views, masks, index))
        yield (scene_dir, [scene_dir, *scene_list], *describe(mode, scene_dir), True,   # first
               "")

    def live_masks(mode, frames, session, view, classes, entries, target):
        """``(prompt view, every view, overlays, status, id masks, index, bar)``: SAM3's masks
        for the prompt as it stands (names and clicks), on every view at preview size, as "Add
        to scenes" will find them; the prompt view with its clicks; the overlays kept, so
        switching views shows them without SAM3; a line saying what was found (or why nothing
        shows); and the progress bar while SAM3 works (``_seg_bar``; empty when done).
        Run by Segment (or Enter in the names box), never by typing or clicking.
        Only a visitor's newest request runs: it waits for SAM3 as long as needed (saying so
        after a few seconds: a run holds the GPU), an older one drops out when a newer one
        comes. The prompt view outlines the object the clicks refine (``target``)."""
        skip = (gr.skip(),) * 7
        if not frames:
            yield gr.skip(), gr.skip(), gr.skip(), "", [], {}, ""
            return
        names = _names(classes)
        if not names and not _clicked(entries):
            yield (_pt_draw(frames[view], entries, view), frames, frames,
                   _FIRST_PROMPT, [], {}, "")
            return
        live_latest[session] = token = object()
        first = getattr(segmenter, "proc", True) is None   # SAM3 not started yet (worker app)
        yield (*skip[:6], _seg_bar(None, "Loading SAM3 (the first time, ~20 s)…" if first
                                    else "Starting SAM3…"))
        waited = 0
        while not seg_lock.acquire(timeout=1):   # each second: a newer request, or a page gone
            if live_latest.get(session) is not token:
                yield skip
                return
            waited += 1
            if waited == 10:
                yield (*skip[:6], _seg_bar(None, "Waiting for the GPU (another run is using "
                                                 "it)…"))
        masks = index = error = None
        worker = None
        try:
            if live_latest.get(session) is not token:   # a newer request follows
                yield skip
                return
            live_dir = session_dir(session) / "sam3" / "live"
            shutil.rmtree(live_dir, ignore_errors=True)   # a previous upload's views
            live_dir.mkdir(parents=True)
            for i, frame in enumerate(frames):
                Image.fromarray(np.asarray(frame)).save(live_dir / f"{i:05d}.png")
            # SAM3 in a thread: this generator follows its progress meanwhile.
            follow = {"at": None}
            result = {}

            def work():
                try:
                    result["out"] = segmenter.segment(
                        str(live_dir), len(frames), np.shape(frames[0])[:2], names, entries,
                        progress=lambda done, total, what: follow.update(at=(done, total, what)))
                except gr.Error as exc:
                    result["error"] = exc.message
                except Exception as exc:   # noqa: BLE001 - said on the page, not lost
                    result["error"] = f"SAM3 failed: {type(exc).__name__}: {exc}"

            # In this request's context: ZeroGPU reads the visitor from it.
            worker = threading.Thread(target=contextvars.copy_context().run, args=(work,),
                                      daemon=True)
            segmenting.add(session)
            worker.start()
            began = time.monotonic()
            guess = _segment_guess(len(names) + len(_clicked(entries)), len(frames))
            while worker.is_alive():
                worker.join(_BAR_TICK)
                if follow["at"]:
                    done, total, what = follow["at"]
                    bar = _seg_bar(done / max(total, 1),
                                   f"Segmenting {what} · {done}/{total} views")
                elif first:   # the worker is loading SAM3: no word from it until it is up
                    bar = _seg_bar(None, f"Loading SAM3 (the first time, ~20 s)… "
                                         f"{time.monotonic() - began:.0f} s")
                else:   # no word from SAM3 (an in-process GPU call): a guess
                    elapsed = time.monotonic() - began
                    bar = _seg_bar(0.95 * (1 - math.exp(-elapsed / guess)),
                                   f"Segmenting with SAM3… {elapsed:.0f} s")
                yield (*skip[:6], bar)
            masks, index = result.get("out", (None, None))
            error = result.get("error")
        finally:
            if worker is not None:
                worker.join()   # the lock is SAM3's until it is done, page gone or not
                segmenting.discard(session)
            seg_lock.release()
        found = bool(masks) and any(m.any() for m in masks)
        shown = ([_live_overlay(f, m) for f, m in zip(frames, masks, strict=True)] if found
                 else list(frames))
        note = (f"Error: {error}" if error else _legend(masks, index) if found
                else f"Nothing found for “{html.escape(', '.join(names))}”." if names
                else "Nothing found at the clicks.")
        if found and mode == "dynamic" and (partial := _partial_objects(masks, index)):
            note += f" · {html.escape(_left_out(partial))}"   # as "Add to scenes" will
        ids = [np.asarray(m, np.uint8) for m in masks] if found else []
        selected = (ids[view] == picked) if (picked := _object_at(ids, target)) else None
        yield (_pt_draw(shown[view], entries, view, selected), shown, shown, note, ids,
               index if found else {}, "")

    def recorded(mode, scene_dir):
        """Whether a bundled example scene has a recording of its inputs as they are: here,
        or published (the method's ``REPLAYS_URL``, fetched, and checked, when first
        played)."""
        if not recordings or not scene_dir or Path(scene_dir).parent != DATA / mode:
            return False
        scene = Path(scene_dir).name
        if root := replay_mod.recording(replay_root, mode, scene):
            return replay_mod.matches(root, recording_key(mode, scene_dir))
        return replay_mod.is_published(mode, scene, method.REPLAYS_URL)

    def playable(mode, scene_dir, extra, ticked, picked):
        """Whether the scene has a recording made with the settings as they are."""
        return (not (extra or "").strip()
                and settings_args(mode, ticked, picked)
                == settings_args(mode, recorded_ticks(mode), default_picks(mode))
                and recorded(mode, scene_dir))

    def select_scene(mode, scene_dir):
        return scene_dir, *describe(mode, scene_dir)

    def scene_settings(mode, scene_dir, *picked):
        """The settings a newly selected scene starts with: a recorded example, those of its
        recording; anything else keeps the visitor's (``picked``: the menus), but for the boxes
        the recordings tick and a choice this scene does not have (back to the method's
        default, or the first it has). Each menu lists the choices the scene has."""
        ticks, picks = recorded_ticks(mode), default_picks(mode)
        menus = method.choices(mode)
        names = [offered_names(mode, scene_dir, menu) for menu in menus]
        listed = [labelled(label, n) for (label, *_), n in zip(menus, names, strict=True)]
        if recorded(mode, scene_dir):
            return [*(gr.update(value=on) for on in ticks),
                    *(gr.update(choices=shown, value=pick)
                      for shown, pick in zip(listed, picks, strict=True))]
        return [*(gr.update(value=default) if on else gr.skip()
                  for on, default in zip(ticks, default_ticks(mode), strict=True)),
                *(gr.update(choices=shown, value=next(v for v in (now, pick, n[0]) if v in n))
                  for shown, n, now, pick in zip(listed, names, picked, picks, strict=True))]

    def play_box(mode, scene_dir, wanted, extra, *controls):
        """"Play recorded runs": grayed out (and unticked) unless there is a recording to
        play, then ticked as the visitor last left it."""
        n = len(method.options(mode))
        can = bool(playable(mode, scene_dir, extra, controls[:n], controls[n:]))
        return gr.update(interactive=can, value=can and wanted)

    def long_run_note(mode, scene_dir, play, extra, *controls):
        """The note under Reconstruct (on ZeroGPU, for a method with ``run_estimate``): a live
        run of the selected scene with these settings that is expected to be long, said
        before it starts, with what makes it long and what to do instead."""
        hidden = gr.update(visible=False)
        n = len(method.options(mode))
        ticked, picked = controls[:n], controls[n:]
        if (not in_process or not scene_dir or not hasattr(method, "run_estimate")
                or (play and playable(mode, scene_dir, extra, ticked, picked))):
            return hidden
        try:
            overrides, stage = method.run_overrides(
                mode, Path(scene_dir).parents[1], Path(scene_dir).name, False,
                settings_args(mode, ticked, picked))
        except ValueError:
            return hidden   # said when it is run
        seconds, why = method.run_estimate(overrides, stage)
        if seconds <= LONG_RUN_SECONDS:
            return hidden
        tip = getattr(method, "long_run_tip", lambda _: getattr(method, "LONG_RUN_TIP", ""))
        tips = [t for t in (tip(overrides),
                            (f"[run the demo on your own GPU]({method.LOCAL_DEMO_URL})"
                             if getattr(method, "LOCAL_DEMO_URL", "") else "")) if t]
        return gr.update(visible=True, value=(
            f"**A long run: ~{math.ceil(seconds / 60)} min** ({why}). On this shared GPU it may be "
            "stopped before it ends, or refused when your daily GPU time is short."
            + (f" {', or '.join(tips)}." if tips else "")))

    def stop_session(session) -> bool:
        """Stop ``session``'s live run and replays (never another's), or its Reconstruct
        not started yet; whether any was going."""
        if pending := halted.get(session):
            pending.set()
        stops = [running.get(session)] + [p.stop for m in modes
                                          if (p := replaying.get((session, m)))]
        for stop in filter(None, stops):
            stop()   # a live run: the worker's process group, or the in-process run; a replay
        return bool(pending) or any(stops)

    def arm(request: gr.Request):
        """A Reconstruct clicked: its Stop shows now, and stops it from now on."""
        halted[request.session_hash] = threading.Event()

    def stopped(session) -> bool:
        """Whether ``session``'s Stop was pressed (since its last Reconstruct)."""
        return bool((pending := halted.get(session)) and pending.is_set())

    def halt(request: gr.Request):
        return "Stopping…" if stop_session(request.session_hash) else "Nothing is running."

    def forget(request: gr.Request):
        """The session ended (its tab closed): stop its run or replay, and delete everything it
        made, now and once more after ``FORGET_AGAIN_SECONDS`` (a stopped run may still be
        writing its last files)."""
        session = request.session_hash or ""
        if not _SESSION.fullmatch(session):
            return
        stop_session(session)
        live_latest.pop(session, None)
        folder = session_root / session
        shutil.rmtree(folder, ignore_errors=True)
        threading.Timer(FORGET_AGAIN_SECONDS, shutil.rmtree, (folder,),
                        {"ignore_errors": True}).start()

    def new_run_dir(session, scene_dir, prefix=""):
        run_dir = (session_dir(session) / "runs" / Path(scene_dir).name
                   / (prefix + time.strftime("%Y%m%d_%H%M%S")))
        run_dir.parent.mkdir(parents=True, exist_ok=True)   # the log and manifest sit beside it
        return run_dir

    def run(mode, scene_dir, session, play, intermediate, low_vram, extra, *controls):
        """Reconstruct the selected scene, streaming ``[log, status, table, files, viewer, task
        bars]``: a bundled example with a recording made with these settings plays it when
        ``play`` (the panel's "Play recorded runs" box) is ticked, without a GPU; anything
        else runs live. ``intermediate``: the 3D view also shows the blocks' previews as they
        come. ``controls``: the option boxes, then the choice menus."""
        try:
            yield from _run(mode, scene_dir, session, play, intermediate, low_vram, extra,
                            *controls)
        finally:
            halted.pop(session, None)

    def _run(mode, scene_dir, session, play, intermediate, low_vram, extra, *controls):
        if stopped(session):
            yield gr.skip(), "Stopped", *[gr.skip()] * 4
            return
        if not scene_dir:
            raise gr.Error("Select or add a scene first.")
        options = method.options(mode)
        ticked, picked = controls[:len(options)], controls[len(options):]
        shown = shown_settings(mode, picked)
        intermediate = intermediate and (shown is None or INTERMEDIATE in shown)
        if play and playable(mode, scene_dir, extra, ticked, picked):
            yield from replay(mode, scene_dir, session, intermediate)
            return
        if gpu := gpu_error():
            raise gr.Error(gpu)
        if not (yield from wait_for_gpu(run_slots, session,
                                        (gr.skip(), _WAITING, *[gr.skip()] * 4))):
            yield gr.skip(), "Stopped", *[gr.skip()] * 4
            return
        try:   # holding the GPU
            scene_dir = Path(scene_dir)
            run_dir = new_run_dir(session, scene_dir)
            if not roomy:
                segmenter.release()
            try:
                check_available(mode, picked)
                overrides, stage = method.run_overrides(
                    mode, scene_dir.parents[1], scene_dir.name,
                    {"auto": auto_low_vram, "on": True, "off": False}[low_vram],
                    [*settings_args(mode, ticked, picked),
                     *(["--source", source] if (source := _source(mode, scene_dir)) else []),
                     *method.RUN_ARGS, *runner.warm, f"output.output_dir={run_dir}",
                     # no previews to show: none written either (they cost run time)
                     *([] if intermediate else ["output.save_previews=false"]),
                     *shlex.split(extra or "")])
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            # A run the host runs as a command of its own (``run_command``: e.g. a method in
            # another environment), in a process of its own instead of the warm worker.
            command = getattr(method, "run_command", lambda _: None)(overrides)
            key = getattr(method, "worker_key", lambda _: None)(overrides)
            if command is None and key != warm_key[0]:
                runner.stop()   # warm for other runs: this one starts a fresh worker
                warm_key[0] = key
            # The staging command first (ActionMesh's fit of a dynamic scene), on its own: below
            # ROOMY_GPU_GIB it would not fit beside the warm worker, which the run starts again.
            stage = stage and runner.new_stage(stage)
            job = (Command(command[0], command[1], method.ROOT) if command
                   else runner.new_run())   # this run's own Stop and exit status
            if command or (stage and not roomy):
                runner.stop()   # the warm worker, whose models the run needs the room of

            def stop():
                if stage:
                    stage.stop()
                job.stop()

            def source():
                if stage:
                    yield from stage.run()
                    if stage.returncode:
                        return
                yield from (job.run() if command else job.run(overrides))

            def checked(chunks):
                """``chunks``, stopped again after each once Stop was pressed: a Stop pressed
                before the run's process existed had nothing to end (a stopped worker or
                command starts its own on ``run``)."""
                for chunk in chunks:
                    yield chunk
                    if stopped(session):
                        stop()

            running[session] = stop
            try:
                if stopped(session):   # pressed while it was being set up
                    yield gr.skip(), "Stopped", *[gr.skip()] * 4
                    return
                yield from stream(run_dir, checked(source()),
                                  lambda: (stage and stage.returncode) or job.returncode,
                                  abandon=stop, intermediate=intermediate,
                                  objects=_object_count(mode, scene_dir))
            finally:
                running.pop(session, None)
                runner.start()     # warm again for the next click (a no-op if it still is)
        finally:
            run_slots.release()

    def replay(mode, scene_dir, session, intermediate=True):
        """Play the selected example's recorded run (Stop reaches it through ``replaying``),
        fetching a published one first if it is not here yet."""
        scene = Path(scene_dir).name
        root = replay_mod.recording(replay_root, mode, scene)
        if root is None:
            yield gr.skip(), "Fetching this example's recorded run…", *[gr.skip()] * 4
            try:
                root = replay_mod.fetch(replay_root, mode, scene, method.REPLAYS_URL)
            except OSError as exc:
                root = None
                why = f" ({exc})"
            else:
                why = ""
            if root is None:
                raise gr.Error(f"Could not fetch the recorded run{why}: untick "
                               "**Play recorded runs** to reconstruct it live.")
        if not replay_mod.matches(root, recording_key(mode, scene_dir)):
            raise gr.Error("This example's published recording is of other inputs or "
                           "settings: untick **Play recorded runs** to reconstruct it live.")
        playback = replaying[(session, mode)] = replay_mod.Replay(root)
        if stopped(session):   # pressed while it was fetched
            playback.stop()
        note = ("Recorded run of this example · untick **Play recorded runs** to "
                "reconstruct it again")
        try:
            yield from stream(new_run_dir(session, scene_dir, "replay_"),
                              playback.run, lambda: playback.returncode, abandon=playback.stop,
                              done_status=note, intermediate=intermediate,
                              objects=_object_count(mode, scene_dir))
        finally:
            replaying.pop((session, mode), None)

    def stream(run_dir, source, returncode, abandon, done_status=None, intermediate=True,
               objects=0):
        """Follow one run in ``run_dir``: ``source``'s raw output (or ``source(run_dir)``'s,
        a replay writing the run dir itself) into ``[log, status, steps, files, viewer,
        task bars]``, once a second. ``abandon`` ends the run if the page goes away;
        ``done_status`` replaces the status line once it ended successfully; ``objects``,
        the scene's count, measures a block that works object by object."""
        chunks: queue.Queue = queue.Queue()

        def read():   # one line per item, ending kept: tqdm's "\r" means it is overwritten
            # The whole log also goes beside the run dir, so a failed run can be read later.
            pending = ""
            try:
                with open(run_dir.with_name(run_dir.name + ".log"), "w") as saved:
                    for chunk in (source(run_dir) if callable(source) else source):
                        saved.write(chunk)   # raw reads: any number of lines
                        *done, pending = _LINE_END.split(pending + chunk)
                        if done and not pending and done[-1].endswith("\r"):
                            pending = done.pop()   # its "\n" may be in the next read
                        for line in done:
                            chunks.put(line)
                if pending:
                    chunks.put(pending)
            except Exception:   # noqa: BLE001 — e.g. ZeroGPU aborting the GPU call: its
                chunks.put(traceback.format_exc())   # traceback ends the log, says why
            finally:
                chunks.put(None)   # always: without it the page would wait forever

        # In a copy of this request's context: a live run's GPU calls are made from this
        # thread, and ZeroGPU reads who asks (the visitor's token: their queue priority and
        # quota) from it. A plain thread starts with an empty one: an anonymous request.
        threading.Thread(target=contextvars.copy_context().run, args=(read,), daemon=True).start()
        lines, overwrite, log, ended, t0 = [], False, "", False, time.time()
        tasks = {}   # the running block's reported loops: {task: (n, total, stopped)}
        done = 0.0   # the run's bar never goes back (a block's next loop may start lower)
        viewer = gv.viewer_html(run_dir, dev=dev)   # emitted once; content arrives by manifest
        try:
            while True:
                deadline = time.time() + 1.0   # one page update a second, output or not
                while not ended and (left := deadline - time.time()) > 0:
                    try:
                        chunk = chunks.get(timeout=left)
                    except queue.Empty:
                        break
                    if chunk is None:
                        ended = True
                        break
                    log += chunk
                    text = chunk.rstrip("\r\n")
                    if gc.starts_block(text):
                        tasks = {}
                    # A progress line goes to the bars, not the log. It can arrive glued to
                    # the end of a tqdm fragment (stderr's "\r" pieces and stdout share a pipe).
                    if (cut := text.find(gc.PROGRESS_PREFIX)) >= 0:
                        if reported := gc.read_progress(text[cut:]):
                            tasks[reported[0]] = reported[1:]
                        text = text[:cut]
                        if not text:
                            continue
                    if overwrite and lines:
                        lines[-1] = text
                    else:
                        lines = (lines + [text])[-LOG_LINES:]
                    overwrite = chunk.endswith("\r")
                rc = returncode() if ended else None
                gv.write_manifest(run_dir, done=ended, intermediate=intermediate)
                done = max(done, gc.run_progress(run_dir, log, tasks, method.STEPS, objects))
                # Before the first step, a loop running there has the bar to itself (ActionMesh's
                # fit of a clip, each of its stages): the run's own bar starts at its first step.
                startup = gc.startup_task(log, tasks)
                bar = startup[1] / startup[2] if startup else done
                status = gc.status_text(ended, rc, log, time.time() - t0, method.PHASES, run_dir,
                                        method.STEPS, getattr(method, "STEP_LABELS", None),
                                        tasks, getattr(method, "SHOWN_TASKS", ()))
                if done_status and ended and rc == 0:
                    status = done_status
                per_frame = run_dir / "final" / "gaussians" / "world"   # a clip's, one per frame
                if ended and per_frame.is_dir() and not per_frame.with_suffix(".zip").is_file():
                    shutil.make_archive(str(per_frame), "zip", per_frame)
                files = [p for p in (
                    *sorted((run_dir / "final" / "gaussians").glob("world*.ply")),
                    per_frame.with_suffix(".zip"),
                    run_dir / "final" / "poses.json") if p.is_file()]
                yield ("\n".join(lines), status,
                       gc.block_progress(run_dir, log, method.NAME, method.STEPS),
                       gr.update(value=_downloads(files) if files else "",
                                 visible=bool(files)), viewer,
                       gr.update(value="" if ended else gc.progress_bar(bar),
                                 visible=not ended))
                viewer = gr.skip()
                if ended:
                    return
        finally:
            if not ended:      # abandoned (the tab closed, or a newer run took over)
                abandon()

    def send_report(mode, status, session):
        """Email the session's newest run log, its settings and ``status`` (the failure as
        the page said it) to the authors (``ui/report.py``): ``(button, note)``."""
        logs = sorted((session_dir(session) / "runs").glob("*/*.log"),
                      key=lambda f: f.stat().st_mtime)
        if not logs:
            yield gr.skip(), "No run log to send."
            return
        if not report.take_slot(session):
            yield gr.update(interactive=False), "Enough reports from this page for now: thanks."
            return
        yield gr.update(value="Sending…", interactive=False), gr.skip()
        run_dir = logs[-1].with_suffix("")
        config = run_dir / "config.yaml"
        version = getattr(method, "VERSION", "")
        attachments = {"run.log": logs[-1].read_text(errors="replace")[-400_000:]}
        if config.is_file():
            attachments["config.yaml"] = config.read_text(errors="replace")
        try:
            report.send(f"[{method.NAME} demo {version}] failed run: {mode}, {run_dir.parent.name}",
                        f"{status}\n\nMode: {mode}\nScene: {run_dir.parent.name}\n"
                        f"Run: {run_dir.name}\nDemo: {method.NAME} {version}\n", attachments)
        except Exception as exc:   # noqa: BLE001 — said on the page, the run's state kept
            print(f"[report] not sent: {type(exc).__name__}: {exc}", flush=True)
            yield (gr.update(value=_REPORT, interactive=True),
                   "It could not be sent just now: try again later.")
            return
        yield gr.update(value="Sent, thank you"), "The authors have the log and settings."

    def source_picker(mode, visible):
        """Where ``mode``'s scenes come from, the host's ``DEV_SOURCES`` beside the examples."""
        sources = _sources(mode) if dev else {}
        with gr.Column(elem_id=f"source-{mode}", elem_classes=["scene-source", *gc.off(visible)]):
            return gr.Radio([_EXAMPLES, *sources], value=_EXAMPLES, label="Scenes from",
                            show_label=False, container=False, visible=bool(sources),
                            elem_classes=["segmented"])

    def mode_panel(mode, source, visible):
        staged = scenes(mode)
        first = staged[0] if staged else None
        init_gallery, init_status = describe(mode, first)
        with gr.Column(elem_id=f"panel-{mode}", elem_classes=gc.off(visible)):
            selected = gr.State(first)
            scene_list = gr.State(staged)
            with gr.Column(elem_classes=["tile-panel"]):
                # Whether "Add your own" is open, in the selected scene's place (a hidden box,
                # not a State: the browser swaps the two, toggle_js).
                add_open = gr.Checkbox(not staged, visible="hidden")

                @gr.render(inputs=[scene_list, selected, add_open, source])
                def _grid(names, current, adding, source):
                    if source != _EXAMPLES:
                        names = scenes(mode, source)
                    with gr.Row(elem_classes=["scene-row"]):
                        if source == _EXAMPLES:   # an upload joins the examples
                            with gr.Column(scale=0, min_width=_CARD_PX,
                                           elem_classes=["scene-cell"]):
                                add_card = gr.Button("+ Add your own", elem_classes=[
                                    "add-card", *(["selected"] if adding else [])])
                            add_card.click(lambda shown: not shown, inputs=add_open,
                                           outputs=add_open)
                        for card in scene_cards(mode, names):   # none is selected while adding
                            picked = ["selected"] if card["dir"] == current and not adding else []
                            with gr.Column(scale=0, min_width=card["width"],
                                           elem_classes=["scene-cell"]):
                                thumb = gr.Image(value=card["thumb"], height=_CARD_PX,
                                                 width=card["width"], interactive=False,
                                                 label=_title(card["name"]),
                                                 buttons=[], sources=[],
                                                 elem_classes=["scene-card", *picked])
                            thumb.select(functools.partial(select_scene, mode, card["dir"]),
                                         outputs=[selected, gallery, status]).then(
                                lambda: False, outputs=add_open)

            # The selected scene: run it, its settings, its 3D view (hidden while adding).
            with gr.Column(elem_id=f"scene-{mode}", elem_classes=gc.off(bool(staged))):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.HTML('<div class="section-title first">Selected scene</div>',
                                padding=False)
                        gallery = gr.Gallery(
                            show_label=False, value=init_gallery,
                            columns=_GRID_COLS, object_fit="contain", allow_preview=True,
                            buttons=["download"], elem_classes=["scene-tiles"])
                        status = gr.Markdown(init_status, elem_classes=["scene-summary"])
                        run_btn, stop_btn = gc.run_stop_buttons("Reconstruct")
                        # "hidden" (not False) on dynamically-toggled components: Gradio 6 leaves
                        # visible=False unmounted and replays earlier hide updates when first shown.
                        long_note = gr.Markdown(visible="hidden", elem_classes=["long-note"])
                        gr.HTML('<div class="section-title">Settings</div>', padding=False)
                        with gr.Column(elem_classes=["controls-tile"]):
                            first_recorded = bool(recorded(mode, first))
                            ticks = recorded_ticks(mode) if first_recorded else default_ticks(mode)
                            specs, menus = method.options(mode), method.choices(mode)
                            options, choices = [None] * len(specs), [None] * len(menus)
                            advanced = set(getattr(method, "ADVANCED_OPTIONS", ()))
                            picks = default_picks(mode)
                            shown = shown_settings(mode, picks)

                            def place(under_advanced: bool):
                                """The option boxes and choice menus in (or out of) Advanced:
                                the boxes first, or the menus with ``MENUS_FIRST``."""
                                def boxes():
                                    for i, (label, info, *_) in enumerate(specs):
                                        if (label in advanced) == under_advanced:
                                            options[i] = gr.Checkbox(
                                                label=label, value=ticks[i], info=info,
                                                visible=_shown(shown is None or label in shown))

                                def dropdowns():
                                    for i, menu in enumerate(menus):
                                        label, info, _ = menu
                                        if (label in advanced) == under_advanced:
                                            choices[i] = gr.Dropdown(
                                                labelled(label, offered_names(mode, first, menu)),
                                                value=picks[i], label=label, info=info,
                                                visible=_shown(shown is None or label in shown))

                                for make in ((dropdowns, boxes)
                                             if getattr(method, "MENUS_FIRST", False)
                                             else (boxes, dropdowns)):
                                    make()

                            place(False)
                            intermediate = gr.Checkbox(
                                label=INTERMEDIATE, value=show_intermediate,
                                info="Each step in the 3D view as it comes.",
                                visible=_shown(shown is None or INTERMEDIATE in shown))
                            play_recorded = gr.Checkbox(
                                label="Play recorded runs", value=first_recorded,
                                interactive=first_recorded, visible=recordings,
                                elem_classes=["play-recorded"],
                                info="The example's recorded run, in ~15 s and without a GPU.")
                            play_wanted = gr.State(True)   # the visitor's tick, kept while grayed
                            with gr.Accordion("Advanced", open=False, elem_classes=["advanced"]):
                                place(True)
                                low_vram = gr.Dropdown(
                                    [("Auto (from the free GPU memory)", "auto"), ("On", "on"),
                                     ("Off", "off")],
                                    value="auto", label="Low-VRAM mode",
                                    info="Slower, to fit a 24 GB GPU.", visible=dev)
                                extra = gr.Textbox(label="Extra Hydra overrides", value="",
                                                   visible=dev, placeholder="key=value …")
                    with gr.Column(scale=2, elem_classes=["view-column"]):
                        viewer = gr.HTML(gv.viewer_html(None, dev=dev), padding=False)
                        run_status = gr.Markdown("", elem_classes=["run-status"])
                        with gr.Row(elem_classes=["report-row"]):
                            report_btn = gr.Button(_REPORT, size="sm", scale=0, visible="hidden")
                            report_note = gr.Markdown(_REPORT_NOTE, visible="hidden",
                                                      elem_classes=["report-note"])
                        tasks_view = gr.HTML("", visible="hidden", padding=False)
                        files = gr.HTML(visible="hidden", padding=False)
                        with gr.Row(visible=dev, elem_classes=["view-toggles"]):
                            viewer_ui = gr.Checkbox(label="3D controls", value=gv.ui_default(),
                                                    container=False, elem_classes=["bare-toggle"])
                            viewer_ui.change(None, inputs=viewer_ui, js=gv.UI_TOGGLE_JS)
                            details = gr.Checkbox(label="Run details", value=dev,
                                                  container=False, elem_classes=["bare-toggle"])
                            details.change(None, inputs=details,
                                           js=gc.toggle_js([f"details-{mode}"]))
                        with gr.Column(elem_id=f"details-{mode}",
                                       elem_classes=["run-details", *gc.off(dev)]):
                            steps = gr.HTML("", visible=dev, padding=False,
                                            elem_classes=["run-steps"])
                            log = gr.Textbox(label="Log", lines=18, max_lines=18, autoscroll=True,
                                             visible=dev, interactive=False, buttons=["copy"],
                                             placeholder="What the run prints shows here.",
                                             elem_classes=["run-log"])
                run_outputs = [log, run_status, steps, files, viewer, tasks_view]

            # "Add your own", opened by its card among the examples, in the selected scene's
            # place: what to upload and name beside a large view of SAM3's masks.
            with gr.Column(elem_id=f"add-{mode}", elem_classes=gc.off(not staged)):
                gr.HTML('<div class="section-title first">Add your own</div>', padding=False)
                with gr.Column(elem_classes=["add-panel"]):
                    with gr.Row():
                        with gr.Column(scale=1, min_width=260):
                            gr.HTML('<div class="seg-step"><b>1</b> Upload</div>', padding=False)
                            if mode == "dynamic":
                                upload = gr.File(
                                    label="One video, or the frames of a clip (sorted by "
                                          "filename)",
                                    file_count="multiple",
                                    file_types=[*_IMAGE_EXTS, *_VIDEO_EXTS],
                                    type="filepath")
                                gr.Markdown(_clip_note(), elem_classes=["upload-note"])
                            elif mode != "image":
                                upload = gr.File(
                                    label="Views of one static scene (sorted by filename)",
                                    file_count="multiple", file_types=[*_IMAGE_EXTS],
                                    type="filepath")
                            else:
                                # A file, not an image box: Gradio would decode an image box's
                                # upload itself, failing with no word on a file it cannot read.
                                upload = gr.File(label="One image", file_count="single",
                                                 file_types=[*_IMAGE_EXTS], type="filepath")
                            gr.Markdown(_HOW_IT_WORKS, elem_classes=["seg-guide"])
                        # Whether there are frames to mark (it shows the masks' column).
                        has_frames = gr.Checkbox(False, visible="hidden")
                        with gr.Column(scale=2, min_width=320, elem_id=f"masks-{mode}",
                                       elem_classes=gc.off(False)):
                            # Step 2, over the image: the two ways to prompt SAM3, which
                            # combine: names (each finds every match), and clicks (Add / Carve,
                            # Undo, Clear); Segment, the one thing that runs SAM3; then the
                            # objects as chips in their masks' colours, the one the clicks
                            # refine selected, and "+ New object" last.
                            gr.HTML('<div class="seg-step"><b>2</b> Mark the objects: by name, '
                                    'by clicking, or both</div>', padding=False)
                            with gr.Row(elem_classes=["seg-tools"]):
                                classes = gr.Textbox(
                                    value="", show_label=False, container=False,
                                    placeholder="Find by name: mug, plush toy… (each finds "
                                                "every match)",
                                    elem_classes=["seg-names"])
                            with gr.Row(elem_classes=["seg-tools"]):
                                gr.HTML('<span class="seg-or">or click on the image:</span>',
                                        padding=False, elem_classes=["seg-or-wrap"])
                                point_kind = gr.Radio(
                                    [("Add", "add"), ("Carve", "carve")], value="add",
                                    show_label=False, container=False,
                                    elem_classes=["segmented", "seg-mode"])
                                undo_btn = gr.Button("↶ Undo", size="sm",
                                                     elem_classes=["seg-quiet"])
                                clear_btn = gr.Button("Clear clicks", size="sm",
                                                      elem_classes=["seg-quiet"])
                            with gr.Row(elem_classes=["seg-tools"]):
                                target_pick = gr.Radio(
                                    [_NEW_CHIP], value=_NEW_CHIP[1], show_label=False,
                                    container=False, elem_classes=["seg-chips"])
                                obj_name = gr.Textbox(value="object", show_label=False,
                                                      placeholder="its name", container=False,
                                                      elem_classes=["seg-name"])
                                remove_btn = gr.Button("✕ Remove", size="sm", visible="hidden",
                                                       elem_classes=["seg-quiet"])
                            # Segment right over the image, for the names and the clicks alike:
                            # beside it, what a click does now.
                            with gr.Row(elem_classes=["seg-tools", "seg-run"]):
                                pt_note = gr.Markdown("", elem_classes=["pt-note"])
                                segment_btn = gr.Button("Segment", variant="secondary",
                                                        interactive=False,   # until a prompt
                                                        elem_classes=["seg-go"])
                            canvas = gr.Image(show_label=False, type="numpy", interactive=False,
                                              height=_CANVAS_PX, buttons=["fullscreen"],
                                              elem_classes=["mask-canvas"])
                            if mode != "image":
                                gr.HTML(f'<div class="field-title">All {_view_noun(mode)}s: click '
                                        'one to show and click it above</div>', padding=False)
                            strip = gr.Gallery(
                                show_label=False, visible=mode != "image", columns=_GRID_COLS,
                                height=150, object_fit="contain", allow_preview=False,
                                buttons=["download", "fullscreen"], elem_classes=["strip"])
                            # Under the image, not over it: the image never moves under a click.
                            seg_bar = gr.HTML("", padding=False)
                            live_note = gr.Markdown("", elem_classes=["live-note"])
                    # Step 3 under both columns, so a phone stacks the steps in order.
                    with gr.Row(elem_classes=["seg-final"]):
                        gr.HTML('<div class="seg-step"><b>3</b> Add it to the scenes</div>',
                                padding=False)
                        # Back: the panel closes, keeping what is in it for next time.
                        back_btn = gr.Button("← Back to scenes", elem_classes=["seg-quiet"])
                        prep_btn = gr.Button("Add to scenes", variant="primary",
                                             elem_classes=["seg-go"],
                                             interactive=False)   # until an upload is read
                    add_note = gr.Markdown("")
                    added = gr.State(False)
                pts_state = gr.State([])        # the clicks (see "prompts by clicks")
                frames_state = gr.State([])     # every view, at preview size
                shown_state = gr.State([])      # every view with its last masks
                view_state = gr.State(0)        # the view prompted on (the canvas)
                ids_state = gr.State([])        # every view's object ids, from the last masks
                index_state = gr.State({})      # their names
                target_state = gr.State(None)   # [view, x, y] in the object clicks refine
                ran_state = gr.State(None)      # the prompt the masks shown come from

        # SAM3 runs on Segment (or Enter in the names box) only; its bar says how far it is.
        live = dict(fn=_with_session(live_masks, mode),
                    inputs=[frames_state, view_state, classes, pts_state, target_state],
                    outputs=[canvas, strip, shown_state, live_note, ids_state, index_state,
                             seg_bar], show_progress="hidden")
        targets = dict(fn=_targets,
                       inputs=[ids_state, index_state, target_state, obj_name, pts_state],
                       outputs=[target_state, target_pick, pt_note, obj_name, remove_btn])
        # A change to the prompt (names, clicks) only says the masks are now behind it.
        # Segment is active only while the prompt differs from the one the masks come from: set
        # after every change to it, and after each run (a change made during the run keeps it).
        pending = dict(fn=_segment_button, inputs=[classes, pts_state, ran_state],
                       outputs=[live_note, segment_btn], queue=False, show_progress="hidden")
        ran = dict(fn=_prompt_of, inputs=[classes, pts_state], outputs=ran_state, queue=False,
                   show_progress="hidden")
        segment_btn.click(**ran).then(**live).then(**targets).then(**pending)
        classes.submit(**ran).then(**live).then(**targets).then(**pending)
        # Gradio 6's Textbox.input fires on keypress only (misses Backspace and paste).
        classes.change(**pending)

        def load_canvas(ups):
            frames, why = _upload_frames(ups)
            if why:
                gr.Warning(why)
            return (frames[0] if frames else None, frames, frames, frames, 0, [], [], {}, None,
                    gr.update(interactive=bool(frames)), bool(frames),
                    f"Error: {why}" if why else "", _FIRST_PROMPT if frames else "", "", None)

        upload.change(load_canvas, inputs=upload,
                      outputs=[canvas, strip, frames_state, shown_state, view_state, pts_state,
                               ids_state, index_state, target_state, prep_btn, has_frames,
                               add_note, live_note, seg_bar, ran_state]).then(
            **targets).then(**pending)

        def redraw(entries, shown, view, ids, target):
            """The clicks at once, on the last masks (the new ones follow)."""
            base = shown[view] if shown and view < len(shown) else None
            picked = _object_at(ids, target)
            selected = (np.asarray(ids[view]) == picked) if picked and view < len(ids) else None
            return _pt_draw(base, entries, view, selected), entries, target

        # Every click counts (Gradio would drop one made while the last is pending), and they
        # apply one at a time (two at once would both add to the same list).
        edit = dict(outputs=[canvas, pts_state, target_state], trigger_mode="multiple",
                    concurrency_limit=1)
        state = [shown_state, view_state, ids_state]

        def click(entries, shown, view, ids, target, kind, name, evt: gr.SelectData,
                  request: gr.Request):
            """A click on the prompt view: on a found object while making a new one, it
            selects that object (and refines it); otherwise it is the target's. Ignored while
            SAM3 segments: the masks it would be read against are about to change."""
            if request.session_hash in segmenting:
                gr.Info("SAM3 is still segmenting: click again once it is done.")
                return gr.skip(), gr.skip(), gr.skip()
            if not shown:
                return gr.skip(), gr.skip(), gr.skip()
            h, w = np.shape(shown[view])[:2]
            point = [view, (evt.index[0] + 0.5) / w, (evt.index[1] + 0.5) / h]
            if target is None and _object_at(ids, point):
                target = point
            return redraw(_pt_add(entries, point[1:], kind, name, view, target), shown, view,
                          ids, target)

        def pick_target(choice, entries, shown, view, ids, name):
            """A chip: a found object (its deepest point), or "+ New object"."""
            if not choice:
                return gr.skip(), gr.skip(), gr.skip()
            if choice == _NEW_CHIP[1]:
                return redraw(_pt_new_object(entries, name, view), shown, view, ids, None)
            return redraw(entries, shown, view, ids, _inside(ids, int(choice), view))

        def pick_view(shown, entries, ids, target, evt: gr.SelectData):
            return evt.index, redraw(entries, shown, evt.index, ids, target)[0]

        canvas.select(click, inputs=[pts_state, *state, target_state, point_kind, obj_name],
                      **edit).then(**targets).then(**pending)
        target_pick.input(pick_target, inputs=[target_pick, pts_state, *state, obj_name],
                          **edit).then(**targets)
        obj_name.change(**targets)
        strip.select(pick_view, inputs=[shown_state, pts_state, ids_state, target_state],
                     outputs=[view_state, canvas])
        remove_btn.click(lambda e, sh, v, ids, t: redraw(_pt_remove(e, t), sh, v, ids, None),
                         inputs=[pts_state, *state, target_state], **edit).then(
            **targets).then(**pending)
        undo_btn.click(lambda e, sh, v, ids, t: redraw(_pt_undo(e), sh, v, ids, t),
                       inputs=[pts_state, *state, target_state], **edit).then(
            **targets).then(**pending)
        clear_btn.click(lambda sh, v, ids: redraw([], sh, v, ids, None), inputs=state,
                        **edit).then(**targets).then(**pending)

        back_btn.click(lambda: False, outputs=add_open)
        source.input(lambda: False, outputs=add_open)
        add_open.change(None, inputs=add_open, js=gc.toggle_js([f"add-{mode}"], [f"scene-{mode}"]))
        has_frames.change(None, inputs=has_frames, js=gc.toggle_js([f"masks-{mode}"]))

        def after_add(ok):
            """Once added: close the panel and empty it, so the new scene, selected above, is
            what shows."""
            if not ok:
                return (gr.skip(),) * 7
            return False, _EXAMPLES, None, "", [], None, None

        prep_btn.click(_with_session(prepare, mode),
                       inputs=[upload, classes, pts_state, scene_list],
                       outputs=[selected, scene_list, gallery, status, added,
                                add_note]).success(
            after_add, inputs=added, outputs=[add_open, source, upload, classes,
                                              pts_state, target_state, ran_state])
        # A newly selected scene sets its settings, and "Play recorded runs" follows both.
        controls = [*options, *choices]
        box = dict(fn=functools.partial(play_box, mode),
                   inputs=[selected, play_wanted, extra, *controls], outputs=play_recorded,
                   queue=False)
        note = dict(fn=functools.partial(long_run_note, mode),
                    inputs=[selected, play_recorded, extra, *controls], outputs=long_note,
                    queue=False)
        play_recorded.input(lambda on: on, inputs=play_recorded, outputs=play_wanted,
                            queue=False)
        selected.change(functools.partial(scene_settings, mode), inputs=[selected, *choices],
                        outputs=controls, queue=False).then(**box).then(**note)
        # (in turn: a menu's old choice, sent once the scene's are listed, is refused)
        gr.on([c.change for c in (*controls, extra)], **box)
        if hasattr(method, "shown"):   # the settings the picked menus show (the method's)
            def visibility(*picked, mode=mode):
                shown = shown_settings(mode, picked)
                return [gr.update(visible=label in shown) for label, *_ in
                        (*method.options(mode), *method.choices(mode), (INTERMEDIATE,))]

            gr.on([c.change for c in choices], visibility, inputs=choices,
                  outputs=[*controls, intermediate], queue=False)
        gr.on([play_recorded.change, *(c.change for c in controls)], **note)
        # A failed run offers its report (when the host can send one): the visitor's choice.
        def offer_report(text):
            failed = report.enabled() and text.startswith("Failed")
            return (gr.update(value=_REPORT, interactive=True, visible=failed),
                    gr.update(value=_REPORT_NOTE, visible=failed))

        run_status.change(offer_report, inputs=run_status, outputs=[report_btn, report_note],
                          queue=False)
        report_btn.click(_with_session(send_report, mode), inputs=run_status,
                         outputs=[report_btn, report_note])
        return dict(run=run_btn, stop=stop_btn, handler=_with_session(run, mode),
                    inputs=[selected, play_recorded, intermediate, low_vram, extra,
                            *options, *choices],
                    outputs=run_outputs)

    first_mode = next(iter(modes))
    with gr.Blocks(title=method.NAME,
                   delete_cache=(SWEEP_SECONDS, MAX_AGE_SECONDS)) as demo:
        demo.unload(forget)
        with gc.header(method.TITLE, getattr(method, "BRAND", "")):
            if links := getattr(method, "LINKS", ()):   # a method without: none
                gr.HTML(gc.header_links(links), padding=False)
            if getattr(method, "THEME_BUTTON", False):   # its label is the CSS's (the next mode)
                gr.Button("\u200b", size="sm", elem_classes=["theme-toggle"]).click(
                    None, js=gc.THEME_TOGGLE_JS)
        if gpu := gpu_error():
            gr.Markdown(f"> ⚠️ **{gpu}**")
        # The title, then the modes as its tabs, then the mode's sources.
        with gr.Row(elem_classes=["gallery-tabs"]):
            gr.HTML('<div class="section-title first">Scene gallery</div>', padding=False)
            buttons = [gr.Button(label, size="sm", elem_classes=["gallery-tab"],
                                 variant="primary" if mode == first_mode else "secondary")
                       for mode, label in modes.items()]
            sources = [source_picker(mode, mode == first_mode) for mode in modes]
        built = [mode_panel(mode, source, mode == first_mode)
                 for mode, source in zip(modes, sources, strict=True)]

        def switch(target):
            return [gr.update(variant="primary" if m == target else "secondary") for m in modes]

        for mode, button in zip(modes, buttons, strict=True):
            button.click(None, js=gc.toggle_js(
                [f"panel-{mode}", f"source-{mode}"],
                [f"{part}-{m}" for m in modes if m != mode for part in ("panel", "source")]))
            button.click(functools.partial(switch, mode), outputs=buttons, queue=False)
        for w in built:
            gc.wire_run(**w, halt=halt, start=arm, lock=buttons)
        gc.credits(f"{method.NAME} demo {method.VERSION}" if getattr(method, "VERSION", "")
                   else "", reports=report.enabled())
    return demo


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default=str(method.ROOT / "results" / "demo_app"))
    parser.add_argument("--dev", action="store_true",
                        help="also show the steps, the log, the Low-VRAM menu and the "
                             "extra-overrides box, and offer the method's DEV_MODES")
    # Left to Gradio when not given: it reads GRADIO_SERVER_NAME / GRADIO_SERVER_PORT, else
    # 127.0.0.1:7860 — so a container sets its address (0.0.0.0) in its environment.
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--intermediate", action="store_true",
                        help="tick 'Show intermediate results' by default: the 3D view follows "
                             "each step (unticked: the inputs, then the result); a method's "
                             "SHOW_INTERMEDIATE = True does so on every launch")
    parser.add_argument("--in-process", action="store_true",
                        help="run the method in this process, not a worker (ZeroGPU)")
    args = parser.parse_args()
    work_dir = Path(args.work_dir).resolve()
    # No limit: the GPU's work takes turns by itself (``run_slots``, ``seg_lock``).
    build_demo(work_dir, dev=args.dev, in_process=args.in_process,
               show_intermediate=args.intermediate
               or getattr(method, "SHOW_INTERMEDIATE", False)).queue(
        default_concurrency_limit=None).launch(
        server_name=args.host, server_port=args.port, share=args.share,
        theme=gc.theme(), css=_CSS + getattr(method, "BRAND_CSS", ""),
        js=gc.LIGHTBOX_JS + (gc.THEME_LOAD_JS if getattr(method, "THEME_BUTTON", False) else ""),
        allowed_paths=[str(work_dir), str(gv.VIEWER_PAGE.parent), gv.bundle_root()])


if __name__ == "__main__":
    main()
