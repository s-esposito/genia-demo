#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""The demo app: pick or upload a scene, mask its objects with SAM3, reconstruct it.

    python demo/app.py                    # http://127.0.0.1:7860
    python demo/app.py --dev              # also the step table, the log, the run's files and
                                          # the method's DEV_MODES
    python demo/app.py --share            # also a public Gradio link
    python demo/app.py --work-dir DIR     # sessions and recordings (default: results/demo_app)
    python demo/app.py --in-process       # the method in this process (ZeroGPU), no worker
    python demo/app.py --no-intermediate  # the 3D view: the inputs, then the result (a run option)

This package names no method. The one it runs is the host's ``demo/method.py``, imported as
``method`` (the README lists what it reads there): its modes (``run_demo.py`` settings), run
options and choices, and steps. Each mode starts from the bundled scenes in ``demo/data``;
"Add your own" masks an upload with SAM3, by naming the objects or by clicking them on the
first view (SAM3 carries the clicks to the other views), and adds it to the scenes.
**Reconstruct** runs ``demo/run_demo.py``'s recipe on the selected scene, ``--low-vram``
included, in a warm worker (``ui/worker.py``): one process that loads the method's models
as the app starts and keeps them between runs, so a click starts reconstructing at once.
The 3D view shows the input cameras and depth cloud as soon as preprocessing has run, then
the reconstruction. For a bundled example with a recorded run (``demo/record_examples.py``,
into ``<work-dir>/replays``) Reconstruct plays that recording instead, in ~15 s and without
a GPU, unless **Play recorded runs** is unticked or a run option or choice is off its
default.

What a visitor makes stays theirs and temporary: their uploads, SAM3's masks and their runs
(examples included) go into a folder of their session (``<work-dir>/sessions/<session>``),
listed only to them, and deleted when the session ends (the tab closes), after
``CACHE_SECONDS`` untouched, or when the app restarts; Gradio's own copies of uploaded and
served files are deleted after ``CACHE_SECONDS``. Nothing a visitor makes is recorded or kept:
the recordings are of the bundled examples only, made offline (``record_examples.py``).

The layout and the 3D view (3DView, the host's ``submodules/3DView``, built by its
``install.sh``) follow the GenerativeReconstruction framework's demo app; the look is 3DView's
own (``ui/style.py``).

SAM3 runs in a child process, started on the first segmentation. On a GPU under
``ROOMY_GPU_GIB`` it is ended before each reconstruction (the two would not fit a 24 GB GPU
together); a larger one keeps it, and the method keeps more of its own models loaded too.
"""
import argparse
import functools
import html
import json
import multiprocessing
import os
import queue
import re
import shlex
import shutil
import threading
import time
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

import method   # the host method's demo/method.py, on the import path (see the package's README)
from genia_demo.ui import common as gc
from genia_demo.ui import replay as replay_mod
from genia_demo.ui import viewer as gv
from genia_demo.ui.inprocess import InProcess, gpu
from genia_demo.ui.worker import Worker

DATA = method.ROOT / "demo" / "data"
#: From this much GPU memory, SAM3 and every model the method can keep stay loaded between
#: runs; below it only what fits next to a run does (a 24 GB card).
ROOMY_GPU_GIB = 40
#: A ZeroGPU Space's GPU (its default size, half an RTX Pro 6000 Blackwell), which
#: ``nvidia-smi`` cannot see there outside a run.
ZEROGPU_GIB = 48

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
#: The only image formats Pillow reads in this process, Gradio's own decoding of an upload
#: included: a visitor's file never reaches its other decoders (TIFF, PSD, PDF, EPS, ...),
#: where most of Pillow's security fixes land.
_IMAGE_FORMATS = ("JPEG", "PNG", "WEBP")
Image.init()   # every plugin registered first, so none is registered after the cut
Image.ID[:] = [f for f in Image.ID if f in _IMAGE_FORMATS]
#: A dynamic scene can be uploaded as one video, sampled to ``method.CLIP_FRAMES`` frames.
_VIDEO_EXTS = {".mp4", ".mov", ".webm", ".avi", ".mkv"}
#: Uploads are downscaled to this long side (the bundled scenes are at most 1024 px).
MAX_SIDE = 1024
_PREVIEW_MAX = 512     # longest side shipped to the browser
_THUMB_MAX = 320       # longest side of an example-grid thumbnail
_GRID_COLS = 4
_CARD_COLS = 6       # example-scene cards per row: narrow enough to crop a photo only a little
_CARD_PX = 170
LOG_LINES = 200
#: Where the run's output splits into lines: after "\n", or after a "\r" not followed by "\n".
_LINE_END = re.compile(r"(?<=\n)|(?<=\r)(?!\n)")
#: Outline thickness of a mask preview in DISPLAYED pixels, in a `_TILE_PX` tile.
_OUTLINE_PX = 2
#: Display height of the first-view canvas in "Add your own".
_CANVAS_PX = 260
#: Click marker radius, as a fraction of the image's short side.
_MARKER_FRAC = 0.012
_POSITIVE_RGB, _NEGATIVE_RGB = (60, 220, 90), (240, 70, 70)

# Gallery tiles at a fixed size (Gradio's grid makes one image fill a wide column).
_TILE_PX = 150
_GALLERY_PX = 170
_CSS = f"""
.scene-tiles {{ padding-top: 40px; }}
.scene-summary, .scene-summary p, .live-note, .live-note p {{ text-align: center; }}
.scene-tiles .grid-wrap {{ height: {_GALLERY_PX}px !important; min-height: 0 !important;
                           max-height: none !important; }}
.scene-tiles .grid-container {{
  grid-template-columns: repeat(auto-fill, minmax(0, {_TILE_PX}px)) !important;
  grid-template-rows: none !important;
  grid-auto-rows: minmax(0, {_TILE_PX}px) !important;
  justify-content: start;
}}
.scene-tiles .thumbnail-item {{ max-width: {_TILE_PX}px; max-height: {_TILE_PX}px; }}
.scene-card button, .scene-card .image-frame {{ width: 100%; height: 100%; }}
.scene-card img {{ object-fit: cover !important; width: 100%; height: 100%; }}
{gc.CSS}
"""


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


# --- images and masks ------------------------------------------------------------------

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
    try:
        img = Image.open(path)
    except UnidentifiedImageError:
        raise gr.Error(f"{Path(path).name}: upload JPEG, PNG or WebP images.") from None
    return _downscaled(ImageOps.exif_transpose(img))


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
        raise gr.Error(f"Could not read frames from {Path(path).name}.")
    return frames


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


def _instance_borders(ids: np.ndarray, shown_px: int = _TILE_PX) -> np.ndarray:
    """True on the object side of every instance boundary: an outline per instance, about
    ``_OUTLINE_PX`` thick where the image is shown ``shown_px`` on its long side."""
    from scipy.ndimage import grey_dilation, grey_erosion
    width = max(1, round(_OUTLINE_PX * max(ids.shape) / shown_px))
    size = 2 * width + 1
    return (grey_dilation(ids, size=size) != grey_erosion(ids, size=size)) & (ids > 0)


def _preview(rgb_path: Path, mask_path: Path):
    """``(overlay, ids)``: the RGB outlined in its instances' palette colours, and the ids."""
    rgb_im = _fit(Image.open(rgb_path).convert("RGB"))
    mask_im = _fit(Image.open(mask_path), rgb_im.size, Image.NEAREST)
    rgb = np.array(rgb_im, dtype=np.float32)
    ids = np.array(mask_im)
    colours = np.zeros((256, 3), np.uint8)
    pal = mask_im.getpalette()
    if pal:
        flat = np.array(pal, np.uint8).reshape(-1, 3)
        colours[:len(flat)] = flat
    else:
        colours[1:] = (255, 0, 0)
    overlay = np.where(_instance_borders(ids)[..., None], colours[ids].astype(np.float32), rgb)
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


def _upload_list(uploads):
    return [uploads] if isinstance(uploads, str) else list(uploads or [])


def _names(classes) -> list[str]:
    """The comma-separated object names typed."""
    return [n.strip() for n in (classes or "").split(",") if n.strip()]


def _upload_frames(uploads) -> list:
    """An upload's views (a video's frames, sampled as ``prepare`` samples them) at preview
    size, for the live masks: [] when none can be read."""
    paths = sorted(_upload_list(uploads), key=lambda p: _natural_key(Path(p).name))
    try:
        views = (load_clip(paths[0], method.CLIP_FRAMES) if paths and _is_video(paths[0])
                 else [load_view(f) for f in paths])
    except (OSError, gr.Error):
        return []
    return [np.asarray(_fit(Image.fromarray(v))) for v in views]


# --- prompts by clicks: a plain list of entries, the last one being clicked ---------------
# An object: {"name", "view", "points" (relative x, y on that view), "labels" (1 adds, 0
# carves)}. A removal: {"remove": True, "view", "points": [one point], "labels": []}, which
# drops the object (found by name, or clicked) covering that point.

def _copy(entries):
    return [dict(e, points=list(e["points"]), labels=list(e["labels"])) for e in entries or []]


def _pt_add(entries, rel_xy, kind: str, name: str, view: int):
    """``entries`` with a click of ``kind`` ("add", "carve", "remove") at ``rel_xy`` on ``view``:
    a removal is an entry of its own; a point joins the object being clicked, or starts one
    when that object is on another view."""
    entries = _copy(entries)
    point = [float(rel_xy[0]), float(rel_xy[1])]
    if kind == "remove":
        return entries + [{"remove": True, "view": view, "points": [point], "labels": []}]
    last = entries[-1] if entries else None
    if last is None or last.get("remove") or (last["points"] and last["view"] != view):
        entries.append({"name": name or "object", "view": view, "points": [], "labels": []})
    entries[-1]["view"] = view
    entries[-1]["points"].append(point)
    entries[-1]["labels"].append(1 if kind == "add" else 0)
    return entries


def _pt_next_object(entries, name: str, view: int):
    entries = _copy(entries)
    if entries and not entries[-1].get("remove") and not entries[-1]["points"]:
        return entries
    return entries + [{"name": name or "object", "view": view, "points": [], "labels": []}]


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
    """The clicked objects that can be segmented (at least one point that adds)."""
    return [e for e in entries or [] if not e.get("remove") and 1 in e["labels"]]


def _removed(entries):
    """``[(view, x, y)]``: the removal clicks."""
    return [(e["view"], *e["points"][0]) for e in entries or [] if e.get("remove")]


def _pt_summary(entries) -> str:
    objects = [e for e in entries or [] if not e.get("remove") and e["points"]]
    removed = len(_removed(entries))
    if not objects and not removed:
        return ("_Name the objects above, or click them here: **Adds** grows an object (or "
                "starts one), **Carves** cuts from it, **Removes** drops a found object._")
    parts = [f"**{i}. {o['name']}** — {sum(o['labels'])}+ / "
             f"{len(o['labels']) - sum(o['labels'])}−" for i, o in enumerate(objects, start=1)]
    return " · ".join(parts + ([f"{removed} removed"] if removed else []))


def _pt_draw(base, entries, view: int = 0):
    """``base`` with ``view``'s clicks marked: filled to add, ringed to carve, a cross to
    remove."""
    if base is None:
        return None
    im = Image.fromarray(np.asarray(base)).convert("RGB")
    draw = ImageDraw.Draw(im)
    r = max(3, round(min(im.size) * _MARKER_FRAC))
    w = max(2, r // 3)
    for e in entries or []:
        if e["view"] != view:
            continue
        labels = e["labels"] or [None] * len(e["points"])   # a removal's point has none
        for (rx, ry), label in zip(e["points"], labels, strict=True):
            x, y = rx * im.width, ry * im.height
            if e.get("remove"):
                for dx in (-r, r):
                    draw.line((x - dx, y - r, x + dx, y + r), fill=_NEGATIVE_RGB, width=w + 1)
                continue
            colour = _POSITIVE_RGB if label == 1 else _NEGATIVE_RGB
            draw.ellipse((x - r, y - r, x + r, y + r), fill=colour if label == 1 else None,
                         outline=(255, 255, 255) if label == 1 else colour, width=w)
    return np.asarray(im)


# --- SAM3 ------------------------------------------------------------------------------

def _sam3_masks(predictor, frames_dir, prompts, start):
    """``{frame: {obj_id: bool mask}}`` on every view, from SAM3 given ``prompts`` (add_prompt
    requests, without the session) and propagated from view ``start``: forward, and backward
    in a session of its own when ``start`` is not the first. (One session's second pass finds
    nothing new: SAM3's "both" left the views before ``start`` without masks, and a backward
    pass first the views after it.)"""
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
        finally:
            predictor.handle_request(request=dict(type="close_session", session_id=sid))
    return prepare_masks_for_visualization(out)


def _segment(predictor, frames_dir, n_frames, shape, names, entries):
    """Instance-id masks (one per view) and the ``classes.json`` index.

    ``names``: open-vocabulary prompts on the first view, each finding every instance it
    matches. ``entries``: the clicks (see "prompts by clicks"). A clicked object whose first
    click lands on an object already found edits it, click by click: SAM3 finds the
    part under each click on every view, which an adding click joins to the object (taking
    only background) and a carving one cuts out of it. (SAM3 would re-segment a found
    object from the clicks alone: one click shrank a statue to the part under it.) Any other
    clicked object with an adding click is one more, from all its clicks. Then every object
    covering a removal click is dropped.
    """
    masks = [np.zeros(shape, np.uint8) for _ in range(n_frames)]
    classes = {}

    def session(prompts, start):
        return _sam3_masks(predictor, frames_dir, prompts, start)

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
        found = session([dict(frame_index=0, text=name)], 0)
        for sam_id in sorted({i for objs in found.values() for i in objs}):
            new_id = add_class(name)
            for f, part in parts(found, sam_id).items():
                masks[f][part] = new_id
    edits, new = [], []   # (object, the found object it edits), and the other objects
    for o in entries or []:
        if o.get("remove") or not o["points"]:
            continue
        if target := at(o["view"], o["points"][0]):
            edits += [(o["view"], point, label, target)
                      for point, label in zip(o["points"], o["labels"], strict=True)]
        elif 1 in o["labels"]:
            new.append(o)
    if new:
        found = session([dict(frame_index=o["view"], points=o["points"], point_labels=o["labels"],
                              obj_id=j, rel_coordinates=True)
                         for j, o in enumerate(new, start=1)], min(o["view"] for o in new))
        for j, o in enumerate(new, start=1):
            new_id = add_class(o["name"])
            for f, part in parts(found, j).items():
                masks[f][part] = new_id
    if edits:   # the part under each click: its own object, from that one click
        found = session([dict(frame_index=view, points=[point], point_labels=[1], obj_id=k,
                              rel_coordinates=True)
                         for k, (view, point, _, _) in enumerate(edits, start=1)],
                        min(view for view, *_ in edits))
        for k, (_, _, label, target) in enumerate(edits, start=1):
            for f, part in parts(found, k).items():
                if label:
                    masks[f][part & ((masks[f] == 0) | (masks[f] == target))] = target
                else:
                    masks[f][part & (masks[f] == target)] = 0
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
                conn.send(("ok", _segment(predictor, *args)))
            except Exception as exc:
                conn.send(("error", f"{type(exc).__name__}: {exc}"))


class Segmenter:
    """SAM3's video predictor over a folder of views, in a child process started on first use.

    ``release`` ends that process: the only way to get all of SAM3's GPU memory back, since
    its ``shutdown()`` leaves ~1.2 GB behind per load, which a demo session would pile up.
    """

    def __init__(self):
        self.proc = self.conn = None

    def segment(self, frames_dir, n_frames, shape, names=None, entries=None):
        if self.proc is None:
            ctx = multiprocessing.get_context("spawn")
            self.conn, child = ctx.Pipe()
            self.proc = ctx.Process(target=_sam3_worker, args=(child,), daemon=True)
            self.proc.start()
            child.close()   # else a dead worker's end stays open here and recv() never returns
        try:
            self.conn.send((frames_dir, n_frames, shape, names, entries))
            status, out = self.conn.recv()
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


# Seconds: a few per view, after ZeroGPU has placed the process's models on the GPU (the
# first call after a start takes over a minute).
@gpu(lambda frames_dir, n_frames, *_: 120 + 4 * n_frames)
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

    def segment(self, frames_dir, n_frames, shape, names=None, entries=None):
        try:
            return _segment_on_gpu(frames_dir, n_frames, shape, names, entries)
        except Exception as exc:   # noqa: BLE001 — said in the app, as the worker's are
            raise gr.Error(f"SAM3 failed: {type(exc).__name__}: {exc}") from exc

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


def _scene_pairs(mode: str, scene_dir: Path):
    """``([(rgb, mask), …], classes_json)`` of a staged scene (bundled or uploaded)."""
    scene_dir = Path(scene_dir)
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


def describe(mode: str, scene_dir):
    """``(gallery, summary)`` for a staged scene: its views outlined by their masks."""
    if not scene_dir:
        return [], ""
    scene = Path(scene_dir).name
    pairs, index_path = _scene_pairs(mode, scene_dir)
    if not pairs:
        return [], f"❌ `{scene}` has no input images."
    if missing := [m for _, m in pairs if not m.is_file()]:
        return [], f"❌ `{scene}` has no mask for {missing[0].name}."
    gallery, ids = [], set()
    for rgb, mask in pairs:
        overlay, view_ids = _preview(rgb, mask)
        gallery.append(overlay)
        ids |= view_ids
    if not ids:
        return gallery, f"❌ `{scene}` has empty masks: nothing to reconstruct."
    names = json.loads(index_path.read_text()) if index_path.is_file() else {}
    listed = ", ".join(f"{i}:{names[str(i)]['class']}" if str(i) in names else str(i)
                       for i in sorted(ids))
    return gallery, (f"✅ `{scene}` — {_count(len(pairs), _view_noun(mode))}, "
                     f"{_count(len(ids), 'object')} [{listed}].")


# --- the app -----------------------------------------------------------------------------

#: The status of a request waiting for other GPU work to end.
_WAITING = "⏳ Waiting for the GPU (a run or another segmentation is using it)…"
#: A session hash as Gradio makes them (it comes from the browser: checked before it names a
#: folder).
_SESSION = re.compile(r"[A-Za-z0-9_-]{1,64}")
#: Gradio's copies of uploaded and served files older than this are deleted, and so is a
#: session folder untouched this long (both checked four times as often).
CACHE_SECONDS = 3600
#: A session's folder is deleted again this long after it ended, after its run has stopped.
FORGET_AGAIN_SECONDS = 30
#: On ZeroGPU, a live run that asks for more GPU time than this is announced as a long one.
LONG_RUN_SECONDS = 360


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
               show_intermediate: bool = True) -> gr.Blocks:
    """``dev`` adds the step table, the log and the run's files (and toggles to hide them);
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
    # each mode panel's replay in progress, so Stop reaches only the visitor's own.
    running: dict = {}
    replaying: dict = {}
    thumb_root = work_dir / "thumbs"   # the bundled scenes' (each session's are its own)
    replay_root = work_dir / "replays"   # demo/record_examples.py writes them
    session_root = work_dir / "sessions"
    shutil.rmtree(session_root, ignore_errors=True)   # what a previous process left behind

    def sweep():
        """Delete every session folder untouched for ``CACHE_SECONDS`` that runs nothing: one
        whose tab closed without the app hearing of it would otherwise stay until a restart."""
        while True:
            time.sleep(CACHE_SECONDS / 4)
            # Snapshots: the request threads change both dicts meanwhile.
            busy = set(list(running)) | {session for session, _ in list(replaying)}
            for folder in session_root.glob("*"):
                try:   # forget() may be deleting the same folder
                    touched = max((f.stat().st_mtime for f in folder.rglob("*")),
                                  default=folder.stat().st_mtime)
                except OSError:
                    continue
                if folder.name not in busy and time.time() - touched > CACHE_SECONDS:
                    shutil.rmtree(folder, ignore_errors=True)

    threading.Thread(target=sweep, daemon=True).start()

    def session_dir(session) -> Path:
        """The folder of one visitor's session: their uploads, masks and runs. The session
        hash comes from the browser, so it is checked before it names a folder."""
        if not session or not _SESSION.fullmatch(session):
            raise gr.Error("This page has no session: reload it.")
        return session_root / session

    def scenes(mode):
        """The bundled scenes, as scene-dir paths (a session adds its uploads to its own list)."""
        d = DATA / mode
        return [str(p) for p in sorted(d.iterdir()) if p.is_dir()] if d.is_dir() else []

    def scene_cards(mode, names):
        cards = []
        for scene_dir in names:
            pairs, _ = _scene_pairs(mode, scene_dir)
            if not pairs:
                continue
            rgb = pairs[0][0]
            # An upload's thumbnail stays in its session (<session>/data/<mode>/<scene>).
            bundled = Path(scene_dir).parent == DATA / mode
            root = thumb_root if bundled else Path(scene_dir).parents[2] / "thumbs"
            thumb = root / mode / f"{Path(scene_dir).name}.png"
            if not thumb.is_file() or thumb.stat().st_mtime < rgb.stat().st_mtime:
                thumb.parent.mkdir(parents=True, exist_ok=True)
                _fit(Image.open(rgb).convert("RGB"), max_side=_THUMB_MAX).save(thumb)
            cards.append({"dir": scene_dir, "name": Path(scene_dir).name, "thumb": str(thumb),
                          "views": len(pairs)})
        return cards

    # The GPU's work takes turns: live runs (``run_slots``: as many at once as the runner
    # can, several on ZeroGPU, where each gets a GPU of its own) and SAM3 segmentations
    # (``seg_lock``), which share the one turn where the GPU has no room for both (below
    # ROOMY_GPU_GIB). Everything else (replays, picking a scene, clicks) never waits.
    run_slots = threading.BoundedSemaphore(runner.concurrency)
    seg_lock = threading.Lock() if roomy else run_slots
    live_latest: dict = {}   # session -> its newest live preview request (``live_masks``)

    def wait_for_gpu(lock, session, waiting):
        """Take ``lock`` (the caller releases it), yielding ``waiting`` (the outputs that
        say so) each second meanwhile: each yield also lets Gradio drop the request of a page
        that has gone. With a ``session``, its Stop ends the wait: False, without the lock."""
        stop = threading.Event()
        if session:
            running[session] = stop.set
        try:
            while not lock.acquire(timeout=1):
                if stop.is_set():
                    return False
                yield waiting
            return True
        finally:
            if session and running.get(session) == stop.set:
                running.pop(session)

    def prepare(mode, uploads, session, classes, entries, scene_list):
        """Segment an upload with SAM3 and add it to this session's scenes, selected; the last
        output says whether it was added."""
        files = sorted(_upload_list(uploads), key=lambda p: _natural_key(Path(p).name))
        if not files:
            raise gr.Error("Upload the image first." if mode == "image"
                           else f"Upload the {_view_noun(mode)}s first.")
        if videos := [f for f in files if _is_video(f)]:
            if mode != "dynamic" or len(files) > 1:
                raise gr.Error("Upload one video, or images only.")
            views = load_clip(videos[0], method.CLIP_FRAMES)
        else:
            views = [load_view(f) for f in files]
        if mode != "image" and len(views) < 2:
            raise gr.Error(f"{modes[mode]} needs at least two {_view_noun(mode)}s.")
        if len({v.shape for v in views}) > 1:
            raise gr.Error("All views must have the same size.")
        names = _names(classes)
        if not names and not _clicked(entries):
            raise gr.Error("Name the objects (e.g. 'mug, plush toy'), or click them with Adds.")
        scene = time.strftime("upload_%Y%m%d_%H%M%S")
        frames_dir = session_dir(session) / "sam3" / scene
        frames_dir.mkdir(parents=True, exist_ok=True)
        for i, view in enumerate(views):
            Image.fromarray(view).save(frames_dir / f"{i:05d}.png")
        live_latest.pop(session, None)   # this visitor's pending previews give way
        yield from wait_for_gpu(seg_lock, None, (*[gr.skip()] * 3, _WAITING, False))
        try:
            yield gr.skip(), gr.skip(), gr.skip(), "⏳ Segmenting with SAM3…", False
            masks, index = segmenter.segment(str(frames_dir), len(views), views[0].shape[:2],
                                             names, entries)
        except gr.Error as exc:   # said in the caption too, which still reads "Segmenting…"
            yield gr.skip(), gr.skip(), gr.skip(), f"❌ {exc.message}", False
            return
        finally:
            seg_lock.release()
        if not index:
            yield gr.skip(), gr.skip(), gr.skip(), "❌ SAM3 found nothing to segment.", False
            return
        scene_dir = str(stage(session_dir(session) / "data", mode, scene, views, masks, index))
        yield scene_dir, scene_list + [scene_dir], *describe(mode, scene_dir), True

    def live_masks(mode, frames, session, view, classes, entries):
        """``(prompt view, every view, overlays, status)``: SAM3's masks for the prompt as it
        stands (names and clicks), on every view at preview size, as "Add to scenes" will
        find them; the prompt view with its clicks; the overlays kept, so switching views
        shows them without SAM3; and a line saying what was found (or why nothing shows).
        Only a visitor's newest request runs: it waits for SAM3 as long as needed (saying so
        after a few seconds: a run holds the GPU), an older one drops out when a newer one
        comes."""
        if not frames:
            yield gr.skip(), gr.skip(), gr.skip(), ""
            return
        names = _names(classes)
        if len({np.shape(f) for f in frames}) > 1:
            yield (_pt_draw(frames[view], entries, view), frames, frames,
                   f"❌ The {_view_noun(mode)}s differ in size: SAM3 needs them equal.")
            return
        if not names and not _clicked(entries):
            yield (_pt_draw(frames[view], entries, view), frames, frames,
                   "Name the objects, or click them, to see SAM3's masks here.")
            return
        live_latest[session] = token = object()
        first = getattr(segmenter, "proc", True) is None   # SAM3 not started yet (worker app)
        yield gr.skip(), gr.skip(), gr.skip(), ("⏳ Loading SAM3 (the first time, ~20 s)…"
                                                if first else "⏳ Updating…")
        waited = 0
        while not seg_lock.acquire(timeout=1):   # each second: a newer request, or a page gone
            if live_latest.get(session) is not token:
                yield gr.skip(), gr.skip(), gr.skip(), gr.skip()
                return
            waited += 1
            if waited == 10:
                yield (gr.skip(), gr.skip(), gr.skip(),
                       "⏳ Waiting for the GPU (another run is using it)…")
        masks = index = error = None
        try:
            if live_latest.get(session) is not token:   # a newer request follows
                yield gr.skip(), gr.skip(), gr.skip(), gr.skip()
                return
            live_dir = session_dir(session) / "sam3" / "live"
            shutil.rmtree(live_dir, ignore_errors=True)   # a previous upload's views
            live_dir.mkdir(parents=True)
            for i, frame in enumerate(frames):
                Image.fromarray(np.asarray(frame)).save(live_dir / f"{i:05d}.png")
            masks, index = segmenter.segment(str(live_dir), len(frames),
                                             np.shape(frames[0])[:2], names, entries)
        except gr.Error as exc:
            error = exc.message
        finally:
            seg_lock.release()
        found = bool(masks) and any(m.any() for m in masks)
        shown = ([_live_overlay(f, m) for f, m in zip(frames, masks, strict=True)] if found
                 else list(frames))
        note = (f"❌ {error}" if error else _legend(masks, index) if found
                else f"Nothing found for “{html.escape(', '.join(names))}”." if names
                else "Nothing found at the clicks.")
        yield _pt_draw(shown[view], entries, view), shown, shown, note

    def recorded(mode, scene_dir):
        """Whether a bundled example scene has a recording: here, or published (the method's
        ``REPLAYS_URL``, fetched when first played)."""
        if not scene_dir or Path(scene_dir).parent != DATA / mode:
            return False
        scene = Path(scene_dir).name
        return bool(replay_mod.recording(replay_root, mode, scene)
                    or replay_mod.is_published(mode, scene, method.REPLAYS_URL))

    def select_scene(mode, scene_dir):
        return scene_dir, *describe(mode, scene_dir), recorded_box(mode, scene_dir)

    def recorded_box(mode, scene_dir):
        """The "Play recorded runs" box shows only for a scene that has a recording."""
        return gr.update(visible=bool(recorded(mode, scene_dir)))

    def stop_session(session) -> bool:
        """Stop ``session``'s live run and replays (never another's); whether any was going."""
        stops = [running.get(session)] + [p.stop for m in modes
                                          if (p := replaying.get((session, m)))]
        for stop in filter(None, stops):
            stop()   # a live run: the worker's process group, or the in-process run; a replay
        return any(stops)

    def halt(request: gr.Request):
        return "⏹ Stopping…" if stop_session(request.session_hash) else "Nothing is running."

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
        bars]``: a bundled example with a recorded run plays it when ``play`` (the panel's
        "Play recorded runs" box) is ticked and every control is at its default (what it was
        recorded with), without a GPU; anything else runs live. ``intermediate``: the 3D
        view also shows the blocks' previews as they come. ``controls``: the option boxes,
        then the choice menus."""
        if not scene_dir:
            raise gr.Error("Select or add a scene first.")
        options = method.options(mode)
        ticked, picked = controls[:len(options)], controls[len(options):]
        menus = [names for _, _, names in method.choices(mode)]
        default = not any(ticked) and all(pick == next(iter(names))
                                          for pick, names in zip(picked, menus, strict=True))
        if play and default and recorded(mode, scene_dir):
            yield from replay(mode, scene_dir, session, intermediate)
            return
        if gpu := gpu_error():
            raise gr.Error(gpu)
        if not (yield from wait_for_gpu(run_slots, session,
                                        (gr.skip(), _WAITING, *[gr.skip()] * 4))):
            yield gr.skip(), "⏹ Stopped", *[gr.skip()] * 4
            return
        try:   # holding the GPU
            scene_dir = Path(scene_dir)
            run_dir = new_run_dir(session, scene_dir)
            if not roomy:
                segmenter.release()
            try:
                overrides, stage = method.run_overrides(
                    mode, scene_dir.parents[1], scene_dir.name,
                    {"auto": auto_low_vram, "on": True, "off": False}[low_vram],
                    [*(arg for on, (_, _, yes, no) in zip(ticked, options, strict=True)
                       for arg in (yes if on else no)),
                     *(arg for pick, names in zip(picked, menus, strict=True)
                       for arg in names[pick]),
                     *method.RUN_ARGS, *runner.warm, f"output.output_dir={run_dir}",
                     # no previews to show: none written either (they cost run time)
                     *([] if intermediate else ["output.save_previews=false"]),
                     *shlex.split(extra or "")])
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            if in_process:   # a long ZeroGPU run, said before it takes the visitor's GPU time
                seconds = method.gpu_seconds(overrides) + (method.stage_seconds(stage) if stage
                                                           else 0)
                if seconds > LONG_RUN_SECONDS:
                    gr.Warning(f"A long run: up to ~{round(seconds / 60)} min of GPU time. "
                               "ZeroGPU limits each visitor's daily GPU time, so it may refuse "
                               "the run; signing in to Hugging Face gives more.", duration=20)
            # The staging command first (ActionMesh's fit of a dynamic scene), on its own: below
            # ROOMY_GPU_GIB it would not fit beside the warm worker, which the run starts again.
            stage = stage and runner.new_stage(stage)
            job = runner.new_run()   # this run's own Stop and exit status
            if stage and not roomy:
                runner.stop()   # the warm worker, whose models the stage needs the room of

            def source():
                if stage:
                    yield from stage.run()
                    if stage.returncode:
                        return
                yield from job.run(overrides)

            def stop():
                if stage:
                    stage.stop()
                job.stop()

            running[session] = stop
            try:
                yield from stream(run_dir, source(),
                                  lambda: (stage and stage.returncode) or job.returncode,
                                  abandon=stop, intermediate=intermediate)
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
            yield gr.skip(), "⬇ Fetching this example's recorded run…", *[gr.skip()] * 4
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
        playback = replaying[(session, mode)] = replay_mod.Replay(root)
        note = ("▶ A recorded run of this example · untick **Play recorded runs** to "
                "reconstruct it again")
        try:
            yield from stream(new_run_dir(session, scene_dir, "replay_"),
                              playback.run, lambda: playback.returncode, abandon=playback.stop,
                              done_status=note, intermediate=intermediate)
        finally:
            replaying.pop((session, mode), None)

    def stream(run_dir, source, returncode, abandon, done_status=None, intermediate=True):
        """Follow one run in ``run_dir``: ``source``'s raw output (or ``source(run_dir)``'s,
        a replay writing the run dir itself) into ``[log, status, table, files, viewer,
        task bars]``, once a second. ``abandon`` ends the run if the page goes away;
        ``done_status`` replaces the status line once it ended successfully."""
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
            finally:
                chunks.put(None)   # always: without it the page would wait forever

        threading.Thread(target=read, daemon=True).start()
        lines, overwrite, log, ended, t0 = [], False, "", False, time.time()
        tasks = {}   # the running block's reported loops: {task: (n, total, stopped)}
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
                status = gc.status_text(ended, rc, log, time.time() - t0, method.PHASES)
                if done_status and ended and rc == 0:
                    status = done_status
                per_frame = run_dir / "final" / "gaussians" / "world"   # a clip's, one per frame
                if ended and per_frame.is_dir() and not per_frame.with_suffix(".zip").is_file():
                    shutil.make_archive(str(per_frame), "zip", per_frame)
                files = [str(p) for p in (
                    *sorted((run_dir / "final" / "gaussians").glob("world*.ply")),
                    per_frame.with_suffix(".zip"),
                    run_dir / "final" / "poses.json") if p.is_file()]
                yield ("\n".join(lines), status,
                       gc.block_progress(run_dir, log, method.NAME, method.STEPS),
                       gr.update(value=files, visible=bool(files)), viewer,
                       "" if ended else gc.task_bars(tasks))
                viewer = gr.skip()
                if ended:
                    return
        finally:
            if not ended:      # abandoned (the tab closed, or a newer run took over)
                abandon()

    def mode_panel(mode, visible):
        staged = scenes(mode)
        first = staged[0] if staged else None
        init_gallery, init_status = describe(mode, first)
        with gr.Column(visible=visible) as panel:
            selected = gr.State(first)
            scene_list = gr.State(staged)
            with gr.Row():
                with gr.Column(scale=1):
                    gallery = gr.Gallery(
                        label="Selected scene — mask overlay", value=init_gallery,
                        columns=_GRID_COLS, object_fit="contain", allow_preview=False,
                        show_share_button=False, elem_classes=["scene-tiles"])
                    status = gr.Markdown(init_status, elem_classes=["scene-summary"])
                    with gr.Accordion("Add your own", open=not staged) as add_box:
                        if mode == "dynamic":
                            upload = gr.File(
                                label="One video, or the frames of a clip (sorted by filename)",
                                file_count="multiple", file_types=[*_IMAGE_EXTS, *_VIDEO_EXTS],
                                type="filepath")
                        elif mode != "image":
                            upload = gr.File(
                                label="Views of one static scene (sorted by filename)",
                                file_count="multiple", file_types=[*_IMAGE_EXTS], type="filepath")
                        else:
                            upload = gr.Image(label="Image", type="filepath", height=260)
                        classes = gr.Textbox(label="What to reconstruct (comma-separated)",
                                             value="", placeholder="e.g. mug, plush toy",
                                             info="Name the objects, and/or click them below.")
                        canvas = gr.Image(label="SAM3's masks as you prompt: click to edit",
                                          type="numpy", interactive=False, height=_CANVAS_PX,
                                          show_download_button=False, show_share_button=False)
                        live_note = gr.Markdown("", elem_classes=["live-note"])
                        strip = gr.Gallery(
                            label=f"All {_view_noun(mode)}s: click one to prompt on it",
                            visible=mode != "image", columns=_GRID_COLS, height=_GALLERY_PX,
                            object_fit="contain", allow_preview=False, show_share_button=False)
                        pt_note = gr.Markdown(_pt_summary([]))
                        with gr.Row():
                            point_kind = gr.Radio(
                                [("Adds (+)", "add"), ("Carves (−)", "carve"),
                                 ("Removes an object", "remove")],
                                value="add", label="A click", scale=3)
                            obj_name = gr.Textbox(label="Name of a new clicked object",
                                                  value="object", scale=1)
                        with gr.Row():
                            next_btn = gr.Button("Next object", size="sm")
                            undo_btn = gr.Button("Undo", size="sm")
                            clear_btn = gr.Button("Clear clicks", size="sm")
                        pts_state = gr.State([])        # the clicks (see "prompts by clicks")
                        frames_state = gr.State([])     # every view, at preview size
                        shown_state = gr.State([])      # every view with its last masks
                        view_state = gr.State(0)        # the view prompted on (the canvas)
                        prep_btn = gr.Button("Add to scenes", variant="secondary",
                                             interactive=False)   # until an upload is read
                        added = gr.State(False)
                    with gr.Column(elem_classes=["controls-tile"]):
                        options = [gr.Checkbox(label=label, value=False, info=info)
                                   for label, info, *_ in method.options(mode)]
                        choices = [gr.Dropdown(list(names), value=next(iter(names)),
                                               label=label, info=info)
                                   for label, info, names in method.choices(mode)]
                        play_recorded = gr.Checkbox(
                            label="Play recorded runs", value=True,
                            visible=bool(recorded(mode, first)),
                            info="This example has a recorded run: with the default settings, "
                                 "Reconstruct plays it (~15 s, no GPU) instead of running it; "
                                 "untick to run it live.")
                        intermediate = gr.Checkbox(
                            label="Show intermediate results", value=show_intermediate,
                            info="The 3D view follows the steps as they come (voxel grids, "
                                 "object previews, poses); off, it shows the inputs, then the "
                                 "result, and the run skips the previews.")
                        low_vram = gr.Dropdown(
                            [("Auto (from the free GPU memory)", "auto"), ("On", "on"),
                             ("Off", "off")],
                            value="auto", label="Low-VRAM mode",
                            info="Slower, to fit a 24 GB GPU (run_demo.py --low-vram).")
                        extra = gr.Textbox(label="Extra Hydra overrides", value="", visible=dev,
                                           placeholder="key=value …")
                    run_btn, stop_btn = gc.run_stop_buttons("Reconstruct")
                with gr.Column(scale=2):
                    viewer = gr.HTML(gv.viewer_html(None, dev=dev), padding=False)
                    run_status = gr.Markdown("", elem_classes=["run-status"])
                    tasks_view = gr.HTML("", padding=False)
                    with gr.Row(visible=dev):
                        toggle = gr.Checkbox(label="Show run details", value=dev, container=False)
                        viewer_ui = gr.Checkbox(label="Show 3D controls", value=gv.UI_DEFAULT,
                                                container=False)
                        viewer_ui.change(None, inputs=viewer_ui, js=gv.UI_TOGGLE_JS)
                    table = gr.Markdown(visible=dev)
                    files = gr.Files(label="Results", visible=False)
                    log = gr.Textbox(label="Log", lines=20, max_lines=20, autoscroll=True,
                                     visible=dev)
                    toggle.change(lambda show: (gr.update(visible=show), gr.update(visible=show)),
                                  inputs=toggle, outputs=[table, log])
            run_outputs = [log, run_status, table, files, viewer, tasks_view]

            gr.HTML('<div class="section-title">Example scenes '
                    '<span>· click one to select it</span></div>', padding=False)

            @gr.render(inputs=[scene_list, selected])
            def _grid(names, current):
                cards = scene_cards(mode, names)
                for row in range(0, len(cards), _CARD_COLS):
                    with gr.Row():
                        for card in cards[row:row + _CARD_COLS]:
                            picked = ["selected"] if card["dir"] == current else []
                            with gr.Column(scale=1, min_width=120):
                                thumb = gr.Image(value=card["thumb"], height=_CARD_PX,
                                                 interactive=False, show_label=False,
                                                 show_download_button=False,
                                                 show_fullscreen_button=False, sources=[],
                                                 elem_classes=["scene-card", *picked])
                                gr.Markdown(f"**{card['name']}**  \n"
                                            f"{_count(card['views'], _view_noun(mode))}")
                            thumb.select(functools.partial(select_scene, mode, card["dir"]),
                                         outputs=[selected, gallery, status, play_recorded])
                        for _ in range(_CARD_COLS - len(cards[row:row + _CARD_COLS])):
                            gr.Column(scale=1, min_width=120)   # a short last row keeps widths

        live = dict(fn=_with_session(live_masks, mode),
                    inputs=[frames_state, view_state, classes, pts_state],
                    outputs=[canvas, strip, shown_state, live_note])
        classes.input(**live, trigger_mode="always_last")

        def load_canvas(ups):
            frames = _upload_frames(ups)
            return (frames[0] if frames else None, frames, frames, frames, 0, [],
                    _pt_summary([]), gr.update(interactive=bool(frames)))

        upload.change(load_canvas, inputs=upload,
                      outputs=[canvas, strip, frames_state, shown_state, view_state, pts_state,
                               pt_note, prep_btn]).then(**live)

        def redraw(entries, shown, view):
            """The clicks at once, on the last masks (the new ones follow)."""
            base = shown[view] if shown and view < len(shown) else None
            return _pt_draw(base, entries, view), entries, _pt_summary(entries)

        # Every click counts (Gradio would drop one made while the last is pending), and they
        # apply one at a time (two at once would both add to the same list).
        edit = dict(outputs=[canvas, pts_state, pt_note], trigger_mode="multiple",
                    concurrency_limit=1)

        def click(entries, shown, view, kind, name, evt: gr.SelectData):
            if not shown:
                return gr.skip(), gr.skip(), gr.skip()
            h, w = np.shape(shown[view])[:2]
            return redraw(_pt_add(entries, (evt.index[0] / w, evt.index[1] / h), kind, name,
                                  view), shown, view)

        def pick_view(shown, entries, evt: gr.SelectData):
            return evt.index, _pt_draw(shown[evt.index], entries, evt.index)

        canvas.select(click, inputs=[pts_state, shown_state, view_state, point_kind, obj_name],
                      **edit).then(**live)
        strip.select(pick_view, inputs=[shown_state, pts_state], outputs=[view_state, canvas])
        next_btn.click(lambda e, sh, v, n: redraw(_pt_next_object(e, n, v), sh, v),
                       inputs=[pts_state, shown_state, view_state, obj_name], **edit)
        undo_btn.click(lambda e, sh, v: redraw(_pt_undo(e), sh, v),
                       inputs=[pts_state, shown_state, view_state], **edit).then(**live)
        clear_btn.click(lambda sh, v: redraw([], sh, v), inputs=[shown_state, view_state],
                        **edit).then(**live)

        def after_add(ok):
            """Once added: fold the panel and empty it, so the new scene, selected above, is
            what shows."""
            if not ok:
                return (gr.skip(),) * 4
            return gr.update(open=False), None, "", []

        prep_btn.click(_with_session(prepare, mode),
                       inputs=[upload, classes, pts_state, scene_list],
                       outputs=[selected, scene_list, gallery, status, added]).success(
            functools.partial(recorded_box, mode), inputs=selected, outputs=play_recorded).then(
            after_add, inputs=added, outputs=[add_box, upload, classes, pts_state])
        return panel, dict(run=run_btn, stop=stop_btn, handler=_with_session(run, mode),
                           inputs=[selected, play_recorded, intermediate, low_vram, extra,
                                   *options,
                                   *choices],
                           outputs=run_outputs)

    first_mode = next(iter(modes))
    with gr.Blocks(title=method.NAME, theme=gc.theme(), css=_CSS,
                   delete_cache=(CACHE_SECONDS // 4, CACHE_SECONDS)) as demo:
        demo.unload(forget)
        with gc.header(method.TITLE):
            buttons = [gr.Button(label, size="sm",
                                 variant="primary" if mode == first_mode else "secondary")
                       for mode, label in modes.items()]
        if gpu := gpu_error():
            gr.Markdown(f"> ⚠️ **{gpu}**")
        built = [mode_panel(mode, mode == first_mode) for mode in modes]
        panels = [panel for panel, _ in built]

        def switch(target):
            return ([gr.update(visible=m == target) for m in modes]
                    + [gr.update(variant="primary" if m == target else "secondary")
                       for m in modes])

        for mode, button in zip(modes, buttons, strict=True):
            button.click(functools.partial(switch, mode), outputs=panels + buttons, queue=False)
        for _, w in built:
            gc.wire_run(**w, halt=halt, lock=buttons)
        gc.credits(f"{method.NAME} demo {method.VERSION}" if getattr(method, "VERSION", "")
                   else "")
    return demo


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default=str(method.ROOT / "results" / "demo_app"))
    parser.add_argument("--dev", action="store_true",
                        help="also show the step table, the log and the extra-overrides box, "
                             "and offer dynamic scenes (method.DEV_MODES)")
    # Left to Gradio when not given: it reads GRADIO_SERVER_NAME / GRADIO_SERVER_PORT, else
    # 127.0.0.1:7860 — so a container sets its address (0.0.0.0) in its environment.
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--no-intermediate", action="store_true",
                        help="untick 'Show intermediate results' by default: the 3D view "
                             "shows the inputs, then the result")
    parser.add_argument("--in-process", action="store_true",
                        help="run the method in this process, not a worker (ZeroGPU)")
    args = parser.parse_args()
    work_dir = Path(args.work_dir).resolve()
    # No limit: the GPU's work takes turns by itself (``run_slots``, ``seg_lock``).
    build_demo(work_dir, dev=args.dev, in_process=args.in_process,
               show_intermediate=not args.no_intermediate).queue(
        default_concurrency_limit=None).launch(
        server_name=args.host, server_port=args.port, share=args.share,
        allowed_paths=[str(work_dir), str(gv.VIEWER_PAGE.parent), gv.bundle_root()])


if __name__ == "__main__":
    main()
