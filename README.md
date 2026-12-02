# genia-demo

The Gradio demo app shared by [GenIA](https://github.com/facebookresearch/GenIA) and its
follow-up. Pick or upload a scene, mask its objects with SAM3 (by name or by clicks), and
reconstruct it. The app runs the method in a warm worker process (or in its own process on a
ZeroGPU Space), shows its progress in a 3D view, and replays recorded runs of the bundled
examples without a GPU.

The app names no method. Each method's repository includes this one as a submodule at
`submodules/genia-demo` and supplies the method side in its own `demo/` folder.

## How a method uses it

```
<method repo>/
├── demo/
│   ├── app.py              # entry point: puts submodules/genia-demo on the path, runs genia_demo.app
│   ├── record_examples.py  # the same for genia_demo.record_examples
│   ├── method.py           # the method side (below), imported as `method`
│   ├── run_demo.py         # the method's recipe, which method.py calls
│   └── data/<mode>/<scene> # the bundled example scenes
└── submodules/
    ├── genia-demo/         # this repository
    └── 3DView/             # the 3D view's bundle, built by the method's install.sh
```

`demo/app.py` is a few lines:

```python
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "submodules" / "genia-demo"))
from genia_demo.app import main  # noqa: E402

main()
```

The script's own folder (`demo/`) is first on the import path, so `import method` finds the
method's `demo/method.py`. The package is put on the path from the method's own submodule rather
than installed, so each method runs the commit it pins, even when several methods share a
Python environment. The warm worker is a child process: it gets `demo/`'s path as an argument
and imports `method` from there.

## The method side (`demo/method.py`)

| Name | What the app does with it |
|------|---------------------------|
| `ROOT` | The method's repository root: `ROOT/demo/data` holds the example scenes, `ROOT/submodules/3DView/demo/dist` the 3D view's bundle (or `DEMO_VIEWER_DIST`), `ROOT/results/demo_app` the default work dir; runs start in it |
| `NAME`, `TITLE` | Page title and header |
| `MODES`, `DEV_MODES` | Settings offered, `{mode: header label}` (`DEV_MODES` only with `--dev`). Mode names are `image`, `multiview`, `dynamic`: the app's upload widgets depend on them |
| `CLIP_FRAMES` | Frames a `dynamic` upload's video is sampled to |
| `options(mode)`, `choices(mode)` | Checkboxes `(label, info, args if ticked, args if not)` and menus `(label, info, {choice: args})` |
| `RUN_ARGS` | Overrides added to every run |
| `ENV` | The worker's environment additions |
| `ENTRY` | What the worker runs, as `python <ENTRY> <overrides>` (`-m <package>` or a script) |
| `REPLAYS_URL` | Where recordings of the examples are fetched from, or empty |
| `LOW_VRAM_BELOW_GIB` | Below this much free GPU memory, Auto low-VRAM is on |
| `run_overrides(mode, data_root, scene, low_vram, args)` | `(overrides, stage)`: one run's overrides, and a command to run first (or `None`) |
| `worker_overrides(roomy)` | Overrides added to every run of the warm worker |
| `warmup(overrides)` (optional) | Loads models in the worker before the first click |
| `run_in_process(overrides, stop_file)` | One run in this process (ZeroGPU); returns its exit status, `-SIGTERM` once `stop_file` appears |
| `gpu_seconds(overrides)`, `stage_seconds(cmd)` | GPU time a ZeroGPU call asks for (`stage_seconds` only when a stage exists) |
| `STEPS`, `PHASES` | The step table's `(block, config section)` and the startup status lines |

What the app reads from a run's output folder is listed in `genia_demo/ui/replay.py`
(`KEEP`). It also reads `live_poses.json` and `@@progress` lines on the run's output
(`genia_demo/ui/common.py`), and Stop for an in-process run is the stop file.

## Working on it

Edit it in a method's checkout (`methods/genia/submodules/genia-demo`). The change is live in
that method's `demo/app.py` right away. Commit and push it here, then commit the method's
bumped gitlink. A method that should get the change too needs the same bump.

`git submodule update` checks out the pinned commit with a detached HEAD. Before editing,
`git -C submodules/genia-demo switch main`.

## License

CC BY-NC 4.0 (LICENSE), like GenIA.
