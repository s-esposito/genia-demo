# genia-demo

The Gradio demo app of [GenIA](https://github.com/facebookresearch/GenIA) and its follow-up
methods. Pick a bundled scene or upload your own, mask its objects with
[SAM3](https://github.com/facebookresearch/sam3) by naming them or clicking them, and
reconstruct them. The app:

- runs the method in a warm worker process, which keeps its models loaded between runs, or in
  its own process on a Hugging Face ZeroGPU Space;
- shows a run's progress in a 3D view ([3DView](https://github.com/s-esposito/3DView)):
  the input cameras and depth first, then the method's intermediate results, then the
  reconstruction;
- replays recorded runs of the bundled examples in about 15 seconds, without a GPU;
- keeps each visitor's uploads and runs in a session folder of their own, deleted when the
  session ends;
- reads only JPEG, PNG, WebP and AVIF images (Pillow's other decoders are switched off in its
  process, for Gradio's decoding of an upload too);
- is light or dark as the browser is, and on a Space as the Hugging Face site is (Gradio's
  `?__theme=`), with the 3D view following it: 3DView's light and dark themes.

The app names no method. A method's repository includes it as a submodule and supplies its
own side in its `demo/` folder.

## Requirements

The method's environment provides these; this repository installs nothing:

- Python 3.11 or later, `gradio` 5.49, `numpy`, `pillow`;
- `sam3` importable, for masking uploads;
- the 3DView bundle, built in the method's `submodules/3DView`;
- a CUDA GPU for live runs. Replays and the interface run without one.

## Using it from a method

```
<method repository>/
├── demo/
│   ├── app.py              # entry point (below)
│   ├── record_examples.py  # the same, for genia_demo.record_examples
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

if __name__ == "__main__":
    main()
```

Python puts the script's own folder (`demo/`) first on the import path, so `import method`
finds the method's `demo/method.py`. The package goes on the path from the method's own
submodule rather than being installed, so each method runs the commit it pins, even when
several methods share one Python environment. The warm worker is a child process: it gets
`demo/`'s path as an argument and imports `method` from there.

`python demo/app.py --help` lists the app's options (`--dev`, `--share`, `--in-process`,
`--work-dir`, ...).

### The method side (`demo/method.py`)

| Name | What the app does with it |
|------|---------------------------|
| `ROOT` | The method's repository root. Example scenes are read from `ROOT/demo/data` (or `EXAMPLES`), the 3D view's bundle from `ROOT/submodules/3DView/demo/dist` (or `DEMO_VIEWER_DIST`). The default work dir is `ROOT/results/demo_app`. Runs start in `ROOT` |
| `NAME`, `TITLE` | Page title and header |
| `BRAND`, `BRAND_CSS` | Optional. `TITLE`'s leading word(s) the header styles as a logo (`span.title-brand`), and that style (which may also restyle the run button, `button.run-btn`) |
| `VERSION` | Optional. Shown in the footer as `<NAME> demo <VERSION>`, to tell which version a host runs |
| `LINKS` | Optional. Header links, `(label, url)` pairs |
| `MODES`, `DEV_MODES` | Settings offered, `{mode: header label}` (`DEV_MODES` only with `--dev`). Mode names are `image`, `multiview` and `dynamic`: the upload widgets depend on them |
| `DEV_SOURCES` | Optional. `{mode: {label: folder}}`: more folders of scenes, picked at the end of the gallery's title line with `--dev`, laid out as `source_files` says. The `image` mode shows a scene's first view. A run of one adds `--source <label>` to `run_overrides`' `args` |
| `source_files(label, scene)` | With `DEV_SOURCES`: `([(rgb, mask), …], classes_json)` of a scene, the mask being the RGB's path where it is its alpha; `([], None)` for a folder that is no scene |
| `offered(menu, name, source)` | Optional. Whether a menu's choice is listed for a scene of `source` (`None`: an example or upload), e.g. a dataset's ground truth |
| `unavailable(menu, name)` | Optional. Whether a menu's choice cannot run on this machine (e.g. a model that is not installed): listed grayed out as "(not installed)", never the default, and refused by a run |
| `CLIP_FRAMES` | Frames an uploaded video is sampled to, in `dynamic` |
| `CLIP_FRAME_RANGE` | Optional. `(fewest, most)` frames a clip uploaded as images may have; the upload box's note says so |
| `options(mode)` | Checkboxes: `(label, info, args if ticked, args if not)` |
| `choices(mode)` | Menus: `(label, info, {choice: args})`, the first choice the default |
| `RUN_ARGS` | Overrides added to every run |
| `ENV` | Environment added for the worker |
| `ENTRY` | What the worker runs, as `python <ENTRY> <overrides>` (`-m <package>` or a script) |
| `REPLAYS_URL` | Where recordings of the examples are fetched from, or empty |
| `RECORDINGS` | Optional. `False`: every run is live, and the page offers no "Play recorded runs" (a method with no recorded examples yet) |
| `SHOW_INTERMEDIATE` | Optional. `True`: "Show intermediate results" starts ticked (as `--intermediate` does for one launch) |
| `RECORDED_OPTIONS` | Optional. Labels of the `options(mode)` the examples are recorded with ticked |
| `DEFAULT_ON`, `ADVANCED_OPTIONS` | Optional. Labels of the `options(mode)` that start ticked, and of those (and of the `choices` menus) shown under "Advanced" |
| `MENUS_FIRST` | Optional. `True`: the `choices` menus come before the `options` boxes in the settings |
| `VIEWER_CONTROLS` | Optional. `True`: the 3D view shows 3DView's whole UI (every panel and control, as 3DView on its own) from the start, not the app's reduced one; its theme buttons stay hidden either way (it follows the page) |
| `THEME_BUTTON` | Optional. `True`: a theme button in the header, cycling light, dark and extra dark (dark on black, the 3D view's background black), switching the page and the 3D view with it, and kept in the URL (`?__theme=`, `?extra_dark=1`) |
| `shown(mode, args)` | Optional. The labels of the `options` and `choices` shown when the menus' picks add `args` (e.g. a method menu showing that method's settings), and "Show intermediate results" where the picked method writes previews; updated as a menu changes, and a hidden setting adds nothing to the run. Without it, all are shown |
| `LOW_VRAM_BELOW_GIB` | Below this much free GPU memory, Auto low-VRAM is on (the Low-VRAM menu, which can override it, is shown only with `--dev`) |
| `long_run_tip(overrides)` or `LONG_RUN_TIP` | Optional. What would make a run the app expects to be long shorter, said in its note ("" for none) |
| `LOCAL_DEMO_URL` | Optional. Where to run the demo on one's own GPU, offered in a long run's note |
| `run_overrides(mode, data_root, scene, low_vram, args)` | `(overrides, stage)`: one run's overrides, and a command to run before it (or `None`) |
| `EXAMPLES` | Optional. The example scenes' folder, in place of `ROOT/demo/data` |
| `run_command(overrides)` | Optional. `(argv, env)` to run this run as a command of its own (a method in another environment), in its own process instead of the warm worker, which it stops first; `None` for the worker |
| `worker_key(overrides)` | Optional. Which warm worker serves a run: a run with another key than the last stops the worker and starts a fresh one (one method per process) |
| `worker_overrides(roomy)` | Overrides added to every run of the warm worker |
| `warmup(overrides)` | Optional. Loads models in the worker before the first click |
| `run_in_process(overrides, stop_file)` | One run in this process (ZeroGPU). Returns its exit status, `-SIGTERM` once `stop_file` appears |
| `gpu_seconds(overrides)` | GPU time a run asks ZeroGPU for |
| `stage_seconds(cmd)` | The same for a stage. Needed only when `run_overrides` returns stages |
| `stage_in_process(cmd, stop_file)` | Optional. A stage run in this process (ZeroGPU) |
| `STEPS` | The steps' `(block, config section)` pairs, in run order, or a function of the run's config (a dict) giving its enabled blocks in order (a host whose runs differ in their blocks) |
| `STEP_LABELS` | Optional. What the status line calls each step, `{block: text}` |
| `SHOWN_TASKS` | Optional. Parts of `@@progress` loop names a step's status line names while they run, with how far they are |
| `PHASES` | `(line the run prints, status shown)` pairs for its startup |

### What the app reads from a run

- `KEEP` in `genia_demo/ui/replay.py` lists the files the app reads from a run's output
  folder: the steps' config, the 3D view's sources and the downloads.
- `live_poses.json`, rewritten while the run places its objects, moves the previews in the
  3D view.
- `preprocessing/colmap/object_bounds.json` (`{"min": [x, y, z], "max": [x, y, z]}`, the
  objects' extent in the COLMAP model's frame), when the method writes it, is where the 3D
  view opens (and "Fit view" returns): the objects alone, not the whole depth cloud.
- `@@progress` lines in the run's output become progress bars (`genia_demo/ui/common.py`).
- An in-process run stops when its stop file appears.

### Error reports (optional)

A failed run can offer a "Send this error to the authors" button, which emails the run's log
and settings (never the visitor's images), when the host's environment (a Space's secrets)
names a mail server: `DEMO_REPORT_SMTP` (`host:port`; 465 is TLS from the start, otherwise
STARTTLS), `DEMO_REPORT_USER`, `DEMO_REPORT_PASSWORD`, `DEMO_REPORT_TO` and optionally
`DEMO_REPORT_FROM` (`genia_demo/ui/report.py`). Without them there is no button. At most 5
reports a session and 100 a day are sent.

## Working on it

Edit it in a method's checkout, at `submodules/genia-demo`. `git submodule update` leaves
it on a detached HEAD, so run `git -C submodules/genia-demo switch main` first. A change is
live in that method's `demo/app.py` straight away. Commit and push it here, then commit the
method's bumped submodule. Every other method that should get the change needs the same
bump.

## License

CC BY-NC 4.0 (`LICENSE`), like GenIA.
