#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Record the bundled example scenes, for the demo app to replay (``ui/replay.py``).

    python demo/record_examples.py                       # every bundled scene of every mode
    python demo/record_examples.py --mode image --scene <scene>
    python demo/record_examples.py --work-dir DIR --force
    python demo/record_examples.py --trim                # older recordings down to replay.KEEP

Each recording is one run with the recordings' settings (``method.RECORDED_OPTIONS`` ticked,
every menu on its default) on this
machine's GPU, through the app's warm worker, written to ``<work-dir>/replays/`` (the app's
work dir, default ``results/demo_app``). An existing recording is kept unless ``--force``.
A scene that needs staging first (a dynamic one's ActionMesh fit) is staged before, outside
the recording: the fit stays beside the scene, so the run recorded does not repeat it.
"""
import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import method   # the host method's demo/method.py, on the import path
from genia_demo import app
from genia_demo.ui import replay


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default=str(method.ROOT / "results" / "demo_app"))
    modes = {**method.MODES, **method.DEV_MODES}
    parser.add_argument("--mode", choices=sorted(modes), help="default: every mode")
    parser.add_argument("--scene", help="default: every bundled scene of the mode(s)")
    parser.add_argument("--force", action="store_true", help="redo existing recordings")
    parser.add_argument("--trim", action="store_true",
                        help="only drop from every recording what replay.KEEP does not keep")
    args = parser.parse_args()
    replays = Path(args.work_dir).resolve() / "replays"
    if args.trim:
        for root in sorted(p.parent for p in replays.glob("*/*/timeline.json")):
            print(f"{root.relative_to(replays)}: {replay.trim(root) / 1e6:.0f} MB freed")
        return 0
    todo = [(mode, d.name) for mode in ([args.mode] if args.mode else modes)
            for d in sorted((app.DATA / mode).iterdir())
            if d.is_dir() and args.scene in (None, d.name)]
    if not todo:
        parser.error("no such bundled scene")
    roomy, low_vram = app.gpu_policy()
    worker = app.new_runner(roomy)
    failed = 0
    for mode, scene in todo:
        key = app.recording_key(mode, app.DATA / mode / scene)
        root = replay.recording(replays, mode, scene)
        if root and replay.matches(root, key) and not args.force:
            print(f"{mode}/{scene}: recorded already (--force redoes it)")
            continue
        print(f"{mode}/{scene}: recording…", flush=True)
        with tempfile.TemporaryDirectory(dir=replays.parent if replays.parent.is_dir() else None) as tmp:
            run_dir = Path(tmp) / "run"
            overrides, stage = method.run_overrides(
                mode, app.DATA, scene, low_vram,
                [*key["settings"], *method.RUN_ARGS, *worker.warm,
                 f"output.output_dir={run_dir}"])
            if stage:
                if not roomy:
                    worker.stop()   # as the app does: the stage does not fit beside it
                stage = worker.new_stage(stage)
                for chunk in stage.run():
                    print(chunk, end="", flush=True)
                if stage.returncode:
                    failed += 1
                    print(f"{mode}/{scene}: staging failed (exit code {stage.returncode})")
                    continue
            replay.record(worker.run(overrides), run_dir, replays / mode / scene,
                          lambda: worker.returncode, key)
        if worker.returncode:
            failed += 1
            shutil.rmtree(replays / mode / scene)   # a failed run is not worth replaying
            print(f"{mode}/{scene}: the run failed (exit code {worker.returncode})")
            worker.start()
        else:
            print(f"{mode}/{scene}: done", flush=True)
    worker.stop()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
