#!/usr/bin/env python
"""Browse every simulation environment in sim/envs in the MuJoCo viewer (or render them to PNGs).

Each scene opens at its keyframe 'init' with both arms holding that pose (position targets = keyframe ctrl)
while physics runs, so you can see the props settle. Keys in the viewer:

    N / B      next / previous environment
    R          reset to keyframe 'init'
    S          sample a new initial state from a randomised variant (cycles through the scene's variants)
    Space      pause / resume physics (MuJoCo viewer default)

    python sim/scripts/visualize_envs.py                       # all environments, one after another
    python sim/scripts/visualize_envs.py --list
    python sim/scripts/visualize_envs.py --env roboeval/lift_pot
    python sim/scripts/visualize_envs.py --snapshot /tmp/envs  # headless: one PNG per environment
"""

import argparse
import json
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

SIM = Path(__file__).resolve().parents[1]
ENVS = SIM / "envs"


def find_envs():
    return [f"{xml.parent.name}/{xml.stem}" for xml in sorted(ENVS.glob("*/*.xml"))]


def variants_of(env: str) -> list:
    """(variant name, npz path) of every randomised variant whose initial states belong to this scene."""
    suite, scene = env.split("/")
    index_path = ENVS / suite / "index.json"
    if not index_path.exists():
        return []
    out = []
    for task in json.loads(index_path.read_text()).values():
        for name, v in task.get("variants", {}).items():
            if v["scene"] == scene and v.get("file"):
                out.append((name, ENVS / suite / v["file"]))
    return out


def load(env: str):
    model = mujoco.MjModel.from_xml_path(str(ENVS / f"{env}.xml"))
    data = mujoco.MjData(model)
    reset(model, data)
    return model, data


def reset(model, data):
    mujoco.mj_resetDataKeyframe(model, data, model.key("init").id)
    mujoco.mj_forward(model, data)


def apply_sample(model, data, npz: Path, rng) -> int:
    reset(model, data)
    states = np.load(npz)
    i = int(rng.integers(len(states[states.files[0]])))
    for name in states.files:
        if "#" in name:
            continue
        j = model.joint(name)
        q = states[name][i]
        data.qpos[model.jnt_qposadr[j.id]:model.jnt_qposadr[j.id] + len(q)] = q
    mujoco.mj_forward(model, data)
    return i


def snapshot(envs, out_dir: Path, width: int, height: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as imageio  # noqa: PLC0415 - only needed for snapshots
    for env in envs:
        model, data = load(env)
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, height)
        with mujoco.Renderer(model, height, width) as r:
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [0.45, 0.0, 0.75]
            cam.distance, cam.azimuth, cam.elevation = 2.2, 200.0, -30.0
            r.update_scene(data, cam)
            path = out_dir / f"{env.replace('/', '__')}.png"
            imageio.imwrite(path, r.render())
        print(f"{env} -> {path}")


def browse(envs, start: int):
    i = start
    rng = np.random.default_rng()
    while 0 <= i < len(envs):
        env = envs[i]
        model, data = load(env)
        variants = variants_of(env)
        state = {"next": None, "variant": 0}

        def on_key(key, model=model, data=data, variants=variants, state=state):
            k = chr(key) if 32 <= key < 127 else ""
            if k in ("N", "B"):
                state["next"] = 1 if k == "N" else -1
            elif k == "R":
                reset(model, data)
            elif k == "S" and variants:
                name, npz = variants[state["variant"] % len(variants)]
                s = apply_sample(model, data, npz, rng)
                print(f"  {name}: sample {s}")
                state["variant"] += 1

        print(f"[{i + 1}/{len(envs)}] {env}" + (f"  variants: {[v for v, _ in variants]}" if variants else ""))
        with mujoco.viewer.launch_passive(model, data, key_callback=on_key,
                                          show_left_ui=False, show_right_ui=False) as viewer:
            with viewer.lock():
                viewer.opt.sitegroup[:] = 0                 # hide sites (region / target markers)
            while viewer.is_running() and state["next"] is None:
                t0 = time.time()
                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(max(0.0, model.opt.timestep - (time.time() - t0)))
        if state["next"] is None:
            return
        i = (i + state["next"]) % len(envs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", help="start at this environment, e.g. roboeval/lift_pot")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--snapshot", type=Path, help="render every environment to PNGs in this directory and exit")
    ap.add_argument("--size", type=int, nargs=2, default=(960, 720), metavar=("W", "H"))
    args = ap.parse_args()
    envs = find_envs()
    if args.list:
        for env in envs:
            print(env, " ".join(v for v, _ in variants_of(env)))
        return
    if args.snapshot:
        snapshot([args.env] if args.env else envs, args.snapshot, *args.size)
        return
    browse(envs, envs.index(args.env) if args.env else 0)


if __name__ == "__main__":
    main()
