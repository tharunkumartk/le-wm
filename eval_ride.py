"""Run PushT planning evaluation on a checkpoint trained by train_ride.py.

Mirrors eval.py but takes the run dir + checkpoint name directly via CLI flags
so we don't need to mess with hydra configs.
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms

import stable_pretraining as spt
import stable_worldmodel as swm


def img_transform(img_size):
    return transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(**spt.data.dataset_stats.ImageNet),
        transforms.Resize(size=img_size),
    ])


def get_episode_lengths(dataset, episodes):
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    eps = dataset.get_col_data(col_name)
    steps = dataset.get_col_data("step_idx")
    out = []
    for ep in episodes:
        out.append(np.max(steps[eps == ep]) + 1)
    return np.array(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_path", type=str, required=True,
                   help="Absolute path to *_object.ckpt file")
    p.add_argument("--num_eval", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--action_block", type=int, default=5)
    p.add_argument("--receding_horizon", type=int, default=5)
    p.add_argument("--num_samples", type=int, default=300)
    p.add_argument("--n_steps", type=int, default=30)
    p.add_argument("--topk", type=int, default=30)
    p.add_argument("--var_scale", type=float, default=1.0)
    p.add_argument("--eval_budget", type=int, default=50)
    p.add_argument("--goal_offset_steps", type=int, default=25)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--dataset_name", type=str, default="pusht_expert_train")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out_path", type=str, default=None)
    args = p.parse_args()

    print(f"[load] {args.ckpt_path}")
    model = torch.load(args.ckpt_path, weights_only=False, map_location=args.device)
    model = model.to(args.device).eval()
    model.requires_grad_(False)
    if not hasattr(model, "interpolate_pos_encoding"):
        model.interpolate_pos_encoding = True
    else:
        model.interpolate_pos_encoding = True

    cache_dir = Path(swm.data.utils.get_cache_dir())
    dataset = swm.data.HDF5Dataset(
        args.dataset_name,
        keys_to_cache=["action", "proprio", "state"],
        cache_dir=cache_dir,
    )
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_indices = np.unique(dataset.get_col_data(col_name))

    process = {}
    for col in ["action", "proprio", "state"]:
        proc = preprocessing.StandardScaler()
        col_data = dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        proc.fit(col_data)
        process[col] = proc
        if col != "action":
            process[f"goal_{col}"] = proc

    transform = {
        "pixels": img_transform(args.img_size),
        "goal": img_transform(args.img_size),
    }

    cfg = swm.PlanConfig(
        horizon=args.horizon,
        receding_horizon=args.receding_horizon,
        history_len=1,
        action_block=args.action_block,
        warm_start=True,
    )
    solver = swm.solver.CEMSolver(
        model=model, batch_size=1, num_samples=args.num_samples,
        n_steps=args.n_steps, topk=args.topk, var_scale=args.var_scale,
        device=args.device, seed=args.seed,
    )
    policy = swm.policy.WorldModelPolicy(
        solver=solver, config=cfg, process=process, transform=transform,
    )

    world = swm.World(
        env_name="swm/PushT-v1",
        num_envs=args.num_eval,
        image_shape=(args.img_size, args.img_size),
        max_episode_steps=2 * args.eval_budget,
        history_size=1,
        frame_skip=1,
        verbose=0,
        seed=args.seed,
    )
    world.set_policy(policy)

    ep_len = get_episode_lengths(dataset, ep_indices)
    max_start = ep_len - args.goal_offset_steps - 1
    max_start_dict = {ep: m for ep, m in zip(ep_indices, max_start)}
    rows = dataset.get_col_data(col_name)
    max_start_per_row = np.array([max_start_dict[e] for e in rows])
    valid = dataset.get_col_data("step_idx") <= max_start_per_row
    valid_idx = np.nonzero(valid)[0]
    g = np.random.default_rng(args.seed)
    chosen = g.choice(len(valid_idx) - 1, size=args.num_eval, replace=False)
    chosen = np.sort(valid_idx[chosen])
    rd = dataset.get_row_data(chosen)
    eval_eps = rd[col_name].tolist()
    eval_starts = rd["step_idx"].tolist()

    t0 = time.time()
    metrics = world.evaluate_from_dataset(
        dataset,
        start_steps=eval_starts,
        goal_offset_steps=args.goal_offset_steps,
        eval_budget=args.eval_budget,
        episodes_idx=eval_eps,
        callables=[
            {"method": "_set_state", "args": {"state": {"value": "state"}}},
            {"method": "_set_goal_state",
             "args": {"goal_state": {"value": "goal_state"}}},
        ],
        video_path=Path(args.ckpt_path).parent,
    )
    dt = time.time() - t0
    print(f"[eval] {metrics} (took {dt:.1f}s)")

    # cast metrics to JSON-serializable types
    def _to_jsonable(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (np.bool_, np.integer, np.floating)):
            return v.item()
        if isinstance(v, (list, tuple)):
            return [_to_jsonable(x) for x in v]
        if isinstance(v, dict):
            return {k: _to_jsonable(x) for k, x in v.items()}
        return v
    out = {"ckpt_path": args.ckpt_path, "metrics": _to_jsonable(metrics),
           "wall_s": dt, "num_eval": args.num_eval, "n_steps": args.n_steps,
           "horizon": args.horizon, "num_samples": args.num_samples}
    if args.out_path:
        with open(args.out_path, "a") as f:
            f.write(json.dumps(out) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
