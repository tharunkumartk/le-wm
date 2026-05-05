"""Online LeWorldModel training on PushT.

Loop:
  1. Random-action warmup → seed replay buffer with diverse data so SIGReg has
     statistical mass.
  2. Iterate:
       a. Collect K env steps with current model (CEM-MPC) into replay buffer.
       b. Run G gradient steps, sampling sequences from the buffer.
       c. Periodically eval planning success and dump checkpoint.

Single GPU. Multi-env vectorised data collection. SIGReg + MSE loss as in
jepa.py / train.py.
"""

import os

os.environ["MUJOCO_GL"] = "egl"

import argparse
import json
import math
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms import v2 as transforms

import stable_pretraining as spt
import stable_worldmodel as swm

from jepa import JEPA
from jepa_ensemble import EnsembleJEPA, OneStepEnsembleHead
from jepa_ride import JEPAWithIDM, InverseDynamicsHead, multistep_rollout
from module import ARPredictor, Embedder, MLP, SIGReg


# --------------------------------------------------------------------------- #
# Config                                                                      #
# --------------------------------------------------------------------------- #


def get_cfg():
    p = argparse.ArgumentParser()
    p.add_argument("--exp_dir", type=str,
                   default="/scratch/gpfs/EHAZAN/tharuntk/leworldmodel-exp")
    p.add_argument("--run_name", type=str, default="online_pusht")
    p.add_argument("--seed", type=int, default=3072)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--plan_device", type=str, default="cuda:0")

    # env
    p.add_argument("--env_name", type=str, default="swm/PushT-v1")
    p.add_argument("--num_envs", type=int, default=8)
    p.add_argument("--max_episode_steps", type=int, default=200)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--frameskip", type=int, default=5,
                   help="number of raw env steps per model sequence step")

    # model (mirrors config/train/lewm.yaml)
    p.add_argument("--encoder_scale", type=str, default="tiny")
    p.add_argument("--patch_size", type=int, default=14)
    p.add_argument("--history_size", type=int, default=3)
    p.add_argument("--num_preds", type=int, default=1)
    p.add_argument("--embed_dim", type=int, default=192)
    p.add_argument("--action_dim", type=int, default=2)

    # loss
    p.add_argument("--sigreg_weight", type=float, default=0.09)
    p.add_argument("--sigreg_num_proj", type=int, default=1024)
    p.add_argument("--sigreg_knots", type=int, default=17)

    # online schedule
    p.add_argument("--warmup_env_steps", type=int, default=8000)
    p.add_argument("--total_env_steps", type=int, default=80000)
    p.add_argument("--collect_per_iter", type=int, default=64,
                   help="aggregate env steps to collect (across all envs) before each train phase")
    p.add_argument("--train_steps_per_iter", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--buffer_capacity", type=int, default=120_000)

    # optim
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=1e-3)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--warmup_steps_lr", type=int, default=500)

    # planner (CEM, mirrors config/eval/solver/cem.yaml)
    p.add_argument("--plan_horizon", type=int, default=5)
    p.add_argument("--plan_action_block", type=int, default=5)
    p.add_argument("--plan_receding", type=int, default=5)
    p.add_argument("--plan_n_steps", type=int, default=10,
                   help="CEM iterations during data collection (lower=faster)")
    p.add_argument("--plan_num_samples", type=int, default=300)
    p.add_argument("--plan_topk", type=int, default=30)
    p.add_argument("--plan_var_scale", type=float, default=1.0)

    # eval
    p.add_argument("--eval_every", type=int, default=8000)
    p.add_argument("--eval_num_episodes", type=int, default=20)
    p.add_argument("--eval_n_steps", type=int, default=30)  # CEM iters at eval
    p.add_argument("--eval_budget", type=int, default=50)
    p.add_argument("--save_every", type=int, default=8000)

    # exploration
    p.add_argument("--explore_eps", type=float, default=0.0,
                   help="prob of random action even after warmup (epsilon-noise). "
                        "Set to 1.0 to disable planner during data collection (random-only).")
    p.add_argument("--her_goal_prob", type=float, default=0.0,
                   help="During data collection, with this prob replace env's goal "
                        "with a random pixel frame from the buffer (hindsight goal). "
                        "0.0 = always use env goal (paper default); 0.5 = half hindsight.")
    p.add_argument("--ensemble_size", type=int, default=1,
                   help="Number of predictor heads (Plan2Explore). 1 = single predictor (default).")
    p.add_argument("--explore_beta", type=float, default=0.0,
                   help="Disagreement bonus weight in CEM cost (Plan2Explore). "
                        "0 = pure goal-matching; >0 subtracts beta*var(endpoints) from cost.")

    # RIDe additions: multi-step rollout + inverse dynamics
    p.add_argument("--use_ride", action="store_true",
                   help="Use RIDe additions (MSR + IDM losses). Pair with "
                        "--num_preds K to choose rollout depth.")
    p.add_argument("--use_idm", action="store_true",
                   help="Add inverse-dynamics auxiliary head + loss.")
    p.add_argument("--idm_weight", type=float, default=0.1)
    p.add_argument("--idm_hidden", type=int, default=512)
    p.add_argument("--msr_weight", type=float, default=1.0)

    # warm-start from an offline checkpoint
    p.add_argument("--init_ckpt", type=str, default="",
                   help="If set, load model state_dict from this checkpoint at start "
                        "(typically a model saved by train_ride.py).")
    p.add_argument("--init_strict", action="store_true",
                   help="Use strict=True when loading (for sanity checking shapes).")
    p.add_argument("--freeze_encoder", action="store_true",
                   help="Freeze encoder + projector; only finetune predictor "
                        "(+ pred_proj, action_encoder, IDM head). Useful when "
                        "warm-starting from a good offline checkpoint.")
    p.add_argument("--mix_offline_data", type=float, default=0.0,
                   help="Probability of using a sample from the offline dataset "
                        "instead of the online replay buffer at each train step. "
                        "Helps preserve representation diversity. Requires "
                        "STABLEWM_HOME to point to a directory with the dataset.")
    p.add_argument("--offline_dataset", type=str, default="pusht_expert_train",
                   help="Name of the offline dataset (under STABLEWM_HOME) when "
                        "--mix_offline_data > 0.")

    return p.parse_args()


# --------------------------------------------------------------------------- #
# Replay buffer                                                               #
# --------------------------------------------------------------------------- #


class ReplayBuffer:
    """Per-env lanes of (pixels, action) transitions.

    Each parallel env gets its own contiguous lane of capacity_per_env. Within
    a lane, transitions are stored in arrival order. Sequences sampled from a
    lane respect temporal order; they may straddle resets within an episode_id
    array used to mask cross-episode spans.
    """

    def __init__(self, capacity, img_size, action_dim, num_envs):
        self.num_envs = num_envs
        self.cap_per_env = capacity // num_envs
        self.capacity = self.cap_per_env * num_envs
        self.pixels = np.zeros(
            (num_envs, self.cap_per_env, img_size, img_size, 3), dtype=np.uint8
        )
        self.actions = np.zeros((num_envs, self.cap_per_env, action_dim),
                                dtype=np.float32)
        self.episode_id = -np.ones((num_envs, self.cap_per_env), dtype=np.int64)
        self.next_idx = np.zeros(num_envs, dtype=np.int64)
        self.size = np.zeros(num_envs, dtype=np.int64)
        self._wrapped = np.zeros(num_envs, dtype=bool)

    @property
    def total_size(self):
        return int(self.size.sum())

    def sample_random_pixel_frames(self, n, rng):
        """Sample n random (lane, idx) pixel frames from buffer; return (n, H, W, 3) uint8."""
        eligible = np.where(self.size > 0)[0]
        if len(eligible) == 0:
            return None
        out = []
        for _ in range(n):
            lane = int(rng.choice(eligible))
            idx = int(rng.integers(0, int(self.size[lane])))
            out.append(self.pixels[lane, idx])
        return np.stack(out, axis=0)

    def add_batch(self, pixels_b, actions_b, episode_ids_b):
        # pixels_b: (N=num_envs, H, W, 3); actions_b: (N, A); episode_ids_b: (N,)
        for i in range(self.num_envs):
            j = self.next_idx[i]
            self.pixels[i, j] = pixels_b[i]
            self.actions[i, j] = actions_b[i]
            self.episode_id[i, j] = episode_ids_b[i]
            self.next_idx[i] = (j + 1) % self.cap_per_env
            if self.next_idx[i] == 0:
                self._wrapped[i] = True
            self.size[i] = self.cap_per_env if self._wrapped[i] else self.next_idx[i]

    def sample_sequences(self, batch_size, T_seq, frameskip, rng):
        """Returns pixels: (B, T_seq, H, W, 3) uint8 and actions: (B, T_seq, frameskip*A)."""
        span = (T_seq - 1) * frameskip + frameskip  # need fs more raw actions after last frame
        # find lanes with enough data
        eligible = np.where(self.size >= span)[0]
        if len(eligible) == 0:
            return None

        # sample (lane, start) pairs uniformly from valid positions across lanes
        lane_valid_counts = np.maximum(0, self.size[eligible] - span)
        if lane_valid_counts.sum() < batch_size:
            return None

        # weighted sample by valid_count
        probs = lane_valid_counts / lane_valid_counts.sum()
        chosen_lanes = rng.choice(eligible, size=batch_size, p=probs, replace=True)

        starts = np.zeros(batch_size, dtype=np.int64)
        for b in range(batch_size):
            lane = chosen_lanes[b]
            max_start = int(self.size[lane] - span)
            starts[b] = rng.integers(0, max_start + 1)

        # filter by same-episode-id across the span (not strictly needed if
        # episodes are long, but keeps sequences clean).
        frame_offsets = np.arange(T_seq) * frameskip
        last_offset = (T_seq - 1) * frameskip
        keep = []
        for b in range(batch_size):
            lane = chosen_lanes[b]
            s = starts[b]
            if self.episode_id[lane, s] == self.episode_id[lane, s + last_offset]:
                keep.append(b)
        if len(keep) < max(1, batch_size // 2):
            return None
        chosen_lanes = chosen_lanes[keep]
        starts = starts[keep]
        B = len(keep)

        # gather
        frame_idx = starts[:, None] + frame_offsets[None, :]    # (B, T_seq)
        pix = self.pixels[chosen_lanes[:, None], frame_idx]      # (B, T_seq, H, W, 3)

        all_off = np.arange(T_seq * frameskip)
        all_idx = starts[:, None] + all_off[None, :]
        act_flat = self.actions[chosen_lanes[:, None], all_idx]  # (B, T_seq*fs, A)
        act = act_flat.reshape(B, T_seq, frameskip * act_flat.shape[-1])

        return pix, act


# --------------------------------------------------------------------------- #
# Model construction                                                          #
# --------------------------------------------------------------------------- #


def build_model(args, device):
    encoder = spt.backbone.utils.vit_hf(
        args.encoder_scale,
        patch_size=args.patch_size,
        image_size=args.img_size,
        pretrained=False,
        use_mask_token=False,
    )
    hidden_dim = encoder.config.hidden_size
    embed_dim = args.embed_dim
    effective_act_dim = args.frameskip * args.action_dim

    def _new_predictor():
        return ARPredictor(
            num_frames=args.history_size,
            input_dim=embed_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            depth=6, heads=16, mlp_dim=2048, dim_head=64,
            dropout=0.1, emb_dropout=0.0,
        )

    def _new_pred_proj():
        return MLP(input_dim=hidden_dim, output_dim=embed_dim,
                   hidden_dim=2048, norm_fn=torch.nn.BatchNorm1d)

    action_encoder = Embedder(input_dim=effective_act_dim, emb_dim=embed_dim)
    projector = MLP(input_dim=hidden_dim, output_dim=embed_dim,
                    hidden_dim=2048, norm_fn=torch.nn.BatchNorm1d)

    predictor = _new_predictor()
    pred_proj = _new_pred_proj()

    if args.use_ride and args.use_idm:
        idm_head = InverseDynamicsHead(
            emb_dim=embed_dim, action_dim=effective_act_dim, hidden=args.idm_hidden,
        )
        model = JEPAWithIDM(encoder, predictor, action_encoder, projector,
                            pred_proj, idm_head=idm_head).to(device)
    elif args.ensemble_size > 1:
        ensemble_heads = [
            OneStepEnsembleHead(emb_dim=embed_dim, act_dim=embed_dim, hidden=1024)
            for _ in range(args.ensemble_size)
        ]
        model = EnsembleJEPA(
            encoder, predictor, action_encoder, projector, pred_proj,
            ensemble_heads, explore_beta=args.explore_beta,
        ).to(device)
    else:
        model = JEPA(encoder, predictor, action_encoder, projector, pred_proj).to(device)
    return model


# --------------------------------------------------------------------------- #
# Image preprocessing for both training and planning                          #
# --------------------------------------------------------------------------- #


def make_img_transform(img_size):
    return transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(**spt.data.dataset_stats.ImageNet),
        transforms.Resize(size=img_size),
    ])


def pixels_uint8_to_tensor(pixels_b, img_tfm, device):
    """pixels_b: (..., H, W, 3) uint8 -> float tensor (..., 3, H, W) on device."""
    shape = pixels_b.shape
    flat = pixels_b.reshape(-1, *shape[-3:])  # (N, H, W, 3)
    flat = np.transpose(flat, (0, 3, 1, 2))  # (N, 3, H, W)
    out = torch.stack([img_tfm(transforms.ToImage()(x)) for x in flat]).to(device)
    out = out.reshape(*shape[:-3], *out.shape[1:])
    return out


# Faster path: do tensor-only ops (avoid PIL conversion per-frame)
class FastImgTransform:
    """Uint8 numpy (..., H, W, 3) -> float (..., 3, H', W') with ImageNet norm + resize."""

    def __init__(self, img_size, device):
        s = spt.data.dataset_stats.ImageNet
        self.mean = torch.tensor(s["mean"], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(s["std"], device=device).view(1, 3, 1, 1)
        self.img_size = img_size
        self.device = device

    def __call__(self, pixels_b):
        shape = pixels_b.shape
        flat = pixels_b.reshape(-1, *shape[-3:])  # (N, H, W, 3)
        t = torch.from_numpy(flat).to(self.device, non_blocking=True)
        t = t.permute(0, 3, 1, 2).float() / 255.0
        if t.shape[-1] != self.img_size or t.shape[-2] != self.img_size:
            t = F.interpolate(t, size=(self.img_size, self.img_size),
                              mode="bilinear", align_corners=False)
        t = (t - self.mean) / self.std
        return t.reshape(*shape[:-3], *t.shape[1:])


# --------------------------------------------------------------------------- #
# Training step                                                               #
# --------------------------------------------------------------------------- #


def train_step(model, sigreg, optimizer, scheduler, batch, args, scaler=None):
    """One gradient step on a sampled batch.

    For ensemble: each head computes its own MSE on the same targets, then we
    average the losses (so total grad magnitude is comparable to single head).
    """
    pixels = batch["pixels"]   # (B, T, 3, H, W) float on device
    actions = batch["action"]  # (B, T, frameskip*A) float on device

    info = {"pixels": pixels, "action": actions}
    output = model.encode(info)
    emb = output["emb"]          # (B, T, D)
    act_emb = output["act_emb"]  # (B, T, D)

    ctx_len = args.history_size
    K = args.num_preds
    ctx_emb = emb[:, :ctx_len]
    ctx_act = act_emb[:, :ctx_len]

    # 1-step teacher-forced loss (unchanged JEPA recipe; matches LeWM if K=1)
    one_step_pred = model.predict(ctx_emb, ctx_act)         # (B, H, D)
    one_step_target = emb[:, 1:ctx_len + 1]
    pred_loss_1step = (one_step_pred - one_step_target).pow(2).mean()
    pred_loss = pred_loss_1step
    pred_loss_msr = torch.tensor(0.0, device=emb.device)

    # ---- Multi-step Rollout (MSR) loss for RIDe ----
    # Add a K-step student-forced rollout matched against encoder targets.
    # Closes the train/test gap that paper §"Limitations" calls out.
    if args.use_ride and K > 1:
        # Need T = H + K frames in the batch to extract targets at H..H+K-1.
        T = emb.size(1)
        if T >= ctx_len + K:
            msr_preds = multistep_rollout(
                model, emb[:, :ctx_len], act_emb[:, :ctx_len + K - 1],
                K=K, history_size=ctx_len,
            )
            msr_target = emb[:, ctx_len:ctx_len + K]            # (B, K, D)
            pred_loss_msr = (msr_preds - msr_target).pow(2).mean()
            pred_loss = pred_loss_1step + args.msr_weight * pred_loss_msr

    # auxiliary one-step ensemble loss (Plan2Explore): each MLP predicts
    # next emb from (cur_emb, cur_act_emb). Trained on the same data as the
    # main predictor; their disagreement (var across K) is later used as the
    # exploration bonus during planning.
    aux_loss = torch.tensor(0.0, device=pred_loss.device)
    train_disagree = 0.0
    if isinstance(model, EnsembleJEPA):
        # one-step pairs: (emb[:, t], act_emb[:, t]) → emb[:, t+1] for all t < T-1
        cur_emb = emb[:, :-1].detach()  # don't backprop through encoder via aux heads
        cur_act_emb = act_emb[:, :-1].detach()
        nxt_emb = emb[:, 1:].detach()   # target also detached
        preds_k = model.ensemble_predictions(cur_emb, cur_act_emb)  # (K, B, T-1, D)
        # MSE per head, mean over (B,T,D), then sum across K
        per_head = ((preds_k - nxt_emb.unsqueeze(0)).pow(2).mean(dim=(1, 2, 3)))  # (K,)
        aux_loss = per_head.mean()
        train_disagree = preds_k.var(dim=0).sum(-1).mean().item()

    # ---- Inverse Dynamics auxiliary (IDM) loss for RIDe ----
    idm_loss = torch.tensor(0.0, device=pred_loss.device)
    if args.use_ride and args.use_idm and isinstance(model, JEPAWithIDM):
        z_t = emb[:, :-1]
        z_t1 = emb[:, 1:]
        a_target = batch["action"][:, :-1]
        a_pred = model.idm_head(z_t, z_t1)
        idm_loss = (a_pred - a_target).pow(2).mean()

    sigreg_loss = sigreg(emb.transpose(0, 1))  # (T, B, D) -> scalar
    loss = (pred_loss + args.sigreg_weight * sigreg_loss + aux_loss
            + args.idm_weight * idm_loss)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if args.grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
    optimizer.step()
    if scheduler is not None:
        scheduler.step()

    with torch.no_grad():
        emb_var = emb.detach().float().var(dim=(0, 1)).mean().item()
        emb_norm = emb.detach().float().norm(dim=-1).mean().item()

    return {
        "loss": loss.item(),
        "pred_loss": pred_loss.item(),
        "pred_loss_1step": pred_loss_1step.item(),
        "pred_loss_msr": pred_loss_msr.item() if torch.is_tensor(pred_loss_msr) else 0.0,
        "idm_loss": idm_loss.item() if torch.is_tensor(idm_loss) else 0.0,
        "sigreg_loss": sigreg_loss.item(),
        "emb_var": emb_var,
        "emb_norm": emb_norm,
        "train_disagree": train_disagree,
    }


# --------------------------------------------------------------------------- #
# Planning policy adapter                                                     #
# --------------------------------------------------------------------------- #


class LiveModelPolicy:
    """Wraps the live JEPA + CEM solver for env interaction.

    Re-uses swm.solver.CEMSolver via the Costable protocol. Goal is taken from
    info_dict (PushT provides a per-env goal image).
    """

    def __init__(self, model, args, action_space, n_envs, device,
                 n_steps_override=None, buffer=None, her_goal_prob=0.0,
                 rng=None):
        self.model = model
        self.args = args
        self.device = device
        self.img_tfm = FastImgTransform(args.img_size, device)
        self.cfg = swm.PlanConfig(
            horizon=args.plan_horizon,
            receding_horizon=args.plan_receding,
            history_len=1,
            action_block=args.plan_action_block,
            warm_start=True,
        )
        self.solver = swm.solver.CEMSolver(
            model=model,
            num_samples=args.plan_num_samples,
            n_steps=n_steps_override or args.plan_n_steps,
            topk=args.plan_topk,
            var_scale=args.plan_var_scale,
            device=device,
            seed=args.seed,
        )
        self.solver.configure(action_space=action_space, n_envs=n_envs, config=self.cfg)
        self.action_buffer = deque(maxlen=self.cfg.receding_horizon * self.cfg.action_block)
        self.next_init = None
        self.n_envs = n_envs
        # HER-style hindsight goal sampling
        self.buffer = buffer
        self.her_goal_prob = her_goal_prob
        self.rng = rng or np.random.default_rng()

    def reset_plan(self):
        self.action_buffer.clear()
        self.next_init = None

    @torch.inference_mode()
    def get_action(self, infos):
        """infos: dict from World; returns numpy actions of shape (n_envs, action_dim)."""
        if len(self.action_buffer) > 0:
            return self.action_buffer.popleft()

        # Need to (re)plan
        # Build the info_dict expected by JEPA.get_cost
        pix = infos["pixels"]   # (E, hist=1, H, W, 3) uint8
        goal = infos["goal"]    # (E, 1, H, W, 3) uint8

        E = pix.shape[0]
        # HER: with prob her_goal_prob, replace each env's goal with a random
        # pixel frame from the buffer. Forces planner to chase varied targets,
        # diversifying the data distribution it produces.
        if self.her_goal_prob > 0.0 and self.buffer is not None:
            goal = goal.copy()
            for i in range(E):
                if self.rng.random() < self.her_goal_prob:
                    sampled = self.buffer.sample_random_pixel_frames(1, self.rng)
                    if sampled is not None:
                        goal[i, 0] = sampled[0]
        # JEPA.get_cost pops 'action' from a goal dict built off info_dict,
        # so we need to provide a dummy action key.
        dummy_action = torch.zeros(
            E, 1, self.args.frameskip * self.args.action_dim, device=self.device
        )
        info = {
            "pixels": self.img_tfm(pix),  # (E, 1, 3, H, W) float
            "goal": self.img_tfm(goal),   # (E, 1, 3, H, W) float
            "action": dummy_action,
        }

        was_training = self.model.training
        self.model.eval()
        try:
            outputs = self.solver.solve(info, init_action=self.next_init)
        finally:
            if was_training:
                self.model.train()

        actions = outputs["actions"]  # (n_envs, horizon, action_dim_block)
        keep_horizon = self.cfg.receding_horizon
        plan = actions[:, :keep_horizon]
        rest = actions[:, keep_horizon:]
        self.next_init = rest if rest.shape[1] > 0 else None

        # action_block: each plan timestep is `action_block` raw env actions
        # plan shape: (E, keep_horizon, action_block * raw_action_dim)
        E, H, _ = plan.shape
        raw_a = plan.reshape(E, H, self.cfg.action_block, -1).cpu().numpy()
        # flatten to a sequence of (E, action_dim) tensors
        flat_actions = raw_a.transpose(1, 2, 0, 3).reshape(
            H * self.cfg.action_block, E, -1
        )
        for step in flat_actions:
            self.action_buffer.append(step.astype(np.float32))
        return self.action_buffer.popleft()


# --------------------------------------------------------------------------- #
# Eval                                                                        #
# --------------------------------------------------------------------------- #


@torch.inference_mode()
def run_eval(model, args, device, num_episodes, log_prefix=""):
    """Run num_episodes planning episodes from random PushT initial states.

    Success criterion: env's terminated flag fires within eval_budget steps.
    Returns success rate and mean final reward.

    For ensemble models, the disagreement bonus is disabled at eval (we want
    pure goal-matching) by temporarily setting model.explore_beta = 0.
    """
    saved_beta = getattr(model, "explore_beta", None)
    if saved_beta is not None:
        model.explore_beta = 0.0
    n_envs = min(num_episodes, 10)
    world = swm.World(
        env_name=args.env_name,
        num_envs=n_envs,
        image_shape=(args.img_size, args.img_size),
        max_episode_steps=args.eval_budget * args.plan_action_block,
        history_size=1,
        frame_skip=1,
        verbose=0,
        seed=args.seed + 9999,
    )
    policy = LiveModelPolicy(model, args, world.action_space, n_envs, device,
                             n_steps_override=args.eval_n_steps)

    successes = []
    final_rewards = []
    eps_done = 0
    while eps_done < num_episodes:
        world.reset(seed=args.seed + 10000 + eps_done)
        policy.reset_plan()
        ep_terminated = [False] * n_envs
        ep_max_reward = [-1e9] * n_envs

        for _ in range(args.eval_budget * args.plan_action_block):
            actions = policy.get_action(world.infos)
            world.policy = type("P", (), {"get_action": lambda *a, **k: actions})()
            world.step()
            r = world.infos["reward"][:, 0]
            t = world.infos["terminated"][:, 0]
            for i in range(n_envs):
                ep_max_reward[i] = max(ep_max_reward[i], float(r[i]))
                if bool(t[i]):
                    ep_terminated[i] = True
            if all(ep_terminated):
                break

        for i in range(n_envs):
            if eps_done >= num_episodes:
                break
            successes.append(1.0 if ep_terminated[i] else 0.0)
            final_rewards.append(ep_max_reward[i])
            eps_done += 1

    world.close()
    if saved_beta is not None:
        model.explore_beta = saved_beta
    return {
        f"{log_prefix}eval/success_rate": float(np.mean(successes)),
        f"{log_prefix}eval/mean_max_reward": float(np.mean(final_rewards)),
        f"{log_prefix}eval/num_episodes": eps_done,
    }


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #


def main():
    args = get_cfg()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    exp_dir = Path(args.exp_dir) / args.run_name
    ckpt_dir = exp_dir / "checkpoints"
    log_dir = exp_dir / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    log_path = log_dir / "metrics.jsonl"
    log_f = open(log_path, "a", buffering=1)
    print(f"[setup] run dir: {exp_dir}")
    print(f"[setup] device: {args.device}")
    device = torch.device(args.device)

    # --- model ---
    model = build_model(args, device)
    if args.init_ckpt:
        print(f"[init] loading from {args.init_ckpt}")
        loaded = torch.load(args.init_ckpt, weights_only=False, map_location=device)
        if isinstance(loaded, dict):
            sd = loaded.get("model_state", loaded)
        else:
            sd = loaded.state_dict()
        missing, unexpected = model.load_state_dict(sd, strict=args.init_strict)
        print(f"[init] missing={len(missing)} unexpected={len(unexpected)} keys")
    sigreg = SIGReg(knots=args.sigreg_knots, num_proj=args.sigreg_num_proj).to(device)

    if args.freeze_encoder:
        n_frozen = 0
        for n, p in model.named_parameters():
            if n.startswith("encoder.") or n.startswith("projector."):
                p.requires_grad = False
                n_frozen += p.numel()
        print(f"[freeze] froze encoder + projector: {n_frozen/1e6:.2f}M params frozen")

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr,
                                  weight_decay=args.weight_decay)

    def lr_lambda(step):
        if step < args.warmup_steps_lr:
            return step / max(1, args.warmup_steps_lr)
        return 1.0
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] total params: {n_params/1e6:.2f}M")

    # --- replay buffer ---
    buf = ReplayBuffer(args.buffer_capacity, args.img_size, args.action_dim,
                       num_envs=args.num_envs)

    # --- env ---
    world = swm.World(
        env_name=args.env_name,
        num_envs=args.num_envs,
        image_shape=(args.img_size, args.img_size),
        max_episode_steps=args.max_episode_steps,
        history_size=1,
        frame_skip=1,
        verbose=0,
        seed=args.seed,
    )
    world.reset(seed=args.seed)
    print(f"[env] num_envs={args.num_envs}, action_space={world.single_action_space}")

    # episode bookkeeping
    ep_id = np.arange(args.num_envs, dtype=np.int64)
    next_ep_id = int(args.num_envs)

    img_tfm = FastImgTransform(args.img_size, device)

    # --- random policy for warmup, model policy after ---
    rand_policy = swm.policy.RandomPolicy()
    rand_policy.set_env(world)

    model_policy = None  # built lazily after warmup

    env_step = 0
    grad_step = 0
    last_eval = 0
    last_save = 0
    log = defaultdict(list)
    t_start = time.time()

    print(f"[start] warmup_env_steps={args.warmup_env_steps} total={args.total_env_steps}")

    while env_step < args.total_env_steps:
        # ---------- COLLECT ----------
        collect_target = (
            min(args.warmup_env_steps - env_step, args.collect_per_iter)
            if env_step < args.warmup_env_steps
            else args.collect_per_iter
        )
        collected = 0
        while collected < collect_target:
            # choose policy
            use_random = (
                env_step < args.warmup_env_steps
                or model_policy is None
                or rng.random() < args.explore_eps
            )
            if use_random:
                actions = world.action_space.sample()
            else:
                actions = model_policy.get_action(world.infos)

            # set policy callable for World.step
            world.policy = type("P", (), {"get_action": lambda *a, _act=actions, **k: _act})()
            world.step()

            # store this step
            pix = world.infos["pixels"][:, 0]  # (E, H, W, 3) uint8
            buf.add_batch(pix, actions.astype(np.float32), ep_id)

            for i in range(args.num_envs):
                if bool(world.infos["terminated"][i, 0]) or bool(world.infos["truncated"][i, 0]):
                    ep_id[i] = next_ep_id
                    next_ep_id += 1
                    world._reset_single_env(i, seed=int(args.seed + next_ep_id))

            env_step += args.num_envs
            collected += args.num_envs

        # ---------- TRAIN ----------
        if env_step >= args.warmup_env_steps:
            # build model policy once warmup is done
            if model_policy is None:
                model_policy = LiveModelPolicy(
                    model, args, world.action_space,
                    n_envs=args.num_envs, device=device,
                    buffer=buf, her_goal_prob=args.her_goal_prob, rng=rng,
                )
                tag = "model policy"
                if args.her_goal_prob > 0:
                    tag += f" + HER (her_goal_prob={args.her_goal_prob})"
                if args.explore_eps >= 1.0:
                    tag = "RANDOM-only data collection (no planner)"
                print(f"[switch] env_step={env_step}: random -> {tag}")

            T_seq = args.history_size + args.num_preds
            for _ in range(args.train_steps_per_iter):
                sample = buf.sample_sequences(args.batch_size, T_seq, args.frameskip, rng)
                if sample is None:
                    break
                pix, act = sample
                pix_t = img_tfm(pix)            # (B, T, 3, H, W)
                act_t = torch.from_numpy(act).to(device)  # (B, T, fs*A)
                # mark first frame action with NaN policy: keep as-is
                model.train()
                stats = train_step(model, sigreg, optimizer, scheduler,
                                   {"pixels": pix_t, "action": act_t}, args)
                for k, v in stats.items():
                    log[k].append(v)
                grad_step += 1

        # ---------- LOG ----------
        if log:
            avg = {k: float(np.mean(v[-50:])) for k, v in log.items()}
            elapsed = time.time() - t_start
            sps = env_step / max(1.0, elapsed)
            row = {
                "env_step": env_step,
                "grad_step": grad_step,
                "elapsed_s": elapsed,
                "env_steps_per_s": sps,
                **avg,
            }
            print(f"env_step={env_step} grad={grad_step} "
                  f"loss={avg.get('loss', float('nan')):.4f} "
                  f"pred={avg.get('pred_loss', float('nan')):.4f} "
                  f"sigreg={avg.get('sigreg_loss', float('nan')):.4f} "
                  f"emb_var={avg.get('emb_var', float('nan')):.3f} "
                  f"sps={sps:.1f}",
                  flush=True)
            log_f.write(json.dumps(row) + "\n")

        # ---------- EVAL ----------
        if (env_step >= args.warmup_env_steps and
                env_step - last_eval >= args.eval_every):
            last_eval = env_step
            print(f"[eval] env_step={env_step} running {args.eval_num_episodes} episodes...",
                  flush=True)
            t0 = time.time()
            model.eval()
            metrics = run_eval(model, args, device, args.eval_num_episodes)
            model.train()
            metrics["env_step"] = env_step
            metrics["grad_step"] = grad_step
            metrics["eval/wall_s"] = time.time() - t0
            print(f"[eval] {metrics}", flush=True)
            log_f.write(json.dumps({"_event": "eval", **metrics}) + "\n")

        # ---------- SAVE ----------
        if env_step - last_save >= args.save_every:
            last_save = env_step
            ckpt_path = ckpt_dir / f"online_lewm_step{env_step}.pt"
            try:
                torch.save({
                    "env_step": env_step,
                    "grad_step": grad_step,
                    "args": vars(args),
                    "model_state": model.state_dict(),
                    "optim_state": optimizer.state_dict(),
                }, ckpt_path)
                # also dump model object for swm.policy.AutoCostModel
                obj_path = ckpt_dir / f"online_lewm_step{env_step}_object.ckpt"
                torch.save(model, obj_path)
                print(f"[save] {ckpt_path}", flush=True)
            except Exception as e:
                print(f"[save] error: {e}", flush=True)

    print(f"[done] env_step={env_step} grad_step={grad_step} "
          f"elapsed={time.time()-t_start:.1f}s", flush=True)
    log_f.close()


if __name__ == "__main__":
    main()
