"""Standalone offline LeWM training with optional Multi-Step Rollout (MSR)
and Inverse Dynamics (IDM) auxiliary losses.

Loads the same pusht_expert_train HDF5 dataset as train.py + the same
encoder/predictor/projector recipe; just swaps the forward pass.

CLI flags:
  --num_preds K      # how many steps to roll out (1 = vanilla LeWM)
  --use_idm          # add inverse-dynamics MLP + loss
  --idm_weight w     # weight on IDM loss (default 0.1)
  --msr_weight w     # weight on multi-step part vs 1-step (default 1.0)
  --epochs E         # number of epochs
  --max_steps N      # optionally cap total grad steps (overrides epochs)
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import stable_pretraining as spt
import stable_worldmodel as swm

from jepa import JEPA
from jepa_ride import JEPAWithIDM, InverseDynamicsHead, multistep_rollout
from module import ARPredictor, Embedder, MLP, SIGReg
from utils import get_column_normalizer, get_img_preprocessor


# --------------------------------------------------------------------------- #
# Config                                                                      #
# --------------------------------------------------------------------------- #


def get_cfg():
    p = argparse.ArgumentParser()
    p.add_argument("--exp_dir", type=str,
                   default="/scratch/gpfs/EHAZAN/tharuntk/leworldmodel-exp")
    p.add_argument("--run_name", type=str, default="ride_baseline")
    p.add_argument("--seed", type=int, default=3072)
    p.add_argument("--device", type=str, default="cuda:0")

    # data
    p.add_argument("--dataset", type=str, default="pusht_expert_train")
    p.add_argument("--frameskip", type=int, default=5)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--train_split", type=float, default=0.9)
    p.add_argument("--max_train_samples", type=int, default=-1,
                   help="If >0, subset to this many sequences (for fast iteration)")

    # model (mirrors lewm.yaml)
    p.add_argument("--encoder_scale", type=str, default="tiny")
    p.add_argument("--patch_size", type=int, default=14)
    p.add_argument("--history_size", type=int, default=3)
    p.add_argument("--num_preds", type=int, default=1)
    p.add_argument("--embed_dim", type=int, default=192)
    p.add_argument("--action_dim", type=int, default=2)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--mlp_dim", type=int, default=2048)
    p.add_argument("--dim_head", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.1)

    # losses
    p.add_argument("--sigreg_weight", type=float, default=0.09)
    p.add_argument("--sigreg_num_proj", type=int, default=1024)
    p.add_argument("--sigreg_knots", type=int, default=17)
    p.add_argument("--use_idm", action="store_true")
    p.add_argument("--idm_weight", type=float, default=0.1)
    p.add_argument("--idm_hidden", type=int, default=512)
    p.add_argument("--msr_weight", type=float, default=1.0,
                   help="Weight on the multi-step rollout loss component (only used "
                        "when num_preds > 1). 1.0 means MSR replaces the original "
                        "1-step loss; <1.0 mixes with 1-step.")
    p.add_argument("--msr_only", action="store_true",
                   help="If set, only the multi-step rollout loss is used; otherwise "
                        "we add the standard 1-step teacher-forced loss as well.")

    # optim
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=1e-3)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--max_steps", type=int, default=-1)

    # logging / checkpointing
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--ckpt_every", type=int, default=1, help="every N epochs")
    p.add_argument("--ckpt_every_steps", type=int, default=0,
                   help="If >0, also save a checkpoint every N grad steps (in "
                        "addition to per-epoch). Useful for short runs that don't "
                        "complete a full epoch.")
    p.add_argument("--ckpt_name", type=str, default="lewm")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Dataset                                                                     #
# --------------------------------------------------------------------------- #


def build_dataset(args):
    num_steps = args.history_size + args.num_preds
    dataset = swm.data.HDF5Dataset(
        num_steps=num_steps,
        frameskip=args.frameskip,
        name=args.dataset,
        keys_to_load=["pixels", "action", "proprio", "state"],
        keys_to_cache=["action", "proprio", "state"],
        transform=None,
    )

    transforms = [
        get_img_preprocessor(source="pixels", target="pixels", img_size=args.img_size)
    ]
    for col in ["action", "proprio", "state"]:
        transforms.append(get_column_normalizer(dataset, col, col))
    transform = spt.data.transforms.Compose(*transforms)
    dataset.transform = transform

    rnd_gen = torch.Generator().manual_seed(args.seed)
    train_set, val_set = spt.data.random_split(
        dataset, lengths=[args.train_split, 1 - args.train_split], generator=rnd_gen
    )

    if args.max_train_samples > 0:
        train_set = torch.utils.data.Subset(
            train_set, list(range(min(args.max_train_samples, len(train_set))))
        )

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.num_workers, persistent_workers=True, prefetch_factor=3,
        pin_memory=True, generator=rnd_gen,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False, drop_last=False,
        num_workers=args.num_workers, persistent_workers=True, prefetch_factor=3,
        pin_memory=True,
    )
    return train_loader, val_loader


# --------------------------------------------------------------------------- #
# Model                                                                       #
# --------------------------------------------------------------------------- #


def build_model(args, device):
    encoder = spt.backbone.utils.vit_hf(
        args.encoder_scale, patch_size=args.patch_size, image_size=args.img_size,
        pretrained=False, use_mask_token=False,
    )
    hidden_dim = encoder.config.hidden_size
    embed_dim = args.embed_dim
    effective_act_dim = args.frameskip * args.action_dim

    predictor = ARPredictor(
        num_frames=args.history_size,
        input_dim=embed_dim, hidden_dim=hidden_dim, output_dim=hidden_dim,
        depth=args.depth, heads=args.heads, mlp_dim=args.mlp_dim,
        dim_head=args.dim_head, dropout=args.dropout, emb_dropout=0.0,
    )
    action_encoder = Embedder(input_dim=effective_act_dim, emb_dim=embed_dim)
    projector = MLP(input_dim=hidden_dim, output_dim=embed_dim,
                    hidden_dim=2048, norm_fn=torch.nn.BatchNorm1d)
    pred_proj = MLP(input_dim=hidden_dim, output_dim=embed_dim,
                    hidden_dim=2048, norm_fn=torch.nn.BatchNorm1d)

    if args.use_idm:
        idm_head = InverseDynamicsHead(
            emb_dim=embed_dim, action_dim=effective_act_dim, hidden=args.idm_hidden,
        )
        model = JEPAWithIDM(encoder, predictor, action_encoder, projector,
                            pred_proj, idm_head=idm_head).to(device)
    else:
        model = JEPA(encoder, predictor, action_encoder, projector, pred_proj).to(device)
    return model


# --------------------------------------------------------------------------- #
# Loss                                                                        #
# --------------------------------------------------------------------------- #


def compute_loss(model, sigreg, batch, args):
    """Forward + loss; returns (loss, dict_of_stats)."""
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)
    out = model.encode(batch)
    emb = out["emb"]                     # (B, T, D)
    act_emb = out["act_emb"]             # (B, T, D)

    H = args.history_size
    K = args.num_preds                   # >=1
    T = H + K
    assert emb.size(1) == T, f"got T={emb.size(1)} expected {T}"

    stats = {}

    # ---- prediction loss(es) ----
    # 1-step teacher-forced loss (always available, matches vanilla LeWM if K=1)
    one_step_pred = model.predict(emb[:, :H], act_emb[:, :H])   # (B, H, D)
    one_step_target = emb[:, 1:H + 1]
    pred_loss_1step = (one_step_pred - one_step_target).pow(2).mean()
    stats["pred_loss_1step"] = pred_loss_1step.item()

    if K > 1:
        # Multi-step student-forced rollout, predict positions H, H+1, ..., H+K-1
        # We need actions at positions 0..H+K-2 to do K rollout steps.
        # That's the first H+K-1 = T-1 actions of act_emb.
        msr_preds = multistep_rollout(model, emb[:, :H], act_emb[:, :T - 1],
                                       K=K, history_size=H)
        msr_target = emb[:, H:]                                 # (B, K, D)
        msr_loss = (msr_preds - msr_target).pow(2).mean()
        stats["pred_loss_msr"] = msr_loss.item()
        if args.msr_only:
            pred_loss = args.msr_weight * msr_loss
        else:
            pred_loss = pred_loss_1step + args.msr_weight * msr_loss
    else:
        pred_loss = pred_loss_1step

    # ---- SIGReg ----
    sigreg_loss = sigreg(emb.transpose(0, 1))
    stats["sigreg_loss"] = sigreg_loss.item()

    # ---- IDM ----
    idm_loss = torch.tensor(0.0, device=emb.device)
    if args.use_idm:
        # use teacher-forced consecutive pairs (z_t, z_{t+1}) -> a_t
        z_t = emb[:, :-1]                      # (B, T-1, D)
        z_t1 = emb[:, 1:]                      # (B, T-1, D)
        a_target = batch["action"][:, :-1]     # (B, T-1, A_eff)
        a_pred = model.idm_head(z_t, z_t1)     # (B, T-1, A_eff)
        idm_loss = (a_pred - a_target).pow(2).mean()
        stats["idm_loss"] = idm_loss.item()

    loss = pred_loss + args.sigreg_weight * sigreg_loss + args.idm_weight * idm_loss
    stats["loss"] = loss.item()

    with torch.no_grad():
        stats["emb_var"] = emb.detach().float().var(dim=(0, 1)).mean().item()
        stats["emb_norm"] = emb.detach().float().norm(dim=-1).mean().item()
    return loss, stats


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #


def main():
    args = get_cfg()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    exp_dir = Path(args.exp_dir) / args.run_name
    log_dir = exp_dir / "logs"
    ckpt_dir = exp_dir / "checkpoints"
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_f = open(log_dir / "metrics.jsonl", "a", buffering=1)
    print(f"[setup] run dir: {exp_dir} device={args.device}")

    device = torch.device(args.device)

    train_loader, val_loader = build_dataset(args)
    print(f"[data] train={len(train_loader.dataset)} val={len(val_loader.dataset)} "
          f"steps/epoch={len(train_loader)}")

    model = build_model(args, device)
    sigreg = SIGReg(knots=args.sigreg_knots, num_proj=args.sigreg_num_proj).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] params={n_params/1e6:.2f}M  num_preds(K)={args.num_preds} "
          f"use_idm={args.use_idm}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)

    # cosine schedule with warmup
    if args.max_steps > 0:
        total_steps = args.max_steps
    else:
        total_steps = args.epochs * len(train_loader)

    def lr_lambda(s):
        if s < args.warmup_steps:
            return s / max(1, args.warmup_steps)
        progress = (s - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
        progress = min(1.0, max(0.0, progress))
        return 0.5 * (1 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    print(f"[plan] total_steps={total_steps}")

    step = 0
    t0 = time.time()
    log_buf = {k: [] for k in ["loss", "pred_loss_1step", "pred_loss_msr",
                                "sigreg_loss", "idm_loss", "emb_var", "emb_norm"]}
    for epoch in range(args.epochs):
        model.train()
        for batch in train_loader:
            for k, v in batch.items():
                if torch.is_tensor(v):
                    batch[k] = v.to(device, non_blocking=True)
            loss, stats = compute_loss(model, sigreg, batch, args)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            step += 1
            for k, v in stats.items():
                if k in log_buf:
                    log_buf[k].append(v)

            if step % args.log_every == 0:
                avg = {k: float(np.mean(v[-50:])) if v else float("nan")
                       for k, v in log_buf.items()}
                row = {"step": step, "epoch": epoch, "elapsed_s": time.time() - t0,
                       "lr": optimizer.param_groups[0]["lr"], **avg}
                print(f"step={step} ep={epoch} "
                      f"loss={avg['loss']:.4f} "
                      f"p1={avg['pred_loss_1step']:.4f} "
                      f"pK={avg['pred_loss_msr']:.4f} "
                      f"sig={avg['sigreg_loss']:.4f} "
                      f"idm={avg['idm_loss']:.4f} "
                      f"var={avg['emb_var']:.3f} "
                      f"norm={avg['emb_norm']:.2f}",
                      flush=True)
                metrics_f.write(json.dumps(row) + "\n")

            if (args.ckpt_every_steps > 0
                    and step > 0 and step % args.ckpt_every_steps == 0):
                step_ckpt = ckpt_dir / f"{args.ckpt_name}_step{step}_object.ckpt"
                try:
                    torch.save(model, step_ckpt)
                    print(f"[ckpt] {step_ckpt}", flush=True)
                except Exception as e:
                    print(f"[ckpt] error: {e}", flush=True)

            if args.max_steps > 0 and step >= args.max_steps:
                break
        if args.max_steps > 0 and step >= args.max_steps:
            break

        if (epoch + 1) % args.ckpt_every == 0 or epoch == args.epochs - 1:
            ckpt_path = ckpt_dir / f"{args.ckpt_name}_epoch_{epoch+1}_object.ckpt"
            try:
                torch.save(model, ckpt_path)
                print(f"[ckpt] {ckpt_path}", flush=True)
            except Exception as e:
                print(f"[ckpt] error: {e}", flush=True)

    # final ckpt
    final_path = ckpt_dir / f"{args.ckpt_name}_final_object.ckpt"
    torch.save(model, final_path)
    print(f"[done] step={step} elapsed={time.time()-t0:.1f}s saved {final_path}",
          flush=True)
    metrics_f.close()


if __name__ == "__main__":
    main()
