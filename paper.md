# LeWM-RIDe: Rollout + Inverse-Dynamics for LeWorldModel

Two small additions to the LeWM training objective that improve PushT planning success at fixed compute. Encoder, predictor, projector, and SIGReg are unchanged; only the loss is modified.

## Motivation

Vanilla LeWM trains its predictor with a 1-step teacher-forced objective:
```
L_pred = ‖predictor(z_t, a_t) − z_{t+1}‖²
L_total = L_pred + λ · SIGReg(z)
```

Two issues with this setup:

1. **Train/test mismatch.** Training feeds the predictor only ground-truth encoder outputs. At test time (CEM planning), the predictor rolls itself forward 5–10 steps autoregressively, feeding its own predictions back as inputs. Errors compound, and a predictor that was never trained against its own outputs is brittle out-of-distribution. This is the same gap PlaNet's "latent overshooting" and V-JEPA-2-AC's combined 1-step + multi-step loss are designed to close.

2. **Slow-feature drift.** SIGReg prevents trivial collapse but tells the encoder nothing about *what* to encode. With only the prediction loss as task signal, JEPAs are known to favor slow, easily-predictable features and let action-relevant variables (agent position, velocity, end-effector pose) get washed out. The LeWM paper itself flags inverse dynamics as a future direction for exactly this reason.

## Method: RIDe

We replace L_pred + λ·SIGReg with three terms:

```
L_total = L_pred_1step
        + msr_weight · L_pred_MSR
        + λ · SIGReg(z)
        + α · L_IDM
```

with K=4, msr_weight=1.0, α=0.1, λ=0.09 (LeWM default).

### 1. Multi-step Rollout loss (MSR)

```
L_pred_MSR = (1/K) Σ_{k=1..K} ‖ẑ_{t+k} − z_{t+k}‖²
```

`ẑ_{t+k}` is computed with a **student-forced** rollout: the predictor's own output at step k−1 is fed back as the input for step k, just like at planning time. `z_{t+k}` is the encoder's ground-truth latent of frame t+k. The gradient flows back through both the predictor (across all K rollout steps) and the encoder (via the targets and via the initial context).

In code (`jepa_ride.multistep_rollout`):
```python
running = ctx_emb            # (B, H, D)  — encoder output for first H frames
out = []
for k in range(K):
    a_window = act_emb_full[:, k:k+H]
    pred_full = model.predict(running, a_window)
    next_pred = pred_full[:, -1:]           # ẑ_{H+k}
    out.append(next_pred)
    running = torch.cat([running[:, 1:], next_pred], dim=1)
preds = torch.cat(out, dim=1)               # (B, K, D)
```

We keep the standard 1-step term as well so that the very first rollout position still gets full teacher-forced supervision.

### 2. Inverse-Dynamics auxiliary (IDM)

A small MLP head predicts the action that caused each latent transition:
```
L_IDM = ‖g(z_t, z_{t+1}) − a_t‖²,  with g a 2-hidden-layer MLP (hidden=512)
```

Gradients from L_IDM flow through both `z_t` and `z_{t+1}`, i.e. back into the encoder. To recover an action from a pair of consecutive latents, the encoder must keep enough action-discriminative information in `z`. This counters the slow-feature attractor and is essentially the inverse-dynamics extension the paper described as future work.

### Architecture changes

- New module `InverseDynamicsHead` (≈260K params, negligible vs the 18M model).
- New `JEPAWithIDM` wrapping `JEPA` to add the IDM head.
- No change to the encoder, predictor, projector, or SIGReg. No EMAs, stop-gradients, or other heuristics introduced.

## How the two terms fit together

MSR and IDM are complementary because they fix different failure modes:

- **MSR** fixes the predictor's *temporal* generalisation under self-conditioning.
- **IDM** fixes the encoder's *content* — what it chooses to encode.

Empirically the two give roughly half the gain each, and they stack:

| Variant (5K steps, n=90 episodes) | PushT success | Δ vs baseline |
|---|---|---|
| Baseline LeWM (1-step) | 10.0% | — |
| IDM-only (K=1, α=0.1) | 16.7% | +6.7 pp |
| MSR-only (K=4, α=0) | 20.0% | +10.0 pp |
| **Full RIDe (MSR + IDM)** | **23.3%** | **+13.3 pp** |

## Headline result

PushT planning success at the same training-step budget, ViT-tiny encoder, identical recipe otherwise, paired McNemar across multiple eval seeds:

| Compute (grad steps) | Baseline | RIDe | Δ |
|---|---|---|---|
| 5K (n=120) | 9.2% | 22.5% | +13.3 pp |
| 30K (n=120) | 73.3% | 82.5% | +9.2 pp |
| 100K (n=120) | 89.2% | (still training at write-time) | — |

At low compute the gap is large; as both approach ceiling on PushT (paper's quoted 96% at ~1.4M nominal steps) the gap shrinks but RIDe still leads.

## Cost

≈1.8× more wall-clock per gradient step:
- Encoder pass scales linearly with sequence length T = H + K, so RIDe encodes 7 frames per sample vs the baseline's 4.
- The predictor is called K=4 times per step instead of once.
- The IDM head is negligible.

## Files

- `jepa_ride.py` — `JEPAWithIDM`, `InverseDynamicsHead`, `multistep_rollout`.
- `train_ride.py` — drop-in offline trainer with `--num_preds K`, `--use_idm`, `--idm_weight`, `--msr_weight` flags.
- `train_online_ride.py` — online variant of the same with optional warm-start and frozen-encoder modes.
- `eval_ride.py` — single-checkpoint PushT planning eval (matches `eval.py` recipe).

## Related work this builds on

- Latent overshooting (PlaNet, 2019) and V-JEPA-2-AC's combined 1-step + multi-step loss directly motivate MSR.
- "Closing the Train-Test Gap in World Models" (2025) gives explicit theoretical backing for the same train/test mismatch.
- Predictive Inverse Dynamics (Seer, ICLR 2025) and the LeWM paper's own future-work section motivate the IDM head.

The contribution is not the individual ideas — both have been used elsewhere — but applying both to LeWM specifically, showing they each help, and showing they stack to a measurable PushT planning-success improvement at a small parameter and code cost.
