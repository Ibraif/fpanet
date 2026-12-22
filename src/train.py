"""Training and evaluation loop with mixed precision, multi-GPU, checkpoint resume and a time budget."""
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .losses import BCEDiceLoss, per_image_scores
from .models import build_model, count_params, encoder_params

DEFAULTS = dict(
    epochs=30, lr=3e-4, encoder_lr_mult=0.33, weight_decay=1e-4, warmup_epochs=1,
    grad_clip=1.0, thr=0.5, seed=42, time_budget_h=5.5, pretrained=True,
)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.benchmark = True        # fixed 512 x 512 input, so autotuning is safe


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def unwrap(model):
    return model.module if isinstance(model, nn.DataParallel) else model


@torch.no_grad()
def evaluate(model, loader, loss_fn=None, thr=0.5, min_area=0, tta=False, return_rows=False):
    """Mean Dice / IoU over all images (SIIM convention) and over positive images only."""
    model.eval()
    dev = device()
    rows, losses = [], []
    for x, y, lbl, ids in loader:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            logits = model(x)
            if tta:
                logits = (logits + torch.flip(model(torch.flip(x, dims=[3])), dims=[3])) / 2
        if loss_fn is not None:
            losses.append(loss_fn(logits, y).item())
        prob = torch.sigmoid(logits.float())
        dice, iou = per_image_scores(prob, y, thr, min_area)
        for i in range(len(ids)):
            rows.append(dict(image_id=ids[i], has_pneumo=int(lbl[i]), dice=dice[i].item(), iou=iou[i].item(),
                             pred_pixels=int((prob[i] > thr).sum().item())))
    df = pd.DataFrame(rows)
    pos, neg = df[df.has_pneumo == 1], df[df.has_pneumo == 0]
    dice_pos = pos.dice.mean() if len(pos) else float("nan")
    dice_neg = neg.dice.mean() if len(neg) else float("nan")      # share of negatives left empty
    out = dict(
        loss=float(np.mean(losses)) if losses else float("nan"),
        dice_bal=np.nanmean([dice_pos, dice_neg]),                # class balanced: empty model scores 0.5
        dice_all=df.dice.mean(), iou_all=df.iou.mean(),
        dice_pos=dice_pos, iou_pos=pos.iou.mean() if len(pos) else float("nan"),
        dice_neg=dice_neg,
    )
    return (out, df) if return_rows else out


def _lr_lambda(total_steps, warmup_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(0.5 * (1 + math.cos(math.pi * min(prog, 1.0))), 0.003)
    return f


def train_model(name, loaders, out_root, cfg=None, log=print):
    """Train one model; resumes from out_root/name/last.pt if present. Returns best val metrics."""
    cfg = {**DEFAULTS, **(cfg or {})}
    out = Path(out_root) / name
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg["seed"])
    dev = device()

    model = build_model(name, pretrained=cfg["pretrained"]).to(dev)
    log(f"[{name}] params: {count_params(model):.2f} M | device: {dev} | GPUs: {torch.cuda.device_count()}")
    enc = {id(p) for p in encoder_params(model)}
    groups = [
        dict(params=[p for p in model.parameters() if id(p) in enc], lr=cfg["lr"] * cfg["encoder_lr_mult"]),
        dict(params=[p for p in model.parameters() if id(p) not in enc], lr=cfg["lr"]),
    ]
    groups = [g for g in groups if g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    steps_per_epoch = len(loaders["train"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, _lr_lambda(cfg["epochs"] * steps_per_epoch, cfg["warmup_epochs"] * steps_per_epoch))
    scaler = torch.amp.GradScaler(dev.type, enabled=dev.type == "cuda")
    loss_fn = BCEDiceLoss()

    start_epoch, best, history = 0, -1.0, []
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
        log(f"[{name}] resumed at epoch {start_epoch} (best val balanced Dice {best:.4f})")
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    json.dump(cfg, open(out / "config.json", "w"), indent=2)
    t_start = time.time()
    for epoch in range(start_epoch, cfg["epochs"]):
        t0 = time.time()
        if hasattr(loaders["train"].sampler, "set_epoch"):
            loaders["train"].sampler.set_epoch(epoch)
        model.train()
        run_loss, n = 0.0, 0
        for x, y, _, _ in loaders["train"]:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item() * len(x)
            n += len(x)
        val = evaluate(model, loaders["val"], loss_fn, thr=cfg["thr"])
        rec = dict(epoch=epoch + 1, train_loss=run_loss / max(n, 1), **{f"val_{k}": v for k, v in val.items()},
                   lr=opt.param_groups[-1]["lr"], minutes=(time.time() - t0) / 60)
        history.append(rec)
        improved = val["dice_bal"] > best          # select on class balanced Dice (see evaluate)
        if improved:
            best = val["dice_bal"]
            torch.save(unwrap(model).state_dict(), out / "best.pt")
        torch.save(dict(model=unwrap(model).state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=epoch, best=best, history=history), out / "last.pt")
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        log(f"[{name}] ep {epoch + 1:02d}/{cfg['epochs']} | train {rec['train_loss']:.4f} | val loss {val['loss']:.4f}"
            f" | Dice bal {val['dice_bal']:.4f} all {val['dice_all']:.4f} pos {val['dice_pos']:.4f}"
            f" neg {val['dice_neg']:.4f} | IoU pos {val['iou_pos']:.4f}"
            f" | {rec['minutes']:.1f} min{'  *best' if improved else ''}")
        elapsed_h = (time.time() - t_start) / 3600
        per_epoch_h = elapsed_h / (epoch + 1 - start_epoch)
        if elapsed_h + per_epoch_h > cfg["time_budget_h"] and epoch + 1 < cfg["epochs"]:
            log(f"[{name}] time budget reached after epoch {epoch + 1}; rerun this cell to resume.")
            break
    return dict(name=name, best_val_dice_bal=best, epochs_done=len(history), params_M=count_params(unwrap(model)))
