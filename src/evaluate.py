"""Test-time evaluation: prediction with flip TTA, threshold tuning on validation, per-image metrics,
bootstrap confidence intervals, paired significance tests and model cost."""
import time

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score

THRESHOLDS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
MIN_AREAS = (0, 128, 256, 512, 1024, 2048)        # pixels at 512 x 512


@torch.no_grad()
def predict(model, loader, tta=True):
    """Probabilities as uint8 (0..255) to keep memory low, plus ground truth masks."""
    dev = next(model.parameters()).device
    model.eval()
    probs, gts, ids, labels = [], [], [], []
    for x, y, lbl, iid in loader:
        x = x.to(dev, non_blocking=True)
        with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            logits = model(x)
            if tta:
                logits = (logits + torch.flip(model(torch.flip(x, dims=[3])), dims=[3])) / 2
        p = torch.sigmoid(logits.float())[:, 0]
        probs.append((p * 255).round().to(torch.uint8).cpu())
        gts.append((y[:, 0] > 0.5).cpu())
        ids += list(iid)
        labels += [int(v) for v in lbl]
    return dict(ids=ids, labels=np.array(labels), probs=torch.cat(probs), gts=torch.cat(gts))


@torch.no_grad()
def image_scores(pred, thr=0.5, min_area=0, chunk=64):
    """Per-image Dice, IoU, predicted area and max probability (SIIM-ACR empty rule)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probs, gts = pred["probs"], pred["gts"]
    out = {k: [] for k in ("dice", "iou", "pred_pixels", "gt_pixels", "max_prob")}
    for i in range(0, len(probs), chunk):
        p = probs[i:i + chunk].to(dev).flatten(1).float()
        g = gts[i:i + chunk].to(dev).flatten(1).float()
        b = (p > thr * 255).float()
        if min_area > 0:
            b = b * (b.sum(1, keepdim=True) >= min_area)
        inter, ps, gs = (b * g).sum(1), b.sum(1), g.sum(1)
        empty = (ps == 0) & (gs == 0)
        one = torch.ones_like(inter)
        out["dice"].append(torch.where(empty, one, 2 * inter / (ps + gs).clamp(min=1)).cpu())
        out["iou"].append(torch.where(empty, one, inter / (ps + gs - inter).clamp(min=1)).cpu())
        out["pred_pixels"].append(ps.cpu())
        out["gt_pixels"].append(gs.cpu())
        out["max_prob"].append(p.amax(1).cpu() / 255)
    df = pd.DataFrame({k: torch.cat(v).numpy() for k, v in out.items()})
    df.insert(0, "image_id", pred["ids"])
    df.insert(1, "has_pneumo", pred["labels"])
    return df


def summarise(df):
    """Segmentation and image level detection metrics from per-image scores."""
    pos, neg = df[df.has_pneumo == 1], df[df.has_pneumo == 0]
    pred_pos = df.pred_pixels > 0
    y = df.has_pneumo == 1
    tp, fp = int((pred_pos & y).sum()), int((pred_pos & ~y).sum())
    fn, tn = int((~pred_pos & y).sum()), int((~pred_pos & ~y).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    out = dict(
        dice_bal=np.nanmean([pos.dice.mean(), neg.dice.mean()]),
        dice_all=df.dice.mean(), dice_pos=pos.dice.mean(), iou_pos=pos.iou.mean(), iou_all=df.iou.mean(),
        det_precision=prec, det_sensitivity=rec, det_specificity=tn / max(tn + fp, 1),
        det_f1=2 * prec * rec / max(prec + rec, 1e-9),
        det_auc=roc_auc_score(y, df.max_prob) if y.nunique() == 2 else float("nan"),
    )
    return out


def tune(pred, thresholds=THRESHOLDS, min_areas=MIN_AREAS, key="dice_bal"):
    """Grid search on validation predictions; returns best (thr, min_area) and the full grid."""
    rows = []
    for t in thresholds:
        for a in min_areas:
            rows.append(dict(thr=t, min_area=a, **summarise(image_scores(pred, t, a))))
    grid = pd.DataFrame(rows)
    best = grid.loc[grid[key].idxmax()]
    return float(best.thr), int(best.min_area), grid


def bootstrap_ci(values, n_boot=2000, seed=42, alpha=0.05):
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_tests(a, b, n_boot=2000, seed=42):
    """a, b: per-image scores of two models on the same images. Wilcoxon signed-rank (zsplit for ties)
    plus mean difference (a - b) with a bootstrap 95% CI."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if np.allclose(d, 0):
        p, w = 1.0, float("nan")
    else:
        w, p = stats.wilcoxon(a, b, zero_method="zsplit")
    lo, hi = bootstrap_ci(d, n_boot, seed)
    return dict(mean_a=a.mean(), mean_b=b.mean(), mean_diff=d.mean(), diff_ci_lo=lo, diff_ci_hi=hi,
                wilcoxon_W=float(w), p_value=float(p), n=len(d))


def mcnemar(correct_a, correct_b):
    """Exact McNemar test on paired correct/incorrect image level decisions."""
    ca, cb = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())
    p = stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c > 0 else 1.0
    return dict(a_right_b_wrong=b, a_wrong_b_right=c, p_value=float(p))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


@torch.no_grad()
def model_cost(model, size=512, runs=30):
    """Parameters (M), GFLOPs for one 3 x size x size image, mean GPU latency (ms, batch 1, AMP)."""
    dev = next(model.parameters()).device
    model.eval()
    x = torch.randn(1, 3, size, size, device=dev)
    gflops = float("nan")
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc:
            model(x)
        gflops = fc.get_total_flops() / 1e9
    except Exception:
        pass
    with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
        for _ in range(5):
            model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
    return dict(params_M=sum(p.numel() for p in model.parameters()) / 1e6, gflops=gflops,
                latency_ms=(time.perf_counter() - t0) / runs * 1000)
