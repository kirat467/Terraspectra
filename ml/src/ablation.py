"""Ablation: which model family earns its complexity on the simulated patches?

Same patches, same block split, same standardisation and the same oversampling of rare classes in TRAIN only for every model.
Test blocks are used once at the end. Learned models are run with several seeds, so the spread is visible.

  NDVI only            logistic regression on the centre pixel's NDVI
  3 band indices       logistic regression on NDVI, red edge position and NDII of the centre pixel
  PCA spectrum         logistic regression on the centre pixel's 20 standardised PCA components
  3D-CNN               model_3dcnn.Crop3DCNN (3.7 thousand parameters)
  ViT                  model_vit.CropViT, one token per spectral component (20 tokens of the 81 patch values; about 1.5 million parameters)
  Hybrid CNN + ViT     model_hybrid.HybridCNNViT (22 thousand parameters)

Output: docs/ablation.json and docs/figures/ablation.png.   python ml/src/ablation.py --seeds 3
"""
import argparse
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "src"))
sys.path.insert(0, str(ROOT / "data"))
from train_on_scenes import baseline_scores, load_patches, oversample, per_class_report, standardise, to_cnn  # noqa: E402

CLASSES = ["healthy", "early_stress", "visible_stress"]


def macro_f1(report):
    return float(np.mean([v["f1"] for v in report["per_class"].values()]))


def summarise(report):
    pc = report["per_class"]
    return {"accuracy": report["accuracy"], "macro_f1": round(macro_f1(report), 3), "early_recall": pc["early_stress"]["recall"], "visible_recall": pc["visible_stress"]["recall"],
            "early_precision": pc["early_stress"]["precision"], "visible_precision": pc["visible_stress"]["precision"]}


def logistic(Ftr, ytr, Fte):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(Ftr)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Ftr), ytr)
    return clf.predict(sc.transform(Fte))


def train_torch(make_model, make_input, Xtr, ytr, Xva, yva, seed, epochs=40, lr=0.003):
    import torch
    from torch.utils.data import TensorDataset
    from train_3dcnn import train_model

    torch.manual_seed(seed)
    ds = lambda X, y: TensorDataset(torch.from_numpy(make_input(X)), torch.from_numpy(y))
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        return train_model(make_model(), ds(Xtr, ytr), epochs=epochs, batch_size=64, lr=lr, validation_dataset=ds(Xva, yva), patience=6, checkpoint_path=str(Path(tmp) / "c.pth"), seed=seed)


def predict_torch(model, make_input, X):
    import torch

    model.eval().cpu()
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(make_input(X[i:i + 256]))).argmax(1).numpy() for i in range(0, len(X), 256)])


def run(patches, scenes, seeds=3, augment_copies=0):
    from model_3dcnn import Crop3DCNN
    from model_hybrid import HybridCNNViT
    from model_vit import CropViT

    P = load_patches(patches)
    tr, va, te = (P["split"] == k for k in range(3))
    (mean, std), (Xtr, Xva, Xte) = standardise(P["X"][tr], P["X"][va], P["X"][te])
    ytr, yva, yte = P["y"][tr], P["y"][va], P["y"][te]
    Xtr_b, ytr_b = oversample(Xtr, ytr)
    if augment_copies:
        from augment import augment
        Xtr_b, ytr_b = augment(Xtr_b, ytr_b, copies=augment_copies)
    results = {}

    # classical baselines on the centre pixel
    cen = lambda X: X[:, X.shape[1] // 2, X.shape[2] // 2, :]
    results["PCA spectrum (logistic regression)"] = [summarise(per_class_report(yte, logistic(cen(Xtr_b), ytr_b, cen(Xte))))]
    idx = baseline_scores(P, scenes, tr, te)                                     # indices for every patch, computed from the raw spectra
    F = np.column_stack([idx["ndvi"], idx["red_edge"], idx["ndii"]])
    # for the index models, repeat the same oversampling rule on the index features
    Ftr_b, ytr_i = oversample(F[tr][:, None, None, :], ytr)
    results["3 band indices (logistic regression)"] = [summarise(per_class_report(yte, logistic(Ftr_b[:, 0, 0, :], ytr_i, F[te])))]
    results["NDVI only (logistic regression)"] = [summarise(per_class_report(yte, logistic(Ftr_b[:, 0, 0, :1], ytr_i, F[te][:, :1])))]

    tokens = lambda X: np.ascontiguousarray(X.reshape(len(X), -1, X.shape[-1]).transpose(0, 2, 1))        # (N, 20, 81): bands grouped into tokens
    specs = {"3D-CNN": (lambda: Crop3DCNN(3), to_cnn, 0.003), "ViT": (lambda: CropViT(81, 3), tokens, 0.001), "Hybrid CNN + ViT": (lambda: HybridCNNViT(3), to_cnn, 0.003)}
    for name, (mk, inp, lr) in specs.items():
        runs = []
        for seed in range(seeds):
            model = train_torch(mk, inp, Xtr_b, ytr_b, Xva, yva, seed, lr=lr)
            runs.append(summarise(per_class_report(yte, predict_torch(model, inp, Xte))))
        results[name] = runs
    return {"test_patches": [int((yte == c).sum()) for c in range(3)], "seeds": seeds, "augment_copies": augment_copies, "results": results}


def aggregate(raw):
    out = {}
    for name, runs in raw["results"].items():
        out[name] = {k: {"mean": round(float(np.mean([r[k] for r in runs])), 3), "sd": round(float(np.std([r[k] for r in runs])), 3)} for k in runs[0]}
        out[name]["runs"] = len(runs)
    return out


def chart(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(summary)
    fig, ax = plt.subplots(1, 2, figsize=(11, 0.55 * len(names) + 1.8), dpi=150, sharey=True)
    for a, key, title, col in ((ax[0], "macro_f1", "Macro F1 (all three classes)", "#2a78d6"), (ax[1], "visible_recall", "Visible-stress recall", "#eb6834")):
        m = [summary[n][key]["mean"] for n in names]
        s = [summary[n][key]["sd"] for n in names]
        a.barh(range(len(names)), m, xerr=s, color=col, height=0.6, ecolor="#26302a", capsize=3)
        for i, (v, e) in enumerate(zip(m, s)):
            a.text(min(v + e + 0.02, 0.9), i, f"{v:.2f}", va="center", fontsize=9, color="#26302a")
        a.set_xlim(0, 1.05); a.set_title(title, fontsize=10, loc="left"); a.spines[["top", "right"]].set_visible(False); a.grid(axis="x", alpha=.25)
    ax[0].set_yticks(range(len(names))); ax[0].set_yticklabels(names); ax[0].invert_yaxis()
    fig.tight_layout(); fig.savefig(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--patches", default=str(ROOT / "data" / "generated" / "patches.npz"))
    ap.add_argument("--scenes", default=str(ROOT / "data" / "generated" / "scenes.h5"))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--augment-copies", type=int, default=0)
    ap.add_argument("--out-json", default=str(ROOT / "docs" / "ablation.json"))
    ap.add_argument("--out-png", default=str(ROOT / "docs" / "figures" / "ablation.png"))
    a = ap.parse_args()
    raw = run(a.patches, a.scenes, a.seeds, a.augment_copies)
    summary = aggregate(raw)
    Path(a.out_png).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps({"test_patches_per_class": raw["test_patches"], "seeds": raw["seeds"], "augment_copies": raw["augment_copies"], "summary": summary, "raw": raw["results"]}, indent=2))
    chart(summary, a.out_png)
    for n, s in summary.items():
        print(f"{n:38s} macro F1 {s['macro_f1']['mean']:.3f} +/- {s['macro_f1']['sd']:.3f}   early recall {s['early_recall']['mean']:.2f}   visible recall {s['visible_recall']['mean']:.2f} +/- {s['visible_recall']['sd']:.2f}   accuracy {s['accuracy']['mean']:.3f}")


if __name__ == "__main__":
    main()
