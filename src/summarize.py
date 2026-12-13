"""Collect every run in results/ into the tables and figures used in the report.

Writes results/summary/*.md (Markdown tables) and results/summary/*.png (figures).
Missing runs are skipped, so it can be run at any time.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import config

OUT = config.RESULTS_DIR / "summary"

# The paper's reported results for its best model (64x64x64 = Arch6) on the malaria data:
# mean of the 5 folds of Table 2 (accuracy also given in the abstract / Table 3).
PAPER_ARCH6 = {"accuracy": 0.9772, "macro_precision": None, "macro_recall": None,
               "macro_f1": None, "binary_recall": 0.9650, "binary_precision": 0.9904,
               "binary_f1": 0.9775, "binary_specificity": 0.9901,
               "inference_time_s": 0.0038254}
# The paper's Table 3: mean accuracy of the 6 architectures (5-fold CV, malaria)
PAPER_TABLE3 = {"arch1": 0.9728, "arch2": 0.9747, "arch3": 0.9755,
                "arch4": 0.9735, "arch5": 0.9724, "arch6": 0.9772}
ARCH_NAMES = {"arch1": "32x32", "arch2": "32x32x32", "arch3": "48x48",
              "arch4": "48x48x48", "arch5": "64x64", "arch6": "64x64x64"}


def load(dataset, run, split):
    f = config.RESULTS_DIR / dataset / run / f"{split}_metrics.json"
    return json.loads(f.read_text()) if f.exists() else None


def pct(x):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.2f}"


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def paper_grid():
    rows = []
    for a, name in ARCH_NAMES.items():
        m = load("brain", f"{a}_s42", "val") or load("brain", f"{a}_s42_final", "val")
        if m:
            rows.append({"Architecture": f"{a} ({name})", "Params": f"{m['params']:,}",
                         "Size (MB)": m["model_size_mb"],
                         "Paper acc. (malaria, CV)": pct(PAPER_TABLE3[a]),
                         "Our val acc. (brain)": pct(m["accuracy"]),
                         "Our val macro-F1": pct(m["macro_f1"])})
    if not rows:
        return
    df = pd.DataFrame(rows)
    (OUT / "paper_grid_val.md").write_text(md_table(df))
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(df))
    ax.bar(x - 0.2, [float(v) for v in df["Paper acc. (malaria, CV)"]], 0.4, label="paper (malaria)")
    ax.bar(x + 0.2, [float(v) for v in df["Our val acc. (brain)"]], 0.4, label="ours (brain MRI, val)")
    ax.set_xticks(x, [ARCH_NAMES[a] for a in ARCH_NAMES][:len(df)], rotation=20)
    ax.set(ylabel="accuracy (%)", ylim=(50, 100), title="The paper's six architectures")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "paper_grid_val.png", dpi=150)
    plt.close(fig)


def selection():
    labels = {"arch6": "Arch6 (original)", "arch6_aug": "+ augmentation only",
              "improved_nobn": "+ aug + dropout (no BN)", "improved_nodrop": "+ aug + BN (no dropout)",
              "improved_noaug": "+ BN + dropout (no aug)", "improved": "+ aug + BN + dropout (all)"}
    rows = []
    for run, lab in labels.items():
        m = load("brain", f"{run}_s42", "val") or load("brain", f"{run}_s42_final", "val")
        if m:
            rows.append({"Variant (seed 42)": lab, "Val acc.": pct(m["accuracy"]),
                         "Val macro-F1": pct(m["macro_f1"])})
    if rows:
        (OUT / "bonus_selection_val.md").write_text(md_table(pd.DataFrame(rows)))


def final(dataset, models):
    rows, per_seed = [], []
    keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_specificity"]
    for m in models:
        runs = [load(dataset, f"{m}_s{s}_final", "test") for s in config.SEEDS]
        runs = [r for r in runs if r]
        if not runs:
            continue
        for s, r in zip(config.SEEDS, runs):
            per_seed.append({"Model": m, "Seed": s, **{k: pct(r[k]) for k in keys}})
        row = {"Model": m, "Runs": len(runs)}
        for k in keys + (["binary_recall", "binary_specificity", "binary_precision", "binary_f1"]
                         if dataset == "malaria" else []):
            v = np.array([r[k] for r in runs])
            row[k] = f"{100 * v.mean():.2f} ± {100 * v.std():.2f}"
        row["params"] = f"{runs[0]['params']:,}"
        row["size_MB"] = runs[0]["model_size_mb"]
        row["ms/image"] = f"{1000 * np.mean([r['inference_time_s'] for r in runs]):.2f}"
        rows.append(row)
    if rows:
        (OUT / f"final_test_{dataset}.md").write_text(
            md_table(pd.DataFrame(rows)) + "\n\nPer seed:\n\n" + md_table(pd.DataFrame(per_seed)))


def per_class(dataset, models, seed=42):
    blocks = []
    for m in models:
        r = load(dataset, f"{m}_s{seed}_final", "test")
        if not r:
            continue
        rows = [{"Class": c, "Precision": pct(v["precision"]), "Recall": pct(v["recall"]),
                 "F1": pct(v["f1"]), "Specificity": pct(v["specificity"]), "Support": v["support"]}
                for c, v in r["per_class"].items()]
        blocks.append(f"### {m} (seed {seed}, test accuracy {pct(r['accuracy'])}%)\n\n"
                      + md_table(pd.DataFrame(rows)))
    if blocks:
        (OUT / f"per_class_{dataset}.md").write_text("\n\n".join(blocks))


def curves(dataset, models, seed=42):
    hs = {}
    for m in models:
        f = config.RESULTS_DIR / dataset / f"{m}_s{seed}_final" / "history.csv"
        if f.exists():
            hs[m] = pd.read_csv(f)
    if not hs:
        return
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for i, (m, h) in enumerate(hs.items()):
        c = f"C{i}"
        ep = h.index + 1
        ax[0].plot(ep, h.accuracy, c, label=f"{m} train")
        ax[0].plot(ep, h.val_accuracy, c, ls="--", label=f"{m} val")
        ax[1].plot(ep, h.loss, c, label=f"{m} train")
        ax[1].plot(ep, h.val_loss, c, ls="--", label=f"{m} val")
    ax[0].set(title="Accuracy", xlabel="epoch")
    ax[1].set(title="Loss", xlabel="epoch", ylim=(0, 1.2))
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle(f"Training (solid) vs validation (dashed) - {dataset}, seed {seed}")
    fig.tight_layout()
    fig.savefig(OUT / f"curves_{dataset}.png", dpi=150)
    plt.close(fig)


def confusions(dataset, models, seed=42):
    rs = {m: load(dataset, f"{m}_s{seed}_final", "test") for m in models}
    rs = {m: r for m, r in rs.items() if r}
    if not rs:
        return
    classes = config.DATASETS[dataset]["classes"]
    fig, ax = plt.subplots(1, len(rs), figsize=(5.2 * len(rs), 4.4))
    ax = np.atleast_1d(ax)
    for a, (m, r) in zip(ax, rs.items()):
        sns.heatmap(np.array(r["confusion_matrix"]), annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=classes, yticklabels=classes, ax=a)
        a.set(title=f"{m} (acc {pct(r['accuracy'])}%)", xlabel="Predicted", ylabel="True")
    fig.tight_layout()
    fig.savefig(OUT / f"confusion_{dataset}.png", dpi=150)
    plt.close(fig)


def main_table():
    """One table: the paper's result, our implementation, our baseline (and bonus), test sets."""
    rows = [{"Source": "Paper (malaria, 2 classes, 5-fold CV)", "Model": "Arch6 64x64x64",
             "Accuracy": pct(PAPER_ARCH6["accuracy"]), "Precision": pct(PAPER_ARCH6["binary_precision"]),
             "Recall": pct(PAPER_ARCH6["binary_recall"]), "F1": pct(PAPER_ARCH6["binary_f1"]),
             "Specificity": pct(PAPER_ARCH6["binary_specificity"]), "Seeds": "-"}]
    plan = [("brain", "Ours: brain MRI (4 classes, test)", [("arch6", "Arch6 (paper model)"),
             ("mlp", "MLP baseline"), ("arch6_aug", "Arch6 + augmentation (bonus)")]),
            ("malaria", "Ours: paper's malaria data (test)", [("arch6", "Arch6 (paper model)"),
             ("arch6_aug", "Arch6 + augmentation (bonus)")]),
            ("arabic", "Ours: Arabic letters AHCD (28 classes, test)", [("arch6", "Arch6 (paper model)"),
             ("mlp", "MLP baseline"), ("arch6_aug_noflip", "Arch6 + augmentation, no flip (bonus)")])]
    for ds, src, models in plan:
        binary = ds == "malaria"
        for m, label in models:
            runs = [r for r in (load(ds, f"{m}_s{s}_final", "test") for s in config.SEEDS) if r]
            if not runs:
                continue
            def ms(k):
                v = np.array([r[k] for r in runs])
                return f"{100 * v.mean():.2f} ± {100 * v.std():.2f}" if len(v) > 1 else pct(v[0])
            pre = "binary_" if binary else "macro_"
            rows.append({"Source": src, "Model": label, "Accuracy": ms("accuracy"),
                         "Precision": ms(pre + "precision"), "Recall": ms(pre + "recall"),
                         "F1": ms(pre + "f1"), "Specificity": ms(pre + "specificity"),
                         "Seeds": len(runs)})
    note = ("\n\nBrain MRI and Arabic: macro averages over classes. Malaria (and the paper): "
            "positive class = parasitized. Mean ± std over the seeds listed (42, 7, 2024).")
    (OUT / "main_results.md").write_text(md_table(pd.DataFrame(rows)) + note)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    paper_grid()
    selection()
    main_table()
    for ds, ms in [("brain", ["arch6", "mlp", "arch6_aug"]), ("malaria", ["arch6", "arch6_aug"]),
                   ("arabic", ["arch6", "mlp", "arch6_aug_noflip"])]:
        final(ds, ms)
        per_class(ds, ms)
        curves(ds, ms)
        confusions(ds, ms)
    for f in sorted(OUT.glob("*.md")):
        print(f"\n===== {f.name}\n{f.read_text()}")
