"""Train ONE model on ONE dataset with ONE seed.

Examples
    python src/train.py --model arch6 --dataset brain                # paper model, validation only
    python src/train.py --model arch6 --dataset brain --test         # final run: also test set
    python src/train.py --model mlp   --dataset brain --test         # baseline
    python src/train.py --model arch6 --epochs 5 --lr 0.0005         # live change in the discussion

Outputs go to results/<dataset>/<model>_s<seed>/ :
    model.keras, history.csv, curves.png, val_metrics.json, [test_metrics.json, confusion_test.png]
"""
import argparse
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # hide TensorFlow C++ info/warnings

import pandas as pd
import tensorflow as tf

import config
from data import load_arrays
from evaluate import (compute_metrics, inference_time, model_size_mb, plot_confusion, plot_curves,
                      probs_to_labels, save_json)
from models import build_model


def set_seed(seed):
    """Fix Python, NumPy and TensorFlow seeds and make TF ops deterministic."""
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="brain", choices=list(config.DATASETS))
    ap.add_argument("--model", default="arch6")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    ap.add_argument("--img-size", type=int, default=config.IMG_SIZE)
    ap.add_argument("--test", action="store_true", help="evaluate on the test set (final runs only)")
    ap.add_argument("--tag", default="", help="suffix for the output folder")
    args = ap.parse_args(argv)

    set_seed(args.seed)
    classes = config.DATASETS[args.dataset]["classes"]
    data = load_arrays(args.dataset, args.img_size, config.GRAYSCALE)
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = data["train"], data["val"], data["test"]
    print(f"train {X_tr.shape}  val {X_va.shape}  test {X_te.shape}")

    model = build_model(args.model, X_tr.shape[1:], len(classes), args.lr)
    model.summary()

    run = f"{args.model}_s{args.seed}" + (f"_{args.tag}" if args.tag else "")
    out = config.RESULTS_DIR / args.dataset / run
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    hist = model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=args.epochs,
                     batch_size=args.batch_size, shuffle=True, verbose=2)
    train_time = time.time() - t0

    # weights after the last epoch are used (as in the paper, no early stopping)
    model.save(out / "model.keras")
    pd.DataFrame(hist.history).rename_axis("epoch").to_csv(out / "history.csv")
    plot_curves(hist.history, out / "curves.png", f"{args.model} ({args.dataset})")

    info = {"model": args.model, "dataset": args.dataset, "seed": args.seed,
            "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
            "img_size": args.img_size, "params": int(model.count_params()),
            "train_time_s": round(train_time, 1),
            "model_size_mb": round(model_size_mb(out / "model.keras"), 3)}

    val = compute_metrics(y_va, probs_to_labels(model.predict(X_va, verbose=0)), classes)
    save_json({**info, **val}, out / "val_metrics.json")
    print(f"[{run}] VAL accuracy={val['accuracy']:.4f} macro-F1={val['macro_f1']:.4f}")

    if args.test:
        test = compute_metrics(y_te, probs_to_labels(model.predict(X_te, verbose=0)), classes)
        test["inference_time_s"] = inference_time(model, X_te[0])
        save_json({**info, **test}, out / "test_metrics.json")
        plot_confusion(test["confusion_matrix"], classes, out / "confusion_test.png",
                       f"{args.model} - test set")
        (out / "classification_report_test.txt").write_text(test["report"])
        print(f"[{run}] TEST accuracy={test['accuracy']:.4f} macro-F1={test['macro_f1']:.4f}")
        print(test["report"])


if __name__ == "__main__":
    sys.exit(main())
