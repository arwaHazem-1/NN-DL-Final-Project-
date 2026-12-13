"""Draw block diagrams (with layer output sizes) of Arch6 and the improved model for the report.

Run:  python src/plot_architecture.py
Writes report/figures/arch6_diagram.png and report/figures/improved_diagram.png.

The shapes below are calculated from paper_cnn, not measured by TensorFlow:
valid 3x3 conv, stride 1, reduces H and W by 2; 2x2 max-pool with stride 2
integer-divides H and W by 2.
    64 -> 62 -> 31 -> 29 -> 14 -> 12 -> 6, then 6*6*64 = 2304.
Reading guide: explanations/focus/02_plot_architecture_py.md
               explanations/focus/03_arch6_diagram.md
               explanations/focus/04_improved_diagram.md
"""
import matplotlib
# Agg draws to a file and does not need a window. Must be set before pyplot is used.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import config

# Each tuple is (text inside the box, tensor shape under the box, fill colour).
# Colours: grey = no weights, blue = conv+ReLU, orange = pool, green = dense, red = classes.
# The last box is the BRAIN head (4-way softmax), not the paper's 1-way sigmoid.
ARCH6 = [
    ("Input", "64x64x1", "#e8e8e8"),
    ("Conv 3x3, 64\nReLU", "62x62x64", "#9ecae1"),
    ("MaxPool 2x2", "31x31x64", "#fdd0a2"),
    ("Conv 3x3, 64\nReLU", "29x29x64", "#9ecae1"),
    ("MaxPool 2x2", "14x14x64", "#fdd0a2"),
    ("Conv 3x3, 64\nReLU", "12x12x64", "#9ecae1"),
    ("MaxPool 2x2", "6x6x64", "#fdd0a2"),
    ("Flatten", "2304", "#e8e8e8"),
    ("Dense 64\nReLU", "64", "#a1d99b"),
    ("Dense 4\nSoftmax", "4", "#fc9272"),
]
# Selected bonus (arch6_aug): one extra box, same shapes after it, still 222,276 params.
# ARCH6[1:] drops the Input tuple so it is not drawn twice.
IMPROVED = [
    ("Input", "64x64x1", "#e8e8e8"),
    ("Augment (train only)\nflip/rot/zoom", "64x64x1", "#dadaeb"),
] + ARCH6[1:]


def draw(blocks, title, out):
    """Lay `blocks` in a left-to-right row and save a PNG at `out`.

    Box i starts at x = i*1.4, is 1.15 wide and 1.1 tall, bottom at y=0.35.
    The name is centred in the box (x+0.575, y=0.9). The shape sits under it at y=0.12.
    An arrow fills the 0.25 gap between box i's right side and box i+1's left side.
    Figure width grows with the number of boxes (10 for Arch6, 11 for the bonus).
    """
    n = len(blocks)
    fig, ax = plt.subplots(figsize=(1.45 * n, 2.6))
    for i, (name, shape, color) in enumerate(blocks):
        x = i * 1.4
        ax.add_patch(FancyBboxPatch((x, 0.35), 1.15, 1.1, boxstyle="round,pad=0.03",
                                    fc=color, ec="#333", lw=1))
        ax.text(x + 0.575, 0.9, name, ha="center", va="center", fontsize=8.5)
        ax.text(x + 0.575, 0.12, shape, ha="center", va="center", fontsize=8, color="#444")
        if i < n - 1:
            # xy is the arrow head (next box). xytext is the tail (this box).
            ax.annotate("", xy=(x + 1.4, 0.9), xytext=(x + 1.18, 0.9),
                        arrowprops=dict(arrowstyle="->", lw=1))
    ax.set_xlim(-0.1, n * 1.4)
    ax.set_ylim(-0.1, 1.75)
    ax.axis("off")
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    # Runs only as a script. Training does not import this file.
    out = config.ROOT / "report" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    draw(ARCH6, "Paper model Arch6 (\"64x64x64\") adapted to 4 classes - 222,276 parameters "
         "(output sizes under each block)", out / "arch6_diagram.png")
    draw(IMPROVED, "Improved model (bonus) = Arch6 + data augmentation, chosen on the validation set - same 222,276 parameters",
         out / "improved_diagram.png")
    print("saved to", out)
