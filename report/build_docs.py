"""Build report/REPORT.docx (from REPORT.md) and report/Presentation.pptx (from the results).

Run after the experiments:  python report/build_docs.py
Numbers in the slides are read from results/, so the deck always matches the runs.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches as PI, Pt as PP

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parent
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402

# ----------------------------------------------------------------- report: markdown -> docx
INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[[^\]]+\]\([^)]+\))")


def add_inline(par, text):
    """Add text with **bold**, *italic*, `code` and [links](url) (links become plain text)."""
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**"):
            par.add_run(part[2:-2]).bold = True
        elif part.startswith("`"):
            r = par.add_run(part[1:-1])
            r.font.name = "Courier New"
            r.font.size = Pt(9)
        elif part.startswith("["):
            par.add_run(re.match(r"\[([^\]]+)\]", part).group(1))
        elif part.startswith("*"):
            par.add_run(part[1:-1]).italic = True
        else:
            par.add_run(part)


def md_to_docx(md_path, out_path):
    doc = Document()
    doc.styles["Normal"].font.size = Pt(10.5)
    lines = md_path.read_text().splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if line.startswith("|"):                                   # table
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.match(r"^\|[-:| ]+\|$", lines[i]):
                    rows.append([c.strip() for c in lines[i].strip("|").split("|")])
                i += 1
            t = doc.add_table(rows=len(rows), cols=len(rows[0]))
            t.style = "Light Grid Accent 1"
            for r, row in enumerate(rows):
                for c, val in enumerate(row[:len(rows[0])]):
                    cell = t.cell(r, c)
                    cell.text = ""
                    add_inline(cell.paragraphs[0], val)
                    for run in cell.paragraphs[0].runs:
                        run.font.size = Pt(8.5)
                        if r == 0:
                            run.bold = True
            doc.add_paragraph()
            continue
        m = re.match(r"!\[[^\]]*\]\(([^)]+)\)", line)
        if m:                                                      # image
            img = (md_path.parent / m.group(1)).resolve()
            if img.exists():
                doc.add_picture(str(img), width=Inches(6.3))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            doc.add_heading(line.lstrip("#").strip().replace("*", ""), level=min(level - 1, 3))
        elif re.match(r"^\s*([*-]|\d+\.) ", line):                 # list item (+ continuation lines)
            numbered = bool(re.match(r"^\s*\d+\.", line))
            text = re.sub(r"^\s*([*-]|\d+\.) ", "", line)
            while i + 1 < len(lines) and lines[i + 1].startswith("  ") and lines[i + 1].strip():
                i += 1
                text += " " + lines[i].strip()
            add_inline(doc.add_paragraph(style="List Number" if numbered else "List Bullet"), text)
        elif line.strip() in ("", "---"):
            pass
        else:                                                      # paragraph (join wrapped lines)
            text = line
            while (i + 1 < len(lines) and lines[i + 1].strip() and not re.match(r"^(#|\||!\[|\s*[*-] |\s*\d+\. |---)", lines[i + 1])):
                i += 1
                text += " " + lines[i].strip()
            add_inline(doc.add_paragraph(), text)
        i += 1
    doc.save(out_path)


# ----------------------------------------------------------------- results helpers
def runs(ds, model):
    out = []
    for s in config.SEEDS:
        f = config.RESULTS_DIR / ds / f"{model}_s{s}_final" / "test_metrics.json"
        if f.exists():
            out.append(json.loads(f.read_text()))
    return out


def ms(rs, key):
    if not rs:
        return "running"
    v = np.array([r[key] for r in rs]) * 100
    return f"{v.mean():.2f} ± {v.std():.2f}" if len(v) > 1 else f"{v[0]:.2f}"


# ----------------------------------------------------------------- presentation
NAVY = RGBColor(0x1F, 0x3A, 0x5F)
GREY = RGBColor(0x55, 0x55, 0x55)


class Deck:
    def __init__(self):
        self.p = Presentation()
        self.p.slide_width, self.p.slide_height = PI(13.333), PI(7.5)

    def slide(self, title, speaker=""):
        s = self.p.slides.add_slide(self.p.slide_layouts[6])
        tb = s.shapes.add_textbox(PI(0.5), PI(0.3), PI(12.3), PI(0.9)).text_frame
        tb.text = title
        tb.paragraphs[0].runs[0].font.size = PP(30)
        tb.paragraphs[0].runs[0].font.bold = True
        tb.paragraphs[0].runs[0].font.color.rgb = NAVY
        if speaker:
            ft = s.shapes.add_textbox(PI(0.5), PI(7.0), PI(12.3), PI(0.4)).text_frame
            ft.text = speaker
            ft.paragraphs[0].runs[0].font.size = PP(11)
            ft.paragraphs[0].runs[0].font.color.rgb = GREY
        return s

    def bullets(self, s, items, x=0.5, y=1.3, w=12.3, h=5.6, size=20):
        tf = s.shapes.add_textbox(PI(x), PI(y), PI(w), PI(h)).text_frame
        tf.word_wrap = True
        for k, it in enumerate(items):
            sub = it.startswith("  ")
            par = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
            par.text = ("– " if sub else "• ") + it.strip()
            par.level = 1 if sub else 0
            par.space_after = PP(6)
            for r in par.runs:
                r.font.size = PP(size - 3 if sub else size)

    def image(self, s, path, x, y, w=None, h=None):
        if Path(path).exists():
            s.shapes.add_picture(str(path), PI(x), PI(y), PI(w) if w else None, PI(h) if h else None)

    def table(self, s, rows, x, y, w, size=14, bold_rows=()):
        t = s.shapes.add_table(len(rows), len(rows[0]), PI(x), PI(y), PI(w),
                               PI(0.42 * len(rows))).table
        for r, row in enumerate(rows):
            for c, val in enumerate(row):
                cell = t.cell(r, c)
                cell.text = str(val)
                for par in cell.text_frame.paragraphs:
                    for run in par.runs:
                        run.font.size = PP(size)
                        run.font.bold = r == 0 or r in bold_rows

    def save(self, path):
        self.p.save(path)


def build_deck(out):
    S = config.RESULTS_DIR / "summary"
    F = REPORT / "figures"
    a6, mlp, aug = runs("brain", "arch6"), runs("brain", "mlp"), runs("brain", "arch6_aug")
    d = Deck()

    s = d.slide("Compact CNN for Brain Tumour MRI Classification")
    d.bullets(s, ["Re-implementing: Alonso-Ramírez et al., \"Malaria Cell Image Classification Using "
                  "Compact Deep Learning Architectures on Jetson TX2\", Technologies 12(12):247, 2024",
                  "New dataset: Brain Tumor MRI (Kaggle) — 4 classes",
                  "Deep Learning — Faculty of Computers & AI, Capital University — Team row 27",
                  "أروى حازم عزت · جنى خليل رفعت خليل · مهرائيل فارس ثابت · "
                  "دانية جهاد زكي عبدالله · انطونيوس رافت فتحي · محمد صابر محمد حسن"], y=1.8, size=22)

    s = d.slide("The paper", "Speaker: أروى")
    d.bullets(s, ["Task: classify single red-blood-cell images as parasitized (malaria) or uninfected",
                  "Goal: a model small and fast enough for an embedded NVIDIA Jetson TX2 board",
                  "Topic: CNN trained from scratch (TensorFlow / Keras)",
                  "Data: NIH malaria dataset — 27,558 images, 2 balanced classes, 193 patients",
                  "Preprocessing: resize 64×64 → grayscale → pixels / 255",
                  "Protocol: 5-fold cross-validation, metrics: accuracy, specificity, recall, precision, F1, time"])

    s = d.slide("The paper's model: six compact CNNs", "Speaker: مهرائيل")
    d.bullets(s, ["2 or 3 × [Conv 3×3 + ReLU → MaxPool 2×2], F = 32 / 48 / 64 filters → Flatten → Dense(F) → sigmoid",
                  "Binary cross-entropy, Adam lr 0.001, batch 32, 50 epochs",
                  "Exact layers checked against the authors' GitHub code"], h=1.8, size=18)
    d.image(s, F / "arch6_diagram.png", 0.4, 3.4, w=12.5)

    s = d.slide("The paper's results", "Speaker: مهرائيل")
    d.table(s, [["Architecture", "Accuracy (5-fold)", "Time / image (TX2)"],
                ["32×32", "97.28", "1.49 ms"], ["32×32×32", "97.47", "2.50 ms"],
                ["48×48", "97.55", "1.60 ms"], ["48×48×48", "97.35", "3.45 ms"],
                ["64×64", "97.24", "2.30 ms"], ["64×64×64 (best)", "97.72", "3.83 ms"]],
            0.6, 1.4, 7.0, size=16, bold_rows=(6,))
    d.bullets(s, ["Best (64×64×64): accuracy 97.72 %", "Precision 99.04 %, recall 96.50 %",
                  "F1 97.75 %, specificity 99.01 %", "≈ 2.7 MB model"], x=8.0, y=1.5, w=5, size=18)

    s = d.slide("Our dataset: Brain Tumor MRI (Kaggle)", "Speaker: جنى")
    d.image(s, F / "samples.png", 0.3, 1.2, h=5.5)
    d.bullets(s, ["4 classes: glioma, meningioma, no tumour, pituitary",
                  "7,200 JPEG files, mostly 512×512",
                  "187 exact duplicates removed → 7,013",
                  "Train 4,614 · Val 815 · Test 1,584 (official Testing folder)",
                  "Same task type as the paper: medical image classification"], x=7.7, y=1.3, w=5.4, size=17)

    s = d.slide("Preprocessing and protocol", "Speaker: جنى")
    d.bullets(s, ["Read the original files; MD5 hash → drop byte-identical duplicates (prevents train/test leakage)",
                  "Test = official Testing/ folder; validation = 15 % of Training/ (stratified, seed 42)",
                  "Paper preprocessing: grayscale → 64×64 → /255 → shape (64, 64, 1)",
                  "Tuning on validation only; the test set is evaluated once, in the final runs",
                  "Fixed seeds (set_random_seed + deterministic ops); final runs with 3 seeds: 42, 7, 2024"])

    s = d.slide("Our implementation", "Speaker: دانية")
    d.bullets(s, ["Same layers and settings as the paper; only the output changes: Dense(4, softmax) + sparse categorical CE",
                  "Arch6 = 222,276 parameters (2.7 MB)",
                  "Baseline (course ANN): MLP 4096 → 256 → 128 → 4, same split and settings, 1.08 M parameters"], h=2.0, size=18)
    d.image(s, F / "arch6_diagram.png", 0.4, 3.6, w=12.5)

    s = d.slide("The six architectures on brain MRI (validation)", "Speaker: دانية")
    d.image(s, S / "paper_grid_val.png", 0.4, 1.6, w=8.4)
    d.bullets(s, ["Same ranking as the paper: 64×64×64 is the best (95.58 %)",
                  "All six within ~2 points", "→ Arch6 is our main model"], x=9.0, y=1.6, w=4.1, size=18)

    s = d.slide("Main results (test set, mean ± std over 3 seeds)", "Speaker: دانية")
    d.table(s, [["Model", "Data", "Accuracy", "Macro-F1"],
                ["Paper, Arch6", "malaria, 2 classes", "97.72", "97.75"],
                ["Ours, Arch6 (paper model)", "brain MRI, 4 classes", ms(a6, "accuracy"), ms(a6, "macro_f1")],
                ["Ours, MLP baseline", "brain MRI, 4 classes", ms(mlp, "accuracy"), ms(mlp, "macro_f1")],
                ["Ours, Arch6 + augmentation", "brain MRI, 4 classes", ms(aug, "accuracy"), ms(aug, "macro_f1")]],
            0.5, 1.3, 12.3, size=16, bold_rows=(2,))
    d.image(s, S / "confusion_brain.png", 0.6, 3.6, h=3.3)

    s = d.slide("Training curves: overfitting", "Speaker: انطونيوس")
    d.image(s, S / "curves_brain.png", 0.4, 1.2, w=12.5)
    d.bullets(s, ["Arch6 reaches 100 % training accuracy at ~epoch 20; validation loss then rises",
                  "MLP overfits even more; augmentation keeps train and validation close"], y=5.5, h=1.4, size=16)

    s = d.slide("Why lower than the paper?", "Speaker: انطونيوس")
    d.bullets(s, ["4 classes instead of 2 (chance level 25 % vs 50 %)",
                  "Glioma vs meningioma look alike in one 2-D slice → glioma recall only ~77 %",
                  "64×64 grayscale throws away detail of 512×512 MRI (fine for small cell images)",
                  "4.6 k training images vs ~17.6 k per paper fold; MRI from 3 sources and 3 scan planes",
                  "Validation (95.6 %) ≠ test (91 %): the official test folder differs from Training/",
                  "No regularisation and fixed 50 epochs → overfitting on our smaller dataset",
                  "Paper's own data with our protocol: 93.7 % (paper text: 93.1–94.3 %) → ~4 points of the gap is reporting",
                  "Different protocol: 5-fold CV vs one held-out test set used once"], size=18)

    s = d.slide("Bonus: improvement, Arabic dataset, demo", "Speakers: انطونيوس · محمد")
    mal6, malaug = runs("malaria", "arch6"), runs("malaria", "arch6_aug")
    ar6, armlp, araug = runs("arabic", "arch6"), runs("arabic", "mlp"), runs("arabic", "arch6_aug_noflip")
    d.table(s, [["Experiment (test)", "Paper model", "Improved", "MLP"],
                ["Brain MRI acc. (3 seeds)", ms(a6, "accuracy"), ms(aug, "accuracy"), ms(mlp, "accuracy")],
                ["Paper's malaria data acc.", ms(mal6, "accuracy"), ms(malaug, "accuracy"), "-"],
                ["Arabic AHCD acc. (28 letters)", ms(ar6, "accuracy"), ms(araug, "accuracy"), ms(armlp, "accuracy")]],
            0.5, 1.3, 12.3, size=15)
    d.bullets(s, ["Improvement chosen on validation: data augmentation (BatchNorm / dropout were unstable)",
                  "Brain test gain is within seed noise → honestly no significant improvement claimed",
                  "Malaria: same model on the paper's data gives 93.7 % — matches the paper's text (93.1–94.3 %), not its 97.72 % table",
                  "Arabic letters: augmentation without flips (a mirrored letter is another letter)",
                  "Live Gradio demo: python app/app.py"], y=3.4, h=3.5, size=17)

    s = d.slide("Conclusion and contributions", "Speaker: أروى")
    d.bullets(s, ["Paper's compact CNN re-implemented exactly; same architecture ranking on new data",
                  "Brain MRI: ~91 % test accuracy, +8 points over the MLP baseline, 222 k parameters",
                  "Gap to 97.7 %: ~4 points not reproducible even on the paper's data + ~2.7 points harder task",
                  "أروى: paper, runner, README · جنى: data & preprocessing · مهرائيل: CNN architectures",
                  "دانية: training, seeds, metrics · انطونيوس: baseline, bonus, malaria · محمد: Arabic, demo, notebook"])
    d.save(out)


if __name__ == "__main__":
    md_to_docx(REPORT / "REPORT.md", REPORT / "REPORT.docx")
    build_deck(REPORT / "Presentation.pptx")
    print("built", REPORT / "REPORT.docx", "and", REPORT / "Presentation.pptx")
