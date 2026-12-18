
import io
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parent

SHORT = {
    "Actinic keratoses": "akiec",
    "Basal cell carcinoma": "bcc",
    "Benign keratosis-like lesions": "bkl",
    "Dermatofibroma": "df",
    "Melanocytic nevi": "nv",
    "Melanoma": "mel",
    "Vascular lesions": "vasc",
}


def load_result(name, out_dir):
    """loads <out_dir>/<name>.json"""
    out_dir = ROOT / out_dir
    path = out_dir / f"{name}.json"
    if not path.exists():
        available = sorted(p.stem for p in out_dir.glob("*.json"))
        raise FileNotFoundError(f"brak {path}. Dostępne w {out_dir.name}/: {available}")
    return json.loads(path.read_text(encoding="utf-8"))

# problems with displaying in notebook
def _display(fig):
    from IPython.display import Image, display
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    display(Image(buf.getvalue()))


def cm_figure(results):
    fig = Figure(figsize=(7.5 * len(results), 6.5))
    axes = fig.subplots(1, len(results), squeeze=False)[0]
    for ax, r in zip(axes, results):
        runs = r["runs"]
        cm = np.rint(np.mean([x["test"]["confusion_matrix"] for x in runs], axis=0)).astype(int)
        row_pct = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        names = [SHORT[c.strip()] for c in r["classes"]]
        im = ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{cm[i, j]:d}\n{row_pct[i, j]:.0%}", ha="center", va="center", fontsize=9,
                        color="white" if row_pct[i, j] > 0.55 else "black", fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(len(names)), names)
        ax.set_yticks(range(len(names)), [f"{n} ({cm[i].sum()})" for i, n in enumerate(names)])
        ax.set_xlabel("przewidziana klasa")
        ax.set_ylabel("prawdziwa klasa (liczba zdjęć)")
        acc = np.mean([x["test"]["acc"] for x in runs])
        f1 = np.mean([x["test"]["macro_f1"] for x in runs])
        ax.set_title(f"{r['name']} | test: acc {acc:.3f}, macro-F1 {f1:.3f} | seedy: {len(runs)}", fontsize=10)
    cb = fig.colorbar(im, ax=list(axes), fraction=0.046 / len(results), pad=0.02)
    cb.set_label("% prawdziwej klasy")
    return fig


def show(*names, out_dir="results", save=False):
    fig = cm_figure([load_result(n, out_dir) for n in names])
    if save:
        path = ROOT / out_dir / "cm" / f"{'_vs_'.join(names)}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130, bbox_inches="tight")
        print(f"zapisano {path}")
    _display(fig)

# overfitting curve

def _mean_curve(runs, key):
    n = min(len(r["history"]) for r in runs)
    return np.mean([[h[key] for h in r["history"][:n]] for r in runs], axis=0)


def overfit_figure(results):
    fig = Figure(figsize=(14, 4.8))
    ax_loss, ax_acc = fig.subplots(1, 2)
    for i, r in enumerate(results):
        runs, c = r["runs"], f"C{i}"
        tr_loss, va_loss = _mean_curve(runs, "train_loss"), _mean_curve(runs, "val_loss")
        tr_acc, va_acc = _mean_curve(runs, "train_acc"), _mean_curve(runs, "val_acc")
        ep = np.arange(1, len(tr_loss) + 1)
        best = round(np.mean([x["best_epoch"] for x in runs]))

        ax_loss.plot(ep, tr_loss, color=c, ls="--", lw=1.3)
        ax_loss.plot(ep, va_loss, color=c, lw=2, label=r["name"])
        ax_loss.fill_between(ep, tr_loss, va_loss, color=c, alpha=0.12)
        ax_acc.plot(ep, tr_acc, color=c, ls="--", lw=1.3)
        ax_acc.plot(ep, va_acc, color=c, lw=2,
                    label=f"{r['name']} (train - val na końcu: {tr_acc[-1] - va_acc[-1]:+.3f})")
        ax_acc.fill_between(ep, va_acc, tr_acc, color=c, alpha=0.12)
        for ax in (ax_loss, ax_acc):
            ax.axvline(best, color=c, ls=":", lw=1.2)

    ax_loss.set_title("strata")
    ax_acc.set_title("accuracy")
    for ax in (ax_loss, ax_acc):
        ax.set_xlabel("epoka")
        ax.grid(alpha=0.3)
    ax_loss.legend(fontsize=9)
    ax_acc.legend(fontsize=9, loc="lower right")
    fig.suptitle("Przeuczenie: trening (przerywana) vs walidacja (ciagla), kropkowana = najlepsza epoka", fontsize=11)
    fig.tight_layout()
    return fig


def show_overfit(*names, out_dir="results"):
    _display(overfit_figure([load_result(n, out_dir) for n in names]))
