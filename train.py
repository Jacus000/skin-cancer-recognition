import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import confusion
from model import ConvNet, count_params
from tensor_loader import TensorLoader

ROOT = Path(__file__).resolve().parent

DEFAULTS = dict(data="ham_128.pt",
            size=128,
            seeds=(0, 1, 2),
            epochs=60,
            patience=15,
            batch_size=64,
            lr=1e-3,
            weight_decay=1e-4,
            loss="ce",
            oversample=False,
            aug=True,
            arch="convnet",
            pretrained=False,
            channels=(32, 64, 128, 256),
            kernel_sizes=3,
            convs_per_block=1,
            pooling="max",
            batch_norm=False,
            bn_position="before_act",
            conv_dropout=0.0,
            head="gap",
            hidden=(256,),
            fc_dropout=0.0,
            activation="relu")

MODEL_KEYS = ["channels", "kernel_sizes", "convs_per_block", "pooling", "batch_norm", "bn_position", "conv_dropout", "head", "hidden",
               "fc_dropout", "activation"]


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class FocalLoss(nn.Module):
    """Lower amount of easy examples in place of hard ones"""
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight)

    def forward(self, logits, target):
        logp_t = F.log_softmax(logits, dim=1).gather(1, target[:, None]).squeeze(1)
        loss = -((1 - logp_t.exp()) ** self.gamma) * logp_t
        if self.weight is not None:
            loss = loss * self.weight[target]
        return loss.mean()


def build_loss(kind, counts):
    w = counts.sum() / (len(counts) * counts)
    return {
        "ce": nn.CrossEntropyLoss(),
        "weighted": nn.CrossEntropyLoss(weight=w),
        "focal": FocalLoss(),
        "focal_weighted": FocalLoss(weight=w),
    }[kind]


def metrics_from_confusion(cm, classes):
    cm = cm.double()
    tp = cm.diag()
    recall = tp / cm.sum(1).clamp(min=1)
    precision = tp / cm.sum(0).clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)
    return {
        "acc": (tp.sum() / cm.sum()).item(),
        "balanced_acc": recall.mean().item(),
        "macro_f1": f1.mean().item(),
        "mel_recall": recall[classes.index("Melanoma")].item(),
        "recall_per_class": dict(zip(classes, recall.tolist())),
        "f1_per_class": dict(zip(classes, f1.tolist())),
        "confusion_matrix": cm.long().tolist(),
    }


def train_one_epoch(model, loader, loss_fn, optimizer, scaler, device, amp):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
            logits = model(x)
            loss = loss_fn(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return {"loss": total_loss / n, "acc": correct / n}


@torch.no_grad()
def evaluate(model, loader, classes, device, amp):
    model.eval()
    k = len(classes)
    cm = torch.zeros(k, k, dtype=torch.long, device=device)
    total_loss, n = 0.0, 0
    for x, y in loader:
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
            logits = model(x)
        total_loss += F.cross_entropy(logits.float(), y, reduction="sum").item()
        n += len(y)
        cm += torch.bincount(y * k + logits.argmax(1), minlength=k * k).view(k, k)
    m = metrics_from_confusion(cm.cpu(), classes)
    m["loss"] = total_loss / n
    return m


def fit(model, train_loader, val_loader, loss_fn, classes, device, amp, epochs, lr, weight_decay, patience):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler(device, enabled=amp)

    history, best_score, best_state, best_epoch = [], -1.0, None, 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr = train_one_epoch(model, train_loader, loss_fn, optimizer, scaler, device, amp)
        va = evaluate(model, val_loader, classes, device, amp)
        scheduler.step()

        history.append({
            "epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
            "train_loss": tr["loss"], "train_acc": tr["acc"],
            "val_loss": va["loss"], "val_acc": va["acc"],
            "val_balanced_acc": va["balanced_acc"], "val_macro_f1": va["macro_f1"],
            "val_mel_recall": va["mel_recall"],
        })

        improved = va["macro_f1"] > best_score
        if improved:
            best_score, best_epoch = va["macro_f1"], epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"  ep {epoch:3d} | train loss {tr['loss']:.3f} acc {tr['acc']:.3f} | "
              f"val loss {va['loss']:.3f} bal_acc {va['balanced_acc']:.3f} | "
              f"{time.time() - t0:.1f}s{'  *' if improved else ''}")
        if epoch - best_epoch >= patience:
            print(f"brak poprawy od {patience} epok")
            break

    model.load_state_dict(best_state)
    return history, best_epoch


def build_model(cfg, num_classes):
    if cfg["arch"] == "resnet18":
        import torchvision
        weights = torchvision.models.ResNet18_Weights.DEFAULT if cfg["pretrained"] else None
        m = torchvision.models.resnet18(weights=weights)
        head = nn.Linear(m.fc.in_features, num_classes)
        m.fc = nn.Sequential(nn.Dropout(cfg["fc_dropout"]), head) if cfg["fc_dropout"] > 0 else head
        return m
    return ConvNet(num_classes, input_size=cfg["size"], **{k: cfg[k] for k in MODEL_KEYS})


_LOADERS = {}


def get_loaders(cfg, device):
    key = (cfg["data"], cfg["size"], cfg["batch_size"], device)
    if key not in _LOADERS:
        _LOADERS.clear()
        d = torch.load(resolve(cfg["data"]), mmap=True)
        _LOADERS[key] = (
            TensorLoader(d, "train", batch_size=cfg["batch_size"], shuffle=True, device=device, S=cfg["size"]),
            TensorLoader(d, "val", batch_size=256, device=device, S=cfg["size"]),
            TensorLoader(d, "test", batch_size=256, device=device, S=cfg["size"]),
            list(d["classes"]),
        )
    train_loader, val_loader, test_loader, classes = _LOADERS[key]

    counts = torch.bincount(train_loader.y, minlength=len(classes)).float()
    train_loader.aug = cfg["aug"]
    train_loader.sample_weights = (1.0 / counts)[train_loader.y] if cfg["oversample"] else None
    return train_loader, val_loader, test_loader, classes, counts

def run(config, out_dir="results", ask_save=True):
    cfg = {**DEFAULTS, **config}
    name = cfg["name"]
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    amp = device == "cuda"
    torch.backends.cudnn.benchmark = True
    out_dir = resolve(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader, classes, counts = get_loaders(cfg, device)
    n_params = count_params(build_model(cfg, len(classes)))

    runs = []
    for seed in cfg["seeds"]:
        print(f"\n=== {name} | seed {seed} ===")
        set_seed(seed)
        model = build_model(cfg, len(classes)).to(device)
        loss_fn = build_loss(cfg["loss"], counts).to(device)
        history, best_epoch = fit(model, train_loader, val_loader, loss_fn, classes, device, amp, cfg["epochs"], cfg["lr"], 
                                  cfg["weight_decay"], cfg["patience"])
        val_m = evaluate(model, val_loader, classes, device, amp)
        test_m = evaluate(model, test_loader, classes, device, amp)
        runs.append({"seed": seed, "best_epoch": best_epoch, "history": history, "val": val_m, "test": test_m})

        prompt = f"Zapisac model {name}? [t/N]: "
        if ask_save == "always" or (ask_save and input(prompt).strip().lower() in ("t", "tak")):
            path = out_dir / "models" / f"{name}_seed{seed}.pt"
            path.parent.mkdir(exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "config": cfg, "classes": classes}, path)
            print(f"Zapisano model: {path}")

    result = {"name": name, "config": cfg, "params": n_params, "classes": classes, "runs": runs}

    with open(out_dir / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    for folder, fig in (("cm", confusion.cm_figure([result])), ("overfit", confusion.overfit_figure([result]))):
        (out_dir / folder).mkdir(exist_ok=True)
        fig.savefig(out_dir / folder / f"{name}.png", dpi=130, bbox_inches="tight")
    print(f"Wyniki w: {out_dir / (name + '.json')}")
    return result


def run_many(configs, out_dir="results", ask_save=True, overrides=None):
    results = []
    for _, conf in enumerate(configs, 1):
        if (resolve(out_dir) / f"{conf['name']}.json").exists():
            print(f"{conf['name']}: wyniki juz sa pomijam")
            continue
        results.append(run({**conf, **(overrides or {})}, out_dir, ask_save))
    return results
