import argparse
import json
import random
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

CLASSES = ["escalation", "supply_disruption", "sanctions", "ceasefire", "other"]


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, tok, titles, max_len, device, bs=128) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(titles), bs):
        enc = tok(titles[s:s + bs], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        out.append(model(**enc).logits.softmax(-1).cpu().numpy())
    return np.concatenate(out)


def macro_f1(y, p) -> float:
    return float(f1_score(y, p, labels=range(len(CLASSES)), average="macro", zero_division=0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="labels/dataset.csv")
    ap.add_argument("--out", default="models/minilm")
    ap.add_argument("--model", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    seed_all(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    print(f"device: {device}")

    ds = pd.read_csv(a.data, encoding="utf-8-sig")
    lab = {c: i for i, c in enumerate(CLASSES)}
    pool, gold = ds[~ds["is_gold"]], ds[ds["is_gold"]]
    # the 100 reference headlines never touch training; a stratified 10% of the rest picks the epoch
    tr, va = train_test_split(pool, test_size=0.1, stratify=pool["label"], random_state=a.seed)
    x_tr, y_tr = tr["title"].tolist(), tr["label"].map(lab).to_numpy()
    x_va, y_va = va["title"].tolist(), va["label"].map(lab).to_numpy()
    print(f"train {len(tr)}, val {len(va)}, reference {len(gold)}")

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=len(CLASSES), id2label=dict(enumerate(CLASSES)), label2id=lab).to(device)

    # 60% of labels are "other"; balanced weights stop the model winning by always predicting it
    w = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=y_tr)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ceil(len(x_tr) / a.bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    rng, best, best_ep = np.random.default_rng(a.seed), -1.0, 0
    for ep in range(1, a.epochs + 1):
        model.train()
        order = rng.permutation(len(x_tr))
        total = 0.0
        for s in range(0, len(order), a.bs):
            j = order[s:s + a.bs]
            enc = tok([x_tr[k] for k in j], padding=True, truncation=True, max_length=a.max_len,
                      return_tensors="pt").to(device)
            loss = loss_fn(model(**enc).logits, torch.tensor(y_tr[j], device=device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            total += loss.item() * len(j)
        f1 = macro_f1(y_va, predict(model, tok, x_va, a.max_len, device).argmax(1))
        print(f"epoch {ep}: train loss {total / len(x_tr):.4f}, val macro-F1 {f1:.3f}")
        if f1 > best:
            best, best_ep = f1, ep
            model.save_pretrained(out)
            tok.save_pretrained(out)

    model = AutoModelForSequenceClassification.from_pretrained(out).to(device)
    pred = predict(model, tok, gold["title"].tolist(), a.max_len, device).argmax(1)
    ref, teacher = gold["ref_label"].map(lab), gold["label"].map(lab)
    m = {"best_epoch": best_ep, "val_macro_f1": best,
         "macro_f1_vs_ref": macro_f1(ref, pred), "accuracy_vs_ref": float(accuracy_score(ref, pred)),
         "macro_f1_vs_teacher": macro_f1(teacher, pred), "device": device,
         "epochs": a.epochs, "lr": a.lr, "batch_size": a.bs, "max_len": a.max_len, "seed": a.seed}
    (out / "metrics.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m, indent=2))
