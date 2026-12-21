import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.classifier.onnx_model import CLASSES, OnnxClassifier
from src.config import CONFIG, ROOT

C = CONFIG["classifier"]
RESULTS = ROOT / "results"


def f1(y, p) -> float:
    return float(f1_score(y, p, labels=range(len(CLASSES)), average="macro", zero_division=0))


def latency_ms(clf: OnnxClassifier, titles: list[str], runs: int) -> np.ndarray:
    for t in titles[:50]:
        clf.predict_proba([t])
    times = []
    for i in range(runs):
        t0 = time.perf_counter()
        clf.predict_proba([titles[i % len(titles)]])
        times.append((time.perf_counter() - t0) * 1e3)
    return np.percentile(times, [50, 95, 99])


def size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.parent.glob(path.name + "*")) / 1e6


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx-dir", default=str(ROOT / C["onnx_dir"]))
    ap.add_argument("--out", default=str(RESULTS / "classifier_table.csv"))
    a = ap.parse_args()
    onnx_dir = Path(a.onnx_dir)

    ds = pd.read_csv(ROOT / CONFIG["labels"]["dir"] / "dataset.csv", encoding="utf-8-sig")
    gold = ds[ds["is_gold"]]
    lab = {c: i for i, c in enumerate(CLASSES)}
    ref, teacher = gold["ref_label"].map(lab), gold["label"].map(lab)
    titles = ds["title"].tolist()

    t = json.loads((RESULTS / "label_agreement.json").read_text())
    rows = [{"model": "teacher: Haiku labels", "macro_f1_vs_ref": t["macro_f1"], "acc_vs_ref": t["accuracy"]}]
    for name in ("fp32", "int8"):
        path = onnx_dir / f"model_{name}.onnx"
        clf = OnnxClassifier(path, onnx_dir, threads=1, max_len=C["max_len"])
        pred = clf.predict_proba(gold["title"].tolist()).argmax(1)
        p50, p95, p99 = latency_ms(clf, titles, C["latency_runs"])
        rows.append({"model": f"MiniLM {name} (ONNX)", "size_mb": size_mb(path),
                     "macro_f1_vs_ref": f1(ref, pred), "acc_vs_ref": float(accuracy_score(ref, pred)),
                     "macro_f1_vs_teacher": f1(teacher, pred), "p50_ms": p50, "p95_ms": p95, "p99_ms": p99})

    table = pd.DataFrame(rows)
    fp, q = table.iloc[1], table.iloc[2]
    pd.set_option("display.width", 200)
    print(f"CPU: {platform.processor()} | 1 thread | batch size 1 | {C['latency_runs']} runs | tokenizer included")
    print(table.round(3).to_string(index=False))
    print(f"\nINT8 vs fp32: {fp.size_mb / q.size_mb:.1f}x smaller, {fp.p50_ms / q.p50_ms:.1f}x faster at p50")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.out, index=False)
    print(f"saved -> {a.out}")
