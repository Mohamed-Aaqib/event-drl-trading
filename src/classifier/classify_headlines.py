import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.classifier.onnx_model import CLASSES, OnnxClassifier
from src.config import CONFIG, ROOT

C = CONFIG["classifier"]
RAW, PROCESSED = ROOT / CONFIG["paths"]["raw"], ROOT / CONFIG["paths"]["processed"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx-dir", default=str(ROOT / C["onnx_dir"]))
    ap.add_argument("--out", default=str(PROCESSED / "headline_classes.parquet"))
    ap.add_argument("--limit", type=int, default=None, help="classify only the first N headlines (quick check)")
    a = ap.parse_args()
    onnx_dir = Path(a.onnx_dir)

    h = pd.read_parquet(RAW / "gdelt_headlines_full.parquet")
    if a.limit:
        h = h.head(a.limit).copy()
    # 4 threads with batches of 16 measured fastest on this CPU (~165 headlines/s)
    clf = OnnxClassifier(onnx_dir / "model_int8.onnx", onnx_dir, threads=4, max_len=C["max_len"])

    # batching headlines of similar length wastes far less compute on padding; order is restored after
    order = np.argsort(h["title"].str.len().to_numpy(), kind="stable")
    titles = h["title"].iloc[order].tolist()
    t0 = time.perf_counter()
    chunks = []
    for s in range(0, len(titles), 2048):
        chunks.append(clf.predict_proba(titles[s:s + 2048], batch_size=16))
        done = min(s + 2048, len(titles))
        print(f"  {done:,}/{len(titles):,} headlines, {time.perf_counter() - t0:.0f}s", flush=True)
    p = np.empty((len(h), len(CLASSES)), np.float32)
    p[order] = np.concatenate(chunks)
    secs = time.perf_counter() - t0

    for i, c in enumerate(CLASSES):
        h[f"p_{c}"] = p[:, i]
    h["pred"] = np.array(CLASSES)[p.argmax(1)]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    h.drop(columns=["key"]).to_parquet(a.out, index=False)

    pd.set_option("display.width", 200)
    print(f"{len(h):,} headlines in {secs:.0f}s ({len(h) / secs:.0f}/s)")
    print(pd.crosstab(h["bucket_day"].dt.year, h["pred"], normalize="index").reindex(columns=CLASSES).round(2))
    print(f"saved -> {a.out}")
