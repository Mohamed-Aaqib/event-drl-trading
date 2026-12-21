import json

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from src.classifier.onnx_model import CLASSES, OnnxClassifier
from src.config import CONFIG, ROOT

C = CONFIG["classifier"]
ONNX = ROOT / C["onnx_dir"]
RESULTS = ROOT / "results"
PROCESSED = ROOT / CONFIG["paths"]["processed"]


def md(df: pd.DataFrame, digits: int = 3) -> str:
    return df.round(digits).to_markdown()


if __name__ == "__main__":
    train = json.loads((ROOT / C["model_dir"] / "metrics.json").read_text())
    table = pd.read_csv(RESULTS / "classifier_table.csv").set_index("model")

    ds = pd.read_csv(ROOT / CONFIG["labels"]["dir"] / "dataset.csv", encoding="utf-8-sig")
    gold = ds[ds["is_gold"]]
    clf = OnnxClassifier(ONNX / "model_int8.onnx", ONNX, threads=4, max_len=C["max_len"])
    pred = pd.Series(CLASSES).iloc[clf.predict_proba(gold["title"].tolist()).argmax(1)].to_numpy()
    rep = pd.DataFrame(classification_report(gold["ref_label"], pred, labels=CLASSES, output_dict=True,
                                             zero_division=0)).T.loc[CLASSES]
    cm = pd.DataFrame(confusion_matrix(gold["ref_label"], pred, labels=CLASSES), index=CLASSES, columns=CLASSES)
    cm.index.name, cm.columns.name = "Opus reference", "INT8 prediction"

    h = pd.read_parquet(PROCESSED / "headline_classes.parquet")
    conf = h[[f"p_{c}" for c in CLASSES]].max(axis=1)
    overall = pd.DataFrame({"headlines": h["pred"].value_counts(), "share": h["pred"].value_counts(normalize=True),
                            "mean_confidence": conf.groupby(h["pred"]).mean()}).reindex(CLASSES)
    by_year = pd.crosstab(h["bucket_day"].dt.year, h["pred"], normalize="index").reindex(columns=CLASSES)
    by_year.index.name = "year"
    by_year.to_csv(RESULTS / "headline_class_by_year.csv")

    lines = [
        "# Headline classifier report", "",
        "## Model", "",
        f"- Base model: `{C['base_model']}` (multilingual, 118M parameters)",
        f"- Fine-tuned run: `{C['model_dir']}`: lr {train['lr']}, {train['epochs']} epochs (best epoch "
        f"{train['best_epoch']}), batch {train['batch_size']}, max_len {train['max_len']}, seed {train['seed']}, "
        f"trained on {train['device']}",
        "- Training labels: 1,260 Claude Haiku 5.5 labels (140 more held out to pick the epoch)",
        "- Reference set: 100 headlines labelled by Claude Opus 5.5, never used in training",
        "- Deployed form: ONNX, dynamic INT8 with per-channel scales",
        "",
        "## Scores and latency", "",
        md(table), "",
        "Latency: batch size 1, 1 thread, 1,000 runs, tokenizer included. Measure on an otherwise idle machine.", "",
        "## INT8 model on the 100 reference headlines", "",
        md(rep), "",
        md(cm), "",
        f"## All {len(h):,} GDELT headlines", "",
        md(overall), "",
        f"Headlines with top-class confidence below 0.5: {(conf < 0.5).mean():.1%}", "",
        "### Share of predicted classes by year", "",
        md(by_year, 2), "",
    ]
    out = RESULTS / "classification_report.md"
    out.write_text("\n".join(lines), encoding="utf-8")

    pd.set_option("display.width", 200)
    print(f"model: {C['model_dir']} -> {ONNX / 'model_int8.onnx'} (INT8, per-channel)")
    print("\nINT8 on the 100 reference headlines:")
    print(rep.round(3).to_string())
    print("\n" + cm.to_string())
    print(f"\nall {len(h):,} headlines:")
    print(overall.round(3).to_string())
    print(f"top-class confidence below 0.5: {(conf < 0.5).mean():.1%}")
    print(f"\nsaved -> {out}, {RESULTS / 'headline_class_by_year.csv'}")
