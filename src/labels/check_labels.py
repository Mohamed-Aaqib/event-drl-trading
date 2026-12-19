import json

import pandas as pd
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix, f1_score

from src.config import CONFIG, ROOT

L = CONFIG["labels"]
DIR = ROOT / L["dir"]
RESULTS = ROOT / "results"
CLASSES = L["classes"]


def read(path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    if "label" in df:
        df["label"] = df["label"].str.strip().str.lower()
    return df


def validate(df: pd.DataFrame, expected: set, name: str) -> None:
    dup = df.loc[df["id"].duplicated(), "id"].tolist()
    missing, extra = expected - set(df["id"]), set(df["id"]) - expected
    bad = df[~df["label"].isin(CLASSES)]
    assert not dup, f"{name}: duplicate ids {dup[:10]}"
    assert not missing, f"{name}: missing ids {sorted(missing)[:10]}"
    assert not extra, f"{name}: unknown ids {sorted(extra)[:10]}"
    assert bad.empty, f"{name}: invalid labels\n{bad.head(10)}"


if __name__ == "__main__":
    sample = read(DIR / "sample.csv")
    sample["is_gold"] = sample["is_gold"].eq("True")

    batches = sorted((DIR / "llm").glob("batch_*.csv"))
    llm = pd.concat([read(p) for p in batches], ignore_index=True)
    validate(llm, set(sample["id"]), f"llm ({len(batches)} batches)")
    ref = read(DIR / "gold_labels.csv")
    validate(ref, set(sample.loc[sample["is_gold"], "id"]), "gold_labels.csv")

    ds = (sample[["id", "title", "is_gold"]]
          .merge(llm, on="id")
          .merge(ref.rename(columns={"label": "ref_label"}), on="id", how="left"))
    # one file for Day 4: train on is_gold == False, score on is_gold == True against ref_label
    ds.to_csv(DIR / "dataset.csv", index=False, encoding="utf-8-sig")

    print(f"LLM labels: {len(llm)} headlines from {len(batches)} batches")
    dist = pd.DataFrame({"all_1500": llm["label"].value_counts(),
                         "train_1400": ds.loc[~ds["is_gold"], "label"].value_counts(),
                         "ref_100": ref["label"].value_counts()}).reindex(CLASSES).fillna(0).astype(int)
    print(dist.to_string())

    g = ds[ds["is_gold"]]
    y_ref, y_llm = g["ref_label"], g["label"]
    score = {"n": len(g), "accuracy": float((y_ref == y_llm).mean()),
             "cohen_kappa": float(cohen_kappa_score(y_ref, y_llm)),
             "macro_f1": float(f1_score(y_ref, y_llm, labels=CLASSES, average="macro", zero_division=0)),
             "teacher": "Claude Haiku 5.5", "reference": "Claude Opus 5.5"}

    print(f"\nagreement on {score['n']} reference headlines (Haiku vs Opus)")
    print(f"  accuracy {score['accuracy']:.3f}   kappa {score['cohen_kappa']:.3f}   macro-F1 {score['macro_f1']:.3f}")
    cm = pd.DataFrame(confusion_matrix(y_ref, y_llm, labels=CLASSES), index=CLASSES, columns=CLASSES)
    print("\nconfusion matrix (rows = Opus reference, columns = Haiku)")
    print(cm.rename_axis(index="ref", columns="haiku").to_string())
    print("\nper class, Haiku scored against the reference")
    print(classification_report(y_ref, y_llm, labels=CLASSES, digits=3, zero_division=0))

    off = g[y_ref != y_llm][["id", "ref_label", "label", "title"]].rename(columns={"label": "haiku_label"})
    RESULTS.mkdir(exist_ok=True)
    off.to_csv(RESULTS / "label_disagreements.csv", index=False, encoding="utf-8-sig")
    (RESULTS / "label_agreement.json").write_text(json.dumps(score, indent=2))
    pd.set_option("display.max_colwidth", 90)
    print(f"{len(off)} disagreements:")
    print(off.to_string(index=False))
    print(f"\nsaved -> {DIR / 'dataset.csv'}, {RESULTS / 'label_agreement.json'}, {RESULTS / 'label_disagreements.csv'}")
