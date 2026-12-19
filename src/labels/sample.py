import argparse

import pandas as pd

from src.config import CONFIG, ROOT

RAW = ROOT / CONFIG["paths"]["raw"]
L = CONFIG["labels"]
OUT = ROOT / L["dir"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="redraw even if a sample already exists")
    a = ap.parse_args()
    if (OUT / "sample.csv").exists() and not a.force:
        raise SystemExit("labels/sample.csv already exists and labels may point at its ids; use --force to redraw")

    h = pd.read_parquet(RAW / "gdelt_headlines_full.parquet")
    # the same wire story resurfaces on several days; label each distinct title once
    h = h.sort_values("first_seen_ts").drop_duplicates("key")
    s = h.sample(L["n_sample"], random_state=CONFIG["seed"]).reset_index(drop=True)
    s.insert(0, "id", [f"h{i:04d}" for i in range(len(s))])
    s["is_gold"] = s["id"].isin(s.sample(L["n_gold"], random_state=CONFIG["seed"] + 1)["id"])

    # titles are flattened to one line so a labeller reading N lines always gets exactly N headlines
    s["title"] = s["title"].str.replace(r"\s+", " ", regex=True).str.strip()

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "llm").mkdir(exist_ok=True)
    s[["id", "bucket_day", "first_seen_ts", "title", "tone", "n_sources", "is_gold"]].to_csv(
        OUT / "sample.csv", index=False, encoding="utf-8-sig")
    s[["id", "title"]].to_csv(OUT / "to_label.csv", index=False, encoding="utf-8-sig")
    s.loc[s["is_gold"], ["id", "title"]].to_csv(OUT / "gold_to_label.csv", index=False, encoding="utf-8-sig")
    print(f"{len(s)} headlines -> {OUT}, {int(s['is_gold'].sum())} in the reference set")
    print(s.groupby(pd.to_datetime(s["bucket_day"]).dt.year).size().to_string())
