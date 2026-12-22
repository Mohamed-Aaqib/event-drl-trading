import argparse
import json

import pandas as pd
from joblib import Parallel, delayed

from src.config import CONFIG, ROOT
from src.env.folds import make_folds
from src.features.panel import load_panel
from src.rl.train import RESULTS_DIR, train_one


def grid(cfg: dict = CONFIG) -> list[tuple]:
    rl = cfg["rl"]
    jobs = [(algo, arm, f, s) for algo, arms in rl["grid"].items() for arm in arms
            for f in make_folds(cfg) for s in rl["seeds"]]
    # biggest first (latest fold, widest arm), so a slow run never starts last and straggles
    width = {arm: len(cols) for arm, cols in cfg["arms"].items()}
    return sorted(jobs, key=lambda j: (j[2].name, width[j[1]]), reverse=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="train every (algo, arm, fold, seed) run in the grid")
    ap.add_argument("--jobs", type=int, default=4, help="parallel worker processes")
    ap.add_argument("--overwrite", action="store_true", help="retrain runs that already finished")
    a = ap.parse_args()

    panel = load_panel()
    jobs = grid()
    print(f"{len(jobs)} runs, {a.jobs} workers")
    # finished runs return their saved meta instantly, so an interrupted grid just resumes
    metas = Parallel(n_jobs=a.jobs, verbose=10)(
        delayed(train_one)(panel, algo, arm, f, s, overwrite=a.overwrite) for algo, arm, f, s in jobs)

    runs = pd.DataFrame(metas)
    runs["sharpe_by_ticker"] = runs["sharpe_by_ticker"].map(json.dumps)
    out = RESULTS_DIR / "runs.csv"
    runs.sort_values(["algo", "arm", "fold", "seed"]).to_csv(out, index=False)

    pd.set_option("display.width", 200)
    print("\nmean test Sharpe over tickers, then over seeds (sanity check, not the Day 6 result):")
    rl = runs.groupby(["algo", "arm", "fold"])["mean_sharpe"].mean().unstack().round(2)
    base = (pd.read_csv(ROOT / "results" / f"baselines_{int(CONFIG['env']['cost_bps'])}bps.csv")
            .groupby(["strategy", "fold"])["sharpe"].mean().unstack().round(2))
    base.columns = base.columns.astype(str)
    print(pd.concat([rl, base.set_index(base.index.map(lambda s: ("baseline", s)))]))
    print(f"\nmax train time {runs['train_sec'].max() / 60:.1f} min; saved -> {out}")
