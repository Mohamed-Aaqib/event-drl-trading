import argparse
import datetime as dt
import html
import json
import os

import pandas as pd
from dotenv import load_dotenv
from google.cloud import bigquery

from src.config import CONFIG, ROOT

load_dotenv(ROOT / ".env")

LEDGER = ROOT / CONFIG["paths"]["raw"] / "bq_usage.json"

# Map a UTC timestamp to the trading day it can affect: at/after the ET cutoff -> next day.
BUCKET = """DATE_ADD(DATE({ts}, 'America/New_York'),
  INTERVAL IF(TIME({ts}, 'America/New_York') >= @cutoff, 1, 0) DAY)"""

# Non-Latin scripts, raw or as HTML numeric entities (&#1058; = Cyrillic, etc.).
NON_LATIN = r"[\p{Cyrillic}\p{Han}\p{Arabic}\p{Hebrew}\p{Greek}\p{Hangul}\p{Hiragana}\p{Katakana}\p{Thai}\p{Devanagari}]|&#[0-9]{4,};|&#x[0-9a-fA-F]{3,};"

HEADLINES_SQL = f"""
WITH articles AS (
  SELECT
    PARSE_TIMESTAMP('%Y%m%d%H%M%S', CAST(DATE AS STRING)) AS ts,
    REGEXP_EXTRACT(Extras, r'<PAGE_TITLE>(.*?)</PAGE_TITLE>') AS title,
    SAFE_CAST(SPLIT(V2Tone, ',')[SAFE_OFFSET(0)] AS FLOAT64) AS tone,
    -- relevance: how many of our conflict/oil themes this article is tagged with
    (SELECT COUNT(DISTINCT t) FROM UNNEST(SPLIT(Themes, ';')) AS t
     WHERE t IN UNNEST(@themes)) AS n_themes
  FROM `gdelt-bq.gdeltv2.gkg_partitioned`
  WHERE _PARTITIONTIME >= TIMESTAMP(@start) AND _PARTITIONTIME < TIMESTAMP(@end)
),
hits AS (
  SELECT * FROM articles
  WHERE n_themes > 0
    AND title IS NOT NULL
    AND LENGTH(title) > 20
    AND ARRAY_LENGTH(SPLIT(TRIM(title), ' ')) >= 5   -- drops site names like "TASS"
    AND NOT REGEXP_CONTAINS(title, r'{NON_LATIN}')   -- drops non-Latin-script titles
),
dedup AS (
  SELECT {BUCKET.format(ts="ts")} AS bucket_day,
         LOWER(TRIM(title)) AS key,
         ANY_VALUE(title) AS title,
         MIN(ts) AS first_seen_ts, AVG(tone) AS tone,
         MAX(n_themes) AS n_themes, COUNT(*) AS n_sources
  FROM hits
  GROUP BY bucket_day, key
)
SELECT * EXCEPT(rn) FROM (
  SELECT *, ROW_NUMBER() OVER (PARTITION BY bucket_day
                               ORDER BY n_themes DESC, n_sources DESC, FARM_FINGERPRINT(key)) AS rn
  FROM dedup)
WHERE rn <= @cap
"""

# Events are stored by event date, but we bucket by DATEADDED (when GDELT saw them).
# Scan 30 extra days back to catch late-added events, then keep only DATEADDED in range.
EVENTS_SQL = f"""
WITH e AS (
  SELECT PARSE_TIMESTAMP('%Y%m%d%H%M%S', CAST(DATEADDED AS STRING)) AS ts,
         GoldsteinScale, AvgTone, EventRootCode, EventBaseCode
  FROM `gdelt-bq.gdeltv2.events_partitioned`
  WHERE _PARTITIONTIME >= TIMESTAMP_SUB(TIMESTAMP(@start), INTERVAL 30 DAY)
    AND _PARTITIONTIME < TIMESTAMP(@end)
),
e_in_range AS (
  SELECT * FROM e WHERE ts >= TIMESTAMP(@start) AND ts < TIMESTAMP(@end)
)
SELECT {BUCKET.format(ts="ts")} AS bucket_day,
       COUNT(*) AS n_events,
       AVG(AvgTone) AS avg_tone,
       AVG(GoldsteinScale) AS avg_goldstein,
       MIN(GoldsteinScale) AS min_goldstein,
       COUNTIF(EventRootCode IN ('18', '19', '20')) AS n_conflict,
       COUNTIF(EventBaseCode = '163') AS n_sanctions
FROM e_in_range
GROUP BY bucket_day
ORDER BY bucket_day
"""

QUERIES = {"headlines": HEADLINES_SQL, "events_daily": EVENTS_SQL}


def params(start: str, end: str, cfg: dict = CONFIG) -> list:
    g, m = cfg["gdelt"], cfg["market"]
    h, mi = map(int, m["news_cutoff"].split(":"))
    return [
        bigquery.ScalarQueryParameter("start", "STRING", start),
        bigquery.ScalarQueryParameter("end", "STRING", end),
        bigquery.ScalarQueryParameter("cutoff", "TIME", dt.time(h, mi)),
        bigquery.ArrayQueryParameter("themes", "STRING", g["themes"]),
        bigquery.ScalarQueryParameter("cap", "INT64", g["headlines_per_day"]),
    ]


def dry_run(client: bigquery.Client, sql: str, p: list) -> float:
    """Return the GB the query would scan. Free: nothing is billed."""
    job = client.query(sql, job_config=bigquery.QueryJobConfig(
        dry_run=True, use_query_cache=False, query_parameters=p))
    return job.total_bytes_processed / 1e9


def _month() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m")


def used_this_month() -> float:
    """GB billed this month by queries run through this script (from the local ledger)."""
    if not LEDGER.exists():
        return 0.0
    return json.loads(LEDGER.read_text()).get(_month(), 0.0)


def record_usage(gb: float) -> None:
    data = json.loads(LEDGER.read_text()) if LEDGER.exists() else {}
    data[_month()] = round(data.get(_month(), 0.0) + gb, 2)
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(data, indent=2))


def run(client: bigquery.Client, sql: str, p: list, max_gb: float) -> pd.DataFrame:
    """Run the query; BigQuery itself refuses it if it would bill more than max_gb."""
    job = client.query(sql, job_config=bigquery.QueryJobConfig(
        query_parameters=p, maximum_bytes_billed=int(max_gb * 1e9)))
    df = job.to_dataframe()
    billed = job.total_bytes_billed / 1e9
    record_usage(billed)
    print(f"  billed {billed:.1f} GB, {len(df):,} rows")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=CONFIG["dates"]["start"])
    ap.add_argument("--end", default=CONFIG["dates"]["end"])
    ap.add_argument("--execute", action="store_true", help="actually run (default: dry-run only)")
    ap.add_argument("--tag", default="full", help="suffix for output files, e.g. 'sample'")
    a = ap.parse_args()

    client = bigquery.Client(project=os.environ["GCP_PROJECT"])
    p = params(a.start, a.end)

    estimate = 0.0
    for name, sql in QUERIES.items():
        gb = dry_run(client, sql, p)
        estimate += gb
        print(f"{name}: dry-run {gb:,.1f} GB")

    budget = CONFIG["gdelt"]["monthly_budget_gb"]
    used = used_this_month()
    print(f"this month: {used:,.1f} GB used + {estimate:,.1f} GB new = {used + estimate:,.1f} GB "
          f"(budget {budget:,} GB, free tier 1 TB)")
    if not a.execute:
        raise SystemExit("dry-run only; add --execute to run")
    if used + estimate > budget:
        raise SystemExit("REFUSED: this would exceed the monthly free-tier budget. "
                         "Shorten --start/--end or wait for next month.")

    out_dir = ROOT / CONFIG["paths"]["raw"]
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, sql in QUERIES.items():
        print(f"running {name} ...")
        df = run(client, sql, p, max_gb=budget - used_this_month())
        if "title" in df:
            df["title"] = df["title"].map(html.unescape)
        df["bucket_day"] = pd.to_datetime(df["bucket_day"]).dt.tz_localize("UTC")
        out = out_dir / f"gdelt_{name}_{a.tag}.parquet"
        df.to_parquet(out, index=False)
        print(f"  saved -> {out}")
