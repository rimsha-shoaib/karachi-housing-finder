"""
Karachi Housing Finder — Pure Pandas + NumPy + SQLite service
===============================================================
Verify with:
  python -m pytest -v tests/test_housing.py
"""

import json
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

# Standardize messy raw neighborhood strings
AREA_MAP = {
    "dha phase 6": "DHA Phase 6",
    "dha-6": "DHA Phase 6",
    "clifton": "Clifton",
    "pechs": "PECHS",
    "gulshan-e-iqbal": "Gulshan-e-Iqbal",
    "gulshan": "Gulshan-e-Iqbal",
    "north nazimabad": "North Nazimabad",
    "bahria town": "Bahria Town",
}

MATCH_FEATURE_COLS = ["bedrooms", "sqft", "price_crore"]

OUTPUT_COLS = [
    "listing_id",
    "title",
    "area_id",
    "area_name",
    "bedrooms",
    "baths",
    "sqft",
    "price_crore",
    "year_built",
]


def run_housing_etl(
    areas_df: pd.DataFrame,
    raw_listings_df: pd.DataFrame,
    db_path: Path,
) -> tuple[pd.DataFrame, dict]:
    """
    Task 1: Repeatable (idempotent) ETL pipeline.
      - Keeps data/raw/ untouched
      - Drops duplicate listing_id rows
      - Normalizes area_raw -> area_name -> area_id
      - Drops prices <= 0 and upper IQR outliers (Q3 + 1.5 * IQR)
      - Keeps rows with blank year_built (no blind dropna())
      - Loads areas and listings into SQLite + writes quality_report.json
    """
    db_path = Path(db_path)
    out_dir = db_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    clean = raw_listings_df.copy()
    report: dict = {"raw_listings": int(len(raw_listings_df))}

    # 1. Remove duplicate listing_id rows
    before_dedup = len(clean)
    clean = clean.drop_duplicates(subset=["listing_id"], keep="first").copy()
    report["duplicates_removed"] = int(before_dedup - len(clean))

    # 2. Clean area_raw and attach area_id
    clean["area_name"] = (
        clean["area_raw"]
        .astype("string")
        .str.strip()
        .str.lower()
        .map(AREA_MAP)
    )
    area_lookup = dict(zip(areas_df["area_name"], areas_df["area_id"]))
    clean["area_id"] = clean["area_name"].map(area_lookup)

    # 3. Coerce numeric fields without dropping blank year_built
    clean["price_crore"] = pd.to_numeric(clean["price_crore"], errors="coerce")
    clean["bedrooms"] = pd.to_numeric(clean["bedrooms"], errors="coerce")
    clean["baths"] = pd.to_numeric(clean["baths"], errors="coerce")
    clean["sqft"] = pd.to_numeric(clean["sqft"], errors="coerce")

    # 4. Drop non-positive / missing prices
    neg_mask = clean["price_crore"].isna() | (clean["price_crore"] <= 0)
    report["negative_prices_dropped"] = int(neg_mask.sum())
    clean = clean[~neg_mask].copy()

    # 5. Drop extreme upper price outliers using IQR
    q1 = clean["price_crore"].quantile(0.25)
    q3 = clean["price_crore"].quantile(0.75)
    upper_bound = q3 + 1.5 * (q3 - q1)

    outlier_mask = clean["price_crore"] > upper_bound
    report["outlier_prices_dropped"] = int(outlier_mask.sum())
    clean = clean[~outlier_mask].copy()

    # 6. Preserve rows with missing year_built
    year_num = pd.to_numeric(clean["year_built"], errors="coerce")
    report["missing_year_built_kept"] = int(year_num.isna().sum())
    clean["year_built"] = year_num.astype("Int64")

    # 7. Finalize columns and counts
    clean = clean[OUTPUT_COLS].reset_index(drop=True)
    report["clean_listings"] = int(len(clean))

    # 8. Save to SQLite and quality_report.json
    with sqlite3.connect(db_path) as conn:
        areas_df.to_sql("areas", conn, if_exists="replace", index=False)
        clean.to_sql("listings", conn, if_exists="replace", index=False)

    report_path = out_dir / "quality_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return clean, report


def query_all_listings(db_path: Path) -> pd.DataFrame:
    """Task 2a: INNER JOIN listings + areas."""
    sql = """
        SELECT
            l.listing_id,
            l.title,
            a.area_name,
            a.zone,
            l.bedrooms,
            l.baths,
            l.sqft,
            l.price_crore,
            l.year_built
        FROM listings AS l
        INNER JOIN areas AS a
            ON l.area_id = a.area_id
        ORDER BY l.listing_id ASC;
    """
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(sql, conn)


def query_area_summary(db_path: Path, min_listings: int = 1) -> pd.DataFrame:
    """Task 2b: INNER JOIN + GROUP BY + parameterized HAVING COUNT(l.listing_id) >= ?."""
    sql = """
        SELECT
            a.area_name,
            a.zone,
            COUNT(l.listing_id) AS listing_count,
            ROUND(AVG(l.price_crore), 2) AS avg_price_crore,
            ROUND(AVG(l.sqft), 0) AS avg_sqft
        FROM areas AS a
        INNER JOIN listings AS l
            ON a.area_id = l.area_id
        GROUP BY a.area_name, a.zone
        HAVING COUNT(l.listing_id) >= ?
        ORDER BY avg_price_crore DESC, a.area_name ASC;
    """
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(sql, conn, params=(int(min_listings),))


def query_empty_areas(db_path: Path) -> pd.DataFrame:
    """Task 2c: LEFT JOIN + WHERE l.listing_id IS NULL (returns Bahria Town)."""
    sql = """
        SELECT
            a.area_id,
            a.area_name,
            a.zone
        FROM areas AS a
        LEFT JOIN listings AS l
            ON a.area_id = l.area_id
        WHERE l.listing_id IS NULL
        ORDER BY a.area_name ASC;
    """
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(sql, conn)


def find_similar_homes(
    listings_df: pd.DataFrame,
    target_bedrooms: int,
    target_sqft: int,
    target_price_crore: float,
    top_n: int = 5,
) -> pd.DataFrame:
    """
    Task 3: Min-max scale [bedrooms, sqft, price_crore], compute Euclidean distance
    to the buyer's target, convert to match_pct (0..100%), and add price_per_sqft.
    """
    if listings_df.empty:
        return listings_df.copy()

    ranked = listings_df.copy()
    raw_matrix = ranked[MATCH_FEATURE_COLS].to_numpy(dtype=np.float64)

    col_min = raw_matrix.min(axis=0)
    col_max = raw_matrix.max(axis=0)
    safe_span = np.where(col_max - col_min == 0, 1.0, col_max - col_min)
    norm_matrix = (raw_matrix - col_min) / safe_span

    target_raw = np.array(
        [float(target_bedrooms), float(target_sqft), float(target_price_crore)],
        dtype=np.float64,
    )
    target_norm = (target_raw - col_min) / safe_span

    max_dist = float(np.sqrt(len(MATCH_FEATURE_COLS)))
    match_scores = []
    for i in range(len(norm_matrix)):
        dist = float(np.linalg.norm(norm_matrix[i] - target_norm))
        match_pct = round(max(0.0, 1.0 - dist / max_dist) * 100, 1)
        match_scores.append(match_pct)

    ranked["price_per_sqft"] = (
        ranked["price_crore"] * 10_000_000 / ranked["sqft"].replace(0, np.nan)
    ).round(0)
    ranked["match_pct"] = match_scores

    return (
        ranked.sort_values(by=["match_pct", "price_crore"], ascending=[False, True])
        .head(int(top_n))
        .reset_index(drop=True)
    )