Karachi Housing Finder (Assignment 2)

An end-to-end Python data engineering and analytics app for "Karachi Housing Finder", built with "pandas", "NumPy", "SQLite", "Matplotlib/Seaborn", and "Streamlit". It cleans messy property listings into a repeatable SQLite database, supports SQL join exploration, ranks homes with a min-max-scaled Euclidean matcher, and provides honest exploratory data analysis (EDA) charts.

Project Structure:

Assignment2/
├── app.py                     # 4-view Streamlit UI
├── housing_service.py         # ETL pipeline, SQLite queries, and similarity matcher
├── README.md
├── .gitignore
├── data/
│   ├── raw/
│   │   ├── areas.csv          # Reference Karachi neighborhoods & zones
│   │   └── listings_raw.csv   # Untouched raw listings input
│   └── cleaned/
│       ├── karachi_housing.db # SQLite DB (areas & listings tables)
│       └── quality_report.json
└── tests/
    └── test_housing.py        # Assignment pytest suite

Key Features:
Repeatable ETL (run_housing_etl):

Leaves data/raw/ untouched.

Deduplicates listings by listing_id.

Normalizes raw neighborhood strings (AREA_MAP) and maps area_id.

Drops non-positive prices (<= 0) and upper IQR price outliers (Q3 + 1.5 * IQR).

Preserves missing year_built values (no blind dropna()).

Writes areas and listings tables to SQLite and exports data/cleaned/quality_report.json.

SQLite Analytics:

query_all_listings: INNER JOIN between listings and areas.

query_area_summary: INNER JOIN + GROUP BY + parameterized HAVING COUNT(l.listing_id) >= ?.

query_empty_areas: LEFT JOIN + WHERE l.listing_id IS NULL (surfaces zero-listing areas such as Bahria Town).

Similarity Matcher (find_similar_homes):

Min-max normalizes bedrooms, sqft, and price_crore.

Computes Euclidean distance to the buyer's target specs, converts to match_pct (0–100%), and calculates price_per_sqft.

Streamlit UI (app.py):

Find Similar Homes (Matcher)

Neighborhood SQL Explorer

Honest EDA Charts (zero-baseline bar charts with value labels + scatter plot, each with "How to read" captions)

Raw vs Clean ETL Audit (with one-click ETL re-run)

Setup & Usage
Install dependencies (in your active Python/virtual environment):

Bash
pip install pytest streamlit pandas numpy seaborn matplotlib
Run tests:

Bash
python -m pytest -v tests/test_housing.py
Launch the Streamlit app:

Bash
python -m streamlit run app.py
Git Notes
Keep local environments and caches out of version control using .gitignore:

Code snippet
.venv/
.venv-1/
__pycache__/
*.py[cod]
.pytest_cache/
