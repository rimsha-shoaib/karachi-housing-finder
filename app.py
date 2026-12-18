"""
Karachi Housing Finder (Streamlit UI)
=====================================
Run:
  streamlit run app.py
"""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from housing_service import (
    find_similar_homes,
    query_all_listings,
    query_area_summary,
    query_empty_areas,
    run_housing_etl,
)

BASE_DIR = Path(__file__).parent
RAW_DIR = BASE_DIR / "data" / "raw"
DB_PATH = BASE_DIR / "data" / "cleaned" / "karachi_housing.db"

st.set_page_config(page_title="Karachi Housing Finder (Take-Home)", layout="wide")
st.title("Karachi Housing Finder — Week 2 Take-Home Exercise")
st.caption(
    "Scenario: Clean messy Karachi property listings into SQLite, "
    "match homes by Bedrooms + Sq Ft + Budget, and build 3 honest charts with 'How to read' captions."
)

areas_raw_df = pd.read_csv(RAW_DIR / "areas.csv")
listings_raw_df = pd.read_csv(RAW_DIR / "listings_raw.csv")

try:
    if "housing_report" not in st.session_state or not DB_PATH.exists():
        _, initial_report = run_housing_etl(areas_raw_df, listings_raw_df, DB_PATH)
        st.session_state["housing_report"] = initial_report
    report = st.session_state["housing_report"]
    listings_df = query_all_listings(DB_PATH)
    listings_df["price_per_sqft"] = (
        listings_df["price_crore"] * 10_000_000 / listings_df["sqft"]
    ).round(0)
except NotImplementedError as todo_err:
    st.warning(f"**Starter TODO:** {todo_err}")
    st.info("Complete Tasks 1–3 in `housing_service.py` first.")
    with st.expander("Preview Untouched Raw Data (`data/raw/`)", expanded=True):
        st.dataframe(listings_raw_df, use_container_width=True, hide_index=True)
    st.stop()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Raw Listings", report["raw_listings"])
col2.metric("Duplicates Removed", report["duplicates_removed"])
col3.metric("Bad / Outlier Prices Dropped", report["negative_prices_dropped"] + report["outlier_prices_dropped"])
col4.metric("Clean Karachi Homes", report["clean_listings"])

st.divider()

active_view = st.radio(
    "Select View:",
    options=[
        "1. Find Similar Homes (Matcher)",
        "2. Neighborhood SQL Explorer",
        "3. Honest EDA Charts (Task 4)",
        "4. Raw vs Clean ETL Audit",
    ],
    horizontal=True,
    key="takehome_housing_view",
)

if active_view == "1. Find Similar Homes (Matcher)":
    st.subheader("Pick Your Ideal Home Specs")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        target_bedrooms = st.radio("Bedrooms", options=[2, 3, 4, 5], index=1, horizontal=True, key="bed_choice")
    with c2:
        target_sqft = st.slider("Area (Sq Ft)", min_value=900, max_value=4500, value=1800, step=100, key="sqft_choice")
    with c3:
        target_price = st.slider(
            "Target Budget (PKR Crore)", min_value=1.0, max_value=12.0, value=3.8, step=0.2, key="price_choice"
        )
    with c4:
        area_options = ["All Areas"] + sorted(listings_df["area_name"].unique().tolist())
        selected_area = st.selectbox("Area Filter (optional)", area_options, key="area_filter")

    candidate_df = listings_df if selected_area == "All Areas" else listings_df[listings_df["area_name"] == selected_area]
    matches_df = find_similar_homes(
        candidate_df,
        target_bedrooms=target_bedrooms,
        target_sqft=target_sqft,
        target_price_crore=target_price,
        top_n=5,
    )
    st.dataframe(
        matches_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "price_per_sqft": st.column_config.NumberColumn("Price / Sq Ft (PKR)", format="localized"),
            "match_pct": st.column_config.ProgressColumn("Match %", format="%.1f%%", min_value=0, max_value=100),
        },
    )

elif active_view == "2. Neighborhood SQL Explorer":
    st.subheader("SQLite Joins & `HAVING`")
    min_listings = st.radio("Minimum Listings (`HAVING COUNT(*) >= ?`)", options=[1, 3, 4], index=0, horizontal=True)
    st.markdown("**Active Neighborhoods (`INNER JOIN + HAVING`):**")
    st.dataframe(query_area_summary(DB_PATH, min_listings=min_listings), use_container_width=True, hide_index=True)
    st.markdown("**Neighborhoods With ZERO Listings (`LEFT JOIN + IS NULL`):**")
    st.dataframe(query_empty_areas(DB_PATH), use_container_width=True, hide_index=True)

elif active_view == "3. Honest EDA Charts (Task 4)":
    st.subheader("Karachi Housing Market Charts")
    sns.set_theme(style="whitegrid")

    chart_col1, chart_col2 = st.columns(2)

    # Chart 1: Median price by neighborhood (y-axis starts at 0, value labels on bars)
    with chart_col1:
        st.markdown("**1. Median Price by Neighborhood (PKR Crore)**")
        median_by_area = (
            listings_df.groupby("area_name", as_index=False)["price_crore"]
            .median()
            .sort_values("price_crore", ascending=False)
        )
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        bars = sns.barplot(
            data=median_by_area,
            x="area_name",
            y="price_crore",
            hue="area_name",
            legend=False,
            ax=ax,
            palette="viridis",
        )
        ax.set_ylim(0, median_by_area["price_crore"].max() * 1.2)
        ax.set_xlabel("Neighborhood")
        ax.set_ylabel("Median Price (PKR Crore)")
        ax.tick_params(axis="x", rotation=25)
        for container in bars.containers:
            ax.bar_label(container, fmt="%.2f Cr", padding=3, fontsize=8.5)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.info("**How to read:** Shows the median asking price per neighborhood from a 0 baseline so comparisons are not exaggerated.")

    # Chart 2: Median price by bedrooms (2, 3, 4, 5 Bed, y-axis starts at 0)
    with chart_col2:
        st.markdown("**2. Median Price by Bedrooms (PKR Crore)**")
        bed_order = [2, 3, 4, 5]
        median_by_bed = (
            listings_df[listings_df["bedrooms"].isin(bed_order)]
            .groupby("bedrooms", as_index=False)["price_crore"]
            .median()
        )
        median_by_bed["bedrooms"] = pd.Categorical(median_by_bed["bedrooms"], categories=bed_order, ordered=True)
        median_by_bed = median_by_bed.sort_values("bedrooms")
        median_by_bed["bed_label"] = median_by_bed["bedrooms"].astype(str) + " Bed"

        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        bars = sns.barplot(
            data=median_by_bed,
            x="bed_label",
            y="price_crore",
            hue="bed_label",
            legend=False,
            ax=ax,
            palette="crest",
        )
        ax.set_ylim(0, median_by_bed["price_crore"].max() * 1.2)
        ax.set_xlabel("Bedrooms")
        ax.set_ylabel("Median Price (PKR Crore)")
        for container in bars.containers:
            ax.bar_label(container, fmt="%.2f Cr", padding=3, fontsize=8.5)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.info("**How to read:** Compares typical PKR Crore prices across 2- to 5-bedroom listings starting at 0.")

    # Chart 3: Scatter plot of sqft vs price_crore colored by Neighborhood
    st.markdown("**3. Area (Sq Ft) vs Price (PKR Crore)**")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    sns.scatterplot(
        data=listings_df,
        x="sqft",
        y="price_crore",
        hue="area_name",
        s=110,
        alpha=0.88,
        ax=ax,
    )
    ax.set_xlabel("Area (Sq Ft)")
    ax.set_ylabel("Price (PKR Crore)")
    ax.set_title("Sq Ft vs Price by Neighborhood")
    ax.legend(title="Neighborhood", loc="upper left")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.info("**How to read:** Every dot is one clean home. Further right = bigger square footage; higher up = higher asking price.")

else:
    st.subheader("Raw vs Clean ETL Audit")
    if st.button("Re-Run Repeatable ETL Pipeline", type="primary"):
        _, fresh_report = run_housing_etl(areas_raw_df, listings_raw_df, DB_PATH)
        st.session_state["housing_report"] = fresh_report
        st.success("ETL re-ran cleanly! Row counts remain identical.")
    left_col, right_col = st.columns([2, 1])
    with left_col:
        st.dataframe(listings_raw_df, use_container_width=True, hide_index=True)
    with right_col:
        st.json(report)