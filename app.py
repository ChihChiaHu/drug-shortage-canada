"""Canadian Drug Shortage Monitor (Streamlit dashboard).

Run locally:  streamlit run app.py
The app only reads the precomputed tables in data/dashboard/ (built by
src/dashboard/build_dashboard_data.py through run_all.py). It never fits a model
and never calls the Health Canada API, so it needs no credentials.
"""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data" / "dashboard"
INK, INK2, GRID = "#1f1e1c", "#52514e", "#ecebe7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#8e5cd9", "#d9a400", "#d6489a"]
RISK_COLORS = {"High": "#c8412b", "Medium": "#d9a400", "Low": "#1baf7a"}

st.set_page_config(page_title="Canadian Drug Shortage Monitor", layout="wide")


@st.cache_data
def load():
    w = pd.read_csv(DATA / "watchlist.csv", dtype={"din8": str},
                    parse_dates=["created_date", "actual_start_date"])
    trends = pd.read_csv(DATA / "trends_monthly.csv", parse_dates=["month"])
    co = pd.read_csv(DATA / "company_clusters.csv")
    atc = pd.read_csv(DATA / "atc4_clusters.csv")
    kpis = json.loads((DATA / "kpis.json").read_text())
    return w, trends, co, atc, kpis


def themed(chart: alt.Chart) -> alt.Chart:
    return (chart.configure_axis(gridColor=GRID, domainColor="#c9c8c2", labelColor=INK2,
                                 titleColor=INK2, labelFontSize=11, titleFontSize=11)
            .configure_view(strokeWidth=0)
            .configure_legend(labelColor=INK2, titleColor=INK2, orient="top"))


w, trends, co, atc, kpis = load()

st.title("Canadian Drug Shortage Monitor")
st.caption(f"Health Canada shortage reports linked to the Drug Product Database and CIHI formulary "
           f"coverage. Data snapshot: {kpis['snapshot']}. ALY6630 Group 1.")

tab_over, tab_watch, tab_risk, tab_method = st.tabs(
    ["Overview", "Open shortage watchlist", "Company and drug class risk", "How the scores work"])

# ---------------------------------------------------------------- overview
with tab_over:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Open shortages", f"{kpis['open_shortages']:,}",
              help=f"Excludes {kpis['open_likely_stale']} reports open over 5 years with no recent update.")
    c2.metric("Open with no available alternative", f"{kpis['open_no_alternative']:,}",
              help="No other marketed product with the same ingredient, strength and route that is not "
                   "itself in shortage.")
    c3.metric("Likely still open in 90 days", f"{kpis['open_high_risk']:,}",
              help="Survival model (RQ1) probability of at least 70%.")
    c4.metric("New reports, last 90 days", f"{kpis['new_reports_last_90d']:,}")

    left, right = st.columns(2)
    new_cols = [c for c in trends.columns if c.startswith("new_")]
    t = trends.assign(new_reports=trends[new_cols].sum(axis=1))
    with left:
        st.subheader("Shortages open at the end of each month")
        ch = alt.Chart(t).mark_line(strokeWidth=2, color=SERIES[0]).encode(
            x=alt.X("month:T", title=None),
            y=alt.Y("open_at_month_end:Q", title="Open shortages"),
            tooltip=[alt.Tooltip("month:T", format="%b %Y"), alt.Tooltip("open_at_month_end:Q", title="Open")])
        st.altair_chart(themed(ch), width="stretch")
    with right:
        st.subheader("New reports per month")
        ch = alt.Chart(t).mark_bar(color=SERIES[0], cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
            x=alt.X("month:T", title=None),
            y=alt.Y("new_reports:Q", title="New reports"),
            tooltip=[alt.Tooltip("month:T", format="%b %Y"), alt.Tooltip("new_reports:Q", title="Reports")])
        st.altair_chart(themed(ch), width="stretch")

    st.subheader("Reported reason of new reports, by year")
    by_year = (trends.assign(year=trends["month"].dt.year).groupby("year")[new_cols].sum()
               .rename(columns=lambda c: c.replace("new_", "")))
    share = (by_year.div(by_year.sum(axis=1), axis=0).reset_index()
             .melt("year", var_name="reason", value_name="share"))
    order = by_year.sum().sort_values(ascending=False).index.tolist()
    ch = alt.Chart(share).mark_line(point=alt.OverlayMarkDef(size=40), strokeWidth=2).encode(
        x=alt.X("year:O", title=None),
        y=alt.Y("share:Q", title="Share of new reports", axis=alt.Axis(format="%")),
        color=alt.Color("reason:N", sort=order, title="Reason",
                        scale=alt.Scale(domain=order, range=(SERIES + ["#8f8e89"] * 6)[:len(order)])),
        tooltip=["year:O", "reason:N", alt.Tooltip("share:Q", format=".1%")])
    st.altair_chart(themed(ch), width="stretch")
    st.caption("2026 covers January to October only.")

# ---------------------------------------------------------------- watchlist
with tab_watch:
    st.markdown("Shortages still open on the snapshot date. The list starts with products that have no "
                "available alternative, then by how likely they are to stay open for another 90 days. "
                "Click a column header to sort differently.")
    f1, f2, f3, f4 = st.columns([1, 1, 1.4, 1])
    atc_opts = sorted(w["atc1"].dropna().unique())
    pick_atc = f1.multiselect("Drug group (ATC level 1)", atc_opts)
    pick_reason = f2.multiselect("Reported reason", sorted(w["reason"].dropna().unique()))
    pick_co = f3.multiselect("Company", sorted(w["company"].dropna().unique()))
    pick_risk = f4.multiselect("Risk band", ["High", "Medium", "Low"])
    g1, g2, g3 = st.columns([1, 1, 2])
    no_alt = g1.toggle("Only shortages with no available alternative")
    show_stale = g2.toggle("Include likely stale reports", help="Open over 5 years with no update in the last "
                                                                "year, or marked cancelled.")
    search = g3.text_input("Search brand or ingredient", placeholder="e.g. amoxicillin")

    v = w.copy()
    if not show_stale:
        v = v[~v["likely_stale"]]
    if pick_atc:
        v = v[v["atc1"].isin(pick_atc)]
    if pick_reason:
        v = v[v["reason"].isin(pick_reason)]
    if pick_co:
        v = v[v["company"].isin(pick_co)]
    if pick_risk:
        v = v[v["risk_band"].isin(pick_risk)]
    if no_alt:
        v = v[v["alt_available"].fillna(0) == 0]
    if search:
        s = search.strip().lower()
        v = v[v["brand"].fillna("").str.lower().str.contains(s, regex=False)
              | v["ingredients"].fillna("").str.lower().str.contains(s, regex=False)]

    v = v.sort_values(["alt_available", "p_open_90d"], ascending=[True, False], na_position="first")
    st.write(f"**{len(v):,}** open shortages match.")
    cols = ["brand", "strength", "p_open_90d", "risk_band", "p_day90_at_report", "days_open",
            "alt_available", "alt_in_shortage", "public_plans", "reason", "company", "ingredients",
            "dosage_form", "atc4", "actual_start_date", "din8"]
    st.dataframe(
        v[cols], hide_index=True, width="stretch", height=520,
        column_config={
            "brand": "Brand", "ingredients": "Ingredients", "strength": "Strength",
            "dosage_form": "Form", "company": "Company", "atc4": "ATC class", "reason": "Reason",
            "actual_start_date": st.column_config.DateColumn("Started", format="YYYY-MM-DD"),
            "days_open": st.column_config.NumberColumn("Days open"),
            "alt_available": st.column_config.NumberColumn(
                "Available alternatives", help="Same ingredient, strength and route, marketed and not in shortage"),
            "alt_in_shortage": st.column_config.NumberColumn("Alternatives also short"),
            "public_plans": st.column_config.NumberColumn("Public plans covering", help="Out of 11 CIHI plans"),
            "p_open_90d": st.column_config.ProgressColumn(
                "Still open in 90 days", format="percent", min_value=0, max_value=1,
                help="RQ1 survival model, given how long the shortage has lasted so far"),
            "risk_band": "Risk band",
            "p_day90_at_report": st.column_config.ProgressColumn(
                "Day-90 risk at report", format="percent", min_value=0, max_value=1,
                help="RQ2 model; shown only for reports filed in the last 90 days"),
            "din8": "DIN",
        })
    st.download_button("Download this list (CSV)", v[cols].to_csv(index=False).encode(),
                       file_name="open_shortages_filtered.csv", mime="text/csv")

# ---------------------------------------------------------------- RQ3
with tab_risk:
    st.markdown("Companies and drug classes grouped by how often their products go short "
                "(per 100 marketed product-years), how long shortages last, how many are repeats, "
                "and the mix of reported reasons (RQ3, k-means clustering).")
    unit = st.radio("Group", ["Companies", "Drug classes (ATC level 4)"], horizontal=True)
    d = co if unit == "Companies" else atc
    key = d.columns[0]
    profiles = d["profile"].value_counts().index.tolist()
    left, right = st.columns(2)
    with left:
        ch = alt.Chart(d).mark_circle(opacity=0.8, stroke="white", strokeWidth=1).encode(
            x=alt.X("rate_per_100py:Q", title="Shortages per 100 product-years",
                    scale=alt.Scale(type="log", domain=[1, 300], clamp=True),
                    axis=alt.Axis(values=[1, 3, 10, 30, 100, 300], format="~s")),
            y=alt.Y("median_resolved_days:Q", title="Median shortage length (days)",
                    scale=alt.Scale(type="log", domain=[10, 3000], clamp=True),
                    axis=alt.Axis(values=[10, 30, 100, 300, 1000, 3000], format="~s")),
            size=alt.Size("product_years:Q", title="Product-years", legend=None, scale=alt.Scale(range=[30, 600])),
            color=alt.Color("profile:N", title="Cluster", sort=profiles,
                            scale=alt.Scale(domain=profiles, range=SERIES[:len(profiles)]),
                            legend=alt.Legend(orient="bottom", columns=2, labelLimit=320)),
            tooltip=[alt.Tooltip(f"{key}:N", title="Name"), "profile:N",
                     alt.Tooltip("rate_per_100py:Q", format=".1f", title="Per 100 product-years"),
                     alt.Tooltip("median_resolved_days:Q", format=".0f", title="Median days"),
                     alt.Tooltip("share_in_shortage_day90:Q", format=".0%", title="Still short on day 90"),
                     alt.Tooltip("share_repeat:Q", format=".0%", title="Repeat shortages"),
                     alt.Tooltip("shortages:Q", title="Shortages")]).properties(height=430)
        st.altair_chart(themed(ch), width="stretch")
        st.caption("Both axes use a log scale. Hover a point for details.")
    with right:
        summary = d.groupby("profile").agg(
            members=(key, "size"), per_100py=("rate_per_100py", "median"),
            median_days=("median_resolved_days", "median"),
            day90=("share_in_shortage_day90", "mean"), repeat=("share_repeat", "mean")).sort_values(
            "per_100py", ascending=False).reset_index()
        st.dataframe(summary, hide_index=True, width="stretch", column_config={
            "profile": "Cluster", "members": "Members",
            "per_100py": st.column_config.NumberColumn("Per 100 py", format="%.1f"),
            "median_days": st.column_config.NumberColumn("Median days", format="%.0f"),
            "day90": st.column_config.NumberColumn("Day-90 share", format="percent"),
            "repeat": st.column_config.NumberColumn("Repeat share", format="percent")})
        pick = st.selectbox("Look up one", sorted(d[key].astype(str)), index=None,
                            placeholder="Type a company or ATC code")
        if pick:
            r = d[d[key].astype(str) == pick].iloc[0]
            st.markdown(f"**{pick}** is in the cluster **{r['profile']}**.")
            m1, m2, m3 = st.columns(3)
            m1.metric("Per 100 product-years", f"{r['rate_per_100py']:.1f}")
            m2.metric("Median days", f"{r['median_resolved_days']:.0f}")
            m3.metric("Repeat share", f"{r['share_repeat']:.0%}")
    if unit != "Companies":
        st.info("Drug class clusters were less stable than company clusters (agreement between k-means "
                "and Ward ARI 0.14), so read them as a description, not as firm groups.")

# ---------------------------------------------------------------- method
with tab_method:
    st.markdown(f"""
**Data.** {kpis['reports_total']:,} Health Canada shortage reports (March 2017 to October 2026),
linked to the Drug Product Database for available alternatives and to CIHI formulary data for
public plan coverage. Snapshot date {kpis['snapshot']}.

**Still open in 90 days (RQ1).** A Cox survival model stratified by reported reason, with delayed
entry for late reports. For each open shortage it estimates the chance of still being open 90 days
after the snapshot, given how long it has already lasted. On 2024 to 2026 test data the model ranked
shortage length correctly about 62% of the time (C-index 0.619, versus 0.556 for a reason-only model).
Bands: High at least 70%, Medium 40% to 70%, Low under 40%.

**Day-90 risk at report (RQ2).** A gradient boosting model that uses only information fixed on the
report date (company, drug group, alternatives, coverage, history). Shown only for reports filed in
the last 90 days. Test PR AUC 0.51, versus 0.40 for a reason-only model, so treat it as a ranking aid,
not a forecast for a single product.

**Company and class clusters (RQ3).** k-means on standardized rate, duration, day-90 share, repeat
share and reason mix, for units with at least 50 marketed product-years and 10 shortages.

**Limits.** Reports are filed by companies and can be updated late; open reports older than 5 years
without recent updates are hidden by default. Scores describe groups of reports and are not advice
for patients or prescribers.

Code, tests and pipeline: see the project GitHub repository.
""")
