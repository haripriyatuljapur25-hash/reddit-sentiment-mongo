import time
from datetime import datetime, timezone
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st
from pymongo import MongoClient

st.set_page_config(page_title="Reddit Product Sentiment (Mongo)", layout="wide")

def to_dt(ts: float):
    return datetime.utcfromtimestamp(ts).replace(tzinfo=timezone.utc)

st.title("📈 Reddit Product Sentiment – MongoDB")

# --- Connection controls (sidebar) ---
mongo_uri = st.sidebar.text_input("Mongo URI", value="mongodb://localhost:27017")
db_name   = st.sidebar.text_input("DB name", value="reddit_sentiment")

client = MongoClient(mongo_uri)
db = client[db_name]
items = db["items"]
products = db["products"]

# --- Filters (sidebar) ---
with st.sidebar:
    st.subheader("Filters")
    hours = st.slider("Lookback Hours", 1, 168, 24)
    min_abs = st.slider("Min |compound|", 0.0, 1.0, 0.0, 0.05)
    refresh_sec = st.number_input("Auto-refresh seconds", min_value=5, max_value=120, value=10)
    weighted = st.checkbox("Use weighted sentiment", value=True)

    st.markdown("---")
    st.subheader("Alerts (Negative Spike)")
    alert_enabled = st.checkbox("Enable alerts", value=True)
    alert_window_mins = st.number_input("Window (minutes)", min_value=10, max_value=240, value=60, step=5)
    alert_min_posts = st.number_input("Min posts in window", min_value=3, max_value=200, value=10)
    alert_neg_threshold = st.number_input("Weighted avg ≤", min_value=-1.0, max_value=0.0, value=-0.30, step=0.05)
    alert_min_magnitude = st.number_input("Min |compound| per item", min_value=0.0, max_value=1.0, value=0.05, step=0.05)

# --- Query recent docs ---
cutoff = time.time() - hours * 3600
pipeline = [
    {"$match": {"created_utc": {"$gte": cutoff}}},
    {"$project": {
        "product_id": 1, "subreddit": 1, "created_utc": 1,
        "compound": "$sentiment.compound",
        "abs_comp": {"$abs": "$sentiment.compound"},
        "weight": 1,
        "title": 1, "body": 1, "url": 1
    }},
    {"$match": {"abs_comp": {"$gte": min_abs}}}
]

docs = list(items.aggregate(pipeline))
if not docs:
    st.info("No data yet. Start the ingestor and come back in a bit.")
    st.stop()

df = pd.DataFrame(docs)
df["created_dt"] = df["created_utc"].apply(to_dt)

# Map product names
prod_map = {p["_id"]: p.get("name", p["_id"]) for p in products.find({})}
df["product_name"] = df["product_id"].map(prod_map)

# ---- Sidebar filters that depend on data ----
# Product filter
prod_opts = sorted([p for p in df["product_name"].dropna().unique().tolist()])
sel_prods = st.sidebar.multiselect("Products", prod_opts, default=prod_opts)
if sel_prods:
    df = df[df["product_name"].isin(sel_prods)]

# Subreddit filter
all_subs = sorted([s for s in df["subreddit"].dropna().unique().tolist() if s])
default_pick = all_subs[:10] if len(all_subs) > 10 else all_subs
sel_subs = st.sidebar.multiselect("Subreddits", options=all_subs, default=default_pick)
if sel_subs:
    df = df[df["subreddit"].isin(sel_subs)]

# ======================
# 🔔 Negative-spike alerts (B2)
# ======================
if alert_enabled:
    window_cut = time.time() - alert_window_mins * 60
    recent = df[(df["created_utc"] >= window_cut) & (df["abs_comp"] >= alert_min_magnitude)].copy()

    if not recent.empty:
        def wavg(g):
            w = np.sum(g["weight"])
            return np.sum(g["compound"] * g["weight"]) / max(w, 1e-9)

        agg = recent.groupby("product_name").agg(
            n=("product_name", "count"),
            avg_comp=("compound", "mean"),
            w_avg_comp=("compound", lambda s: wavg(recent.loc[s.index])),
        ).reset_index()

        alerts = agg[(agg["n"] >= int(alert_min_posts)) & (agg["w_avg_comp"] <= float(alert_neg_threshold))] \
                 .sort_values(["w_avg_comp", "n"], ascending=[True, False])

        if not alerts.empty:
            st.error(f"⚠️ Negative sentiment spike detected for {len(alerts)} product(s) "
                     f"in last {alert_window_mins} min.")
            st.dataframe(alerts.rename(columns={
                "n": "posts_in_window",
                "w_avg_comp": "weighted_avg_comp",
                "avg_comp": "unweighted_avg_comp",
            }), use_container_width=True)

            with st.expander("Show most negative recent items for alerted products"):
                neg = recent[recent["product_name"].isin(alerts["product_name"])].sort_values("compound").copy()
                neg["title"] = neg.apply(
                    lambda r: f"[{(r['title'] or 'link')[:80]}]({r['url']})" if r.get("url") else (r["title"] or ""),
                    axis=1
                )
                st.dataframe(neg[["created_dt", "subreddit", "product_name", "compound", "title"]].head(150),
                             use_container_width=True)
        else:
            st.info("No negative spikes in the selected window.")
    else:
        st.info("No items in the alert window after filters.")

# --- Top summary: by product ---
col1, col2 = st.columns(2)
with col1:
    by_prod = df.groupby("product_name").agg(
        n=("product_id", "count"),
        mean_comp=("compound", "mean")
    ).reset_index().sort_values("n", ascending=False)
    st.subheader("Mentions by Product")
    st.dataframe(by_prod, use_container_width=True)
    st.plotly_chart(px.bar(by_prod, x="product_name", y="n", title="Mentions"),
                    use_container_width=True)

with col2:
    if weighted:
        g = df.groupby("product_name").apply(
            lambda g_: np.sum(g_["compound"] * g_["weight"]) / max(np.sum(g_["weight"]), 1e-9)
        ).reset_index(name="avg_comp")
    else:
        g = df.groupby("product_name")["compound"].mean().reset_index(name="avg_comp")
    g = g.sort_values("avg_comp", ascending=False)
    st.subheader("Average Sentiment by Product" + (" (Weighted)" if weighted else " (Unweighted)"))
    st.plotly_chart(px.bar(g, x="product_name", y="avg_comp", title="Avg compound"),
                    use_container_width=True)

# --- Subreddit-level insights ---
st.subheader("Sentiment by Subreddit" + (" (Weighted)" if weighted else " (Unweighted)"))
if weighted:
    by_sr = df.groupby("subreddit").apply(
        lambda g_: np.sum(g_["compound"] * g_["weight"]) / max(np.sum(g_["weight"]), 1e-9)
    ).reset_index(name="avg_comp")
else:
    by_sr = df.groupby("subreddit")["compound"].mean().reset_index(name="avg_comp")
by_sr = by_sr.sort_values("avg_comp", ascending=False)
st.plotly_chart(
    px.bar(by_sr, x="subreddit", y="avg_comp", title="Average Compound by Subreddit"),
    use_container_width=True
)

st.subheader("Top Subreddits per Product")
if weighted:
    grp = df.groupby(["product_name", "subreddit"]).apply(
        lambda g_: np.sum(g_["compound"] * g_["weight"]) / max(np.sum(g_["weight"]), 1e-9)
    ).reset_index(name="avg_comp")
else:
    grp = df.groupby(["product_name", "subreddit"])["compound"].mean().reset_index(name="avg_comp")
counts = df.groupby(["product_name", "subreddit"]).size().reset_index(name="n")
merged = grp.merge(counts, on=["product_name", "subreddit"], how="left")
topN = (
    merged.sort_values(["product_name", "n"], ascending=[True, False])
    .groupby("product_name")
    .head(5)
    .reset_index(drop=True)
)
st.dataframe(topN.rename(columns={"avg_comp": "avg_compound"}), use_container_width=True)

# ======================
# 🆚 B3: Head-to-head comparison
# ======================
st.subheader("Head-to-Head Comparison")
prods_for_compare = sorted(df["product_name"].dropna().unique().tolist())
if len(prods_for_compare) >= 2:
    c1, c2, c3 = st.columns(3)
    with c1:
        sel_a = st.selectbox("Product A", prods_for_compare, index=0, key="cmp_a")
    with c2:
        default_b = 1 if len(prods_for_compare) > 1 else 0
        sel_b = st.selectbox("Product B", prods_for_compare, index=default_b, key="cmp_b")
    with c3:
        show_window_mins = st.number_input("Mini-timeline window (min)", min_value=15, max_value=720, value=120, step=15)

    df_ab = df[df["product_name"].isin([sel_a, sel_b])].copy()

    # Volume
    vol = df_ab.groupby("product_name").size().reset_index(name="mentions")
    st.plotly_chart(px.bar(vol, x="product_name", y="mentions", title="Mentions (A vs B)"),
                    use_container_width=True)

    # Weighted vs Unweighted avg
    if weighted:
        comp = df_ab.groupby("product_name").apply(
            lambda g_: np.sum(g_["compound"] * g_["weight"]) / max(np.sum(g_["weight"]), 1e-9)
        ).reset_index(name="avg_comp")
    else:
        comp = df_ab.groupby("product_name")["compound"].mean().reset_index(name="avg_comp")
    st.plotly_chart(px.bar(comp, x="product_name", y="avg_comp", title="Average Sentiment (A vs B)"),
                    use_container_width=True)

    # Mini-timeline
    cutoff_ab = time.time() - show_window_mins * 60
    df_ab["bucket"] = df_ab["created_dt"].dt.floor("15min")
    df_ab = df_ab[df_ab["created_utc"] >= cutoff_ab]
    if weighted:
        t_ab = df_ab.groupby(["bucket", "product_name"]).apply(
            lambda g_: np.sum(g_["compound"] * g_["weight"]) / max(np.sum(g_["weight"]), 1e-9)
        ).reset_index(name="mean_compound")
    else:
        t_ab = df_ab.groupby(["bucket", "product_name"])["compound"].mean().reset_index(name="mean_compound")
    st.plotly_chart(
        px.line(t_ab, x="bucket", y="mean_compound", color="product_name",
                title=f"Mini-Timeline ({show_window_mins} min)"),
        use_container_width=True
    )
else:
    st.info("Need at least 2 products to compare head-to-head.")

# ======================
# 📊 B4: Sentiment distribution
# ======================
st.subheader("Sentiment Distribution (overlay)")
# Use currently filtered df; optionally limit to top N products by volume for readability
top_counts = df["product_name"].value_counts().index.tolist()
keep = top_counts[:6] if len(top_counts) > 6 else top_counts
df_dist = df[df["product_name"].isin(keep)].copy()

bins = st.slider("Histogram bins", 10, 100, 40, step=5)
st.plotly_chart(
    px.histogram(df_dist, x="compound", color="product_name",
                 nbins=bins, barmode="overlay", histnorm="probability density",
                 title="Compound Score Distribution"),
    use_container_width=True
)

# --- Timeline ---
st.subheader("Timeline (15-min buckets)")
df["bucket"] = df["created_dt"].dt.floor("15min")
if weighted:
    by_time = df.groupby(["bucket", "product_name"]).apply(
        lambda g_: np.sum(g_["compound"] * g_["weight"]) / max(np.sum(g_["weight"]), 1e-9)
    ).reset_index(name="mean_compound")
else:
    by_time = df.groupby(["bucket", "product_name"])["compound"].mean().reset_index(name="mean_compound")
st.plotly_chart(
    px.line(by_time, x="bucket", y="mean_compound", color="product_name",
            title="Mean Sentiment Over Time"),
    use_container_width=True
)

# --- Latest items ---
st.subheader("Latest Items")
show = df[["created_dt", "subreddit", "product_name", "compound", "title", "url"]] \
          .sort_values("created_dt", ascending=False).head(200).copy()
show["title"] = show.apply(
    lambda r: f"[{(r['title'] or 'link')[:80]}]({r['url']})" if r.get("url") else (r["title"] or ""),
    axis=1
)
st.dataframe(show[["created_dt", "subreddit", "product_name", "compound", "title"]],
             use_container_width=True)

# --- Auto refresh ---
if refresh_sec:
    st.experimental_rerun()
