import io
import time
from datetime import datetime, timezone
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from pymongo import MongoClient

st.set_page_config(page_title="Product Insights (Reddit Sentiment)", layout="wide")

# ---------- Helpers ----------
def to_dt(ts: float):
    return datetime.utcfromtimestamp(ts).replace(tzinfo=timezone.utc)

def weighted_avg(compounds: np.ndarray, weights: np.ndarray) -> float:
    if len(compounds) == 0:
        return 0.0
    w = float(np.sum(weights))
    return float(np.sum(compounds * weights) / max(w, 1e-9))

def bytes_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")

def bytes_excel(df: pd.DataFrame, filename: str = "export.xlsx") -> bytes:
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="xlsxwriter") as writer:
        df.to_excel(writer, sheet_name="data", index=False)
    return bio.getvalue()

def ensure_packages():
    missing = []
    try:
        import kaleido  # noqa
    except Exception:
        missing.append("kaleido")
    try:
        import reportlab  # noqa
    except Exception:
        missing.append("reportlab")
    return missing

# Basic keyword tag rules (extend freely)
TAG_RULES: Dict[str, List[str]] = {
    "battery": ["battery", "drain", "charging", "charge", "mAh", "fast charge"],
    "camera": ["camera", "photo", "video", "hdr", "zoom", "portrait", "ultrawide"],
    "heating": ["heat", "heating", "overheat", "hot", "thermal"],
    "price": ["price", "expensive", "cost", "pricing", "overpriced", "deal", "discount"],
    "performance": ["lag", "slow", "stutter", "performance", "benchmark", "fps"],
    "network": ["signal", "network", "5g", "lte", "wifi", "bluetooth"],
    "design": ["design", "build", "bezels", "screen", "display", "scratch"],
    "software": ["android", "ios", "update", "bug", "os", "ui"],
    "support": ["warranty", "service", "support", "return", "repair"],
}

def extract_tags(text: str) -> List[str]:
    if not text:
        return []
    t = text.lower()
    found = []
    for tag, keys in TAG_RULES.items():
        if any(k in t for k in keys):
            found.append(tag)
    return found

def highlight_keywords(text: str, query: str) -> str:
    if not text:
        return ""
    if not query.strip():
        return text[:200]
    q = query.lower().strip()
    # Simple emphasis by surrounding with **...** (Streamlit renders markdown in table cells as plain text,
    # but it still helps visually when copying. For clickable title we use Markdown in a separate column.)
    idx = text.lower().find(q)
    if idx == -1:
        return text[:200]
    start = max(0, idx - 50)
    end = min(len(text), idx + len(q) + 50)
    snippet = text[start:end]
    return snippet.replace(text[idx:idx+len(q)], text[idx:idx+len(q)].upper())

# ---------- Sidebar: Connection + Controls ----------
st.sidebar.header("Connection")
mongo_uri = st.sidebar.text_input("Mongo URI", value="mongodb://localhost:27017")
db_name   = st.sidebar.text_input("DB Name", value="reddit_sentiment")

client = MongoClient(mongo_uri)
db = client[db_name]
items = db["items"]
products = db["products"]

st.sidebar.header("Controls")
hours = st.sidebar.slider("Lookback Hours", 1, 168, 24)
prev_hours = st.sidebar.slider("Prev Window (for delta)", 1, 168, 24)
min_abs = st.sidebar.slider("Min |compound|", 0.0, 1.0, 0.0, 0.05)
weighted = st.sidebar.checkbox("Use weighted sentiment", value=True)
refresh_sec = st.sidebar.number_input("Auto-refresh seconds", min_value=0, max_value=180, value=10)

# Product picker (S1: search will be applied INSIDE this selection)
prod_map = {p["_id"]: p.get("name", p["_id"]) for p in products.find({})}
prod_names = sorted(list(set(prod_map.values())))
sel_product = st.sidebar.selectbox("Product", prod_names) if prod_names else None

# S1 Search: only inside selected product
free_search = st.sidebar.text_input("Search within selected product (title/body/alias)", value="")

# Tag filter
st.sidebar.subheader("Tags")
all_tags = sorted(list(TAG_RULES.keys()))
sel_tags = st.sidebar.multiselect("Filter by tags (optional)", all_tags, default=[])

# ---------- Data Query ----------
now_ts = time.time()
cutoff = now_ts - hours * 3600
cutoff_prev = now_ts - (hours + prev_hours) * 3600

pipeline = [
    {"$match": {"created_utc": {"$gte": cutoff_prev}}},
    {"$project": {
        "product_id": 1,
        "subreddit": 1,
        "created_utc": 1,
        "compound": "$sentiment.compound",
        "abs_comp": {"$abs": "$sentiment.compound"},
        "weight": 1,
        "title": 1, "body": 1, "url": 1,
        "matched_alias": 1
    }},
    {"$match": {"abs_comp": {"$gte": min_abs}}}
]
docs = list(items.aggregate(pipeline))
if not docs:
    st.info("No data available in the selected time range. Keep the ingestor running a bit longer.")
    st.stop()

df = pd.DataFrame(docs)
df["created_dt"] = df["created_utc"].apply(to_dt)
df["product_name"] = df["product_id"].map(prod_map)

# ---------- Filter to selected product (S1) ----------
if sel_product:
    df = df[df["product_name"] == sel_product]

# ---------- Search within selected product (S1) ----------
if free_search.strip():
    q = free_search.strip().lower()
    df = df[
        df.get("matched_alias", "").astype(str).str.lower().str.contains(q, na=False) |
        df.get("title", "").astype(str).str.lower().str.contains(q, na=False) |
        df.get("body", "").astype(str).str.lower().str.contains(q, na=False)
    ]

# ---------- Auto-tagging ----------
df["tags"] = (df["title"].fillna("") + " " + df["body"].fillna("")).apply(extract_tags)

if sel_tags:
    df = df[df["tags"].apply(lambda tags: any(t in tags for t in sel_tags))]

# ---------- Split current vs previous window ----------
df_curr = df[df["created_utc"] >= cutoff].copy()
df_prev = df[(df["created_utc"] >= cutoff_prev) & (df["created_utc"] < cutoff)].copy()

st.title("🔎 Product Insights")

if df_curr.empty and df_prev.empty:
    st.warning("No matching data for this product/search in the selected window. "
               "Try increasing Lookback Hours or clearing the search/tags.")
    st.stop()

# ---------- KPIs ----------
def kpis(curr: pd.DataFrame, prev: pd.DataFrame):
    n_now, n_prev = len(curr), len(prev)
    if weighted:
        avg_now = weighted_avg(curr["compound"].to_numpy(), curr["weight"].to_numpy()) if n_now else 0.0
        avg_prev = weighted_avg(prev["compound"].to_numpy(), prev["weight"].to_numpy()) if n_prev else 0.0
    else:
        avg_now = float(curr["compound"].mean()) if n_now else 0.0
        avg_prev = float(prev["compound"].mean()) if n_prev else 0.0
    return (n_now, n_now - n_prev), (avg_now, avg_now - avg_prev)

(m_now, m_delta), (s_now, s_delta) = kpis(df_curr, df_prev)

c1, c2, c3 = st.columns(3)
with c1:
    st.metric("Mentions (current window)", m_now, delta=m_delta)
with c2:
    st.metric("Average Sentiment" + (" (weighted)" if weighted else ""), round(s_now, 3), delta=round(s_delta, 3))
with c3:
    st.metric("Window (hrs) / Prev (hrs)", f"{hours} / {prev_hours}")

# ---------- Timeline ----------
st.subheader("Timeline (15-min buckets)")
df_curr["bucket"] = df_curr["created_dt"].dt.floor("15min")
if not df_curr.empty:
    if weighted:
        tline = df_curr.groupby("bucket").apply(
            lambda g: weighted_avg(g["compound"].to_numpy(), g["weight"].to_numpy())
        ).reset_index(name="mean_compound")
    else:
        tline = df_curr.groupby("bucket")["compound"].mean().reset_index(name="mean_compound")
    fig_timeline = px.line(tline, x="bucket", y="mean_compound",
                           title=f"Sentiment over time – {sel_product or 'Selected Product'}")
    st.plotly_chart(fig_timeline, use_container_width=True)
else:
    fig_timeline = None
    st.info("No data in the current window for the selected product/search.")

# ---------- Subreddit breakdown ----------
st.subheader("Subreddit Breakdown")
if not df_curr.empty:
    if weighted:
        by_sr = df_curr.groupby("subreddit").apply(
            lambda g: weighted_avg(g["compound"].to_numpy(), g["weight"].to_numpy())
        ).reset_index(name="avg_comp")
    else:
        by_sr = df_curr.groupby("subreddit")["compound"].mean().reset_index(name="avg_comp")
    by_sr = by_sr.sort_values("avg_comp", ascending=False)
    fig_sr_sent = px.bar(by_sr, x="subreddit", y="avg_comp",
                         title="Average Sentiment by Subreddit")
    st.plotly_chart(fig_sr_sent, use_container_width=True)

    vol_sr = df_curr["subreddit"].value_counts().reset_index()
    vol_sr.columns = ["subreddit", "mentions"]
    fig_sr_vol = px.bar(vol_sr, x="subreddit", y="mentions",
                        title="Mentions by Subreddit")
    st.plotly_chart(fig_sr_vol, use_container_width=True)
else:
    fig_sr_sent = None
    fig_sr_vol = None
    st.info("No subreddit data to display.")

# ---------- Sentiment by Tag + Mentions by Tag ----------
st.subheader("Tag Insights")
exploded = df_curr.explode("tags")
tag_counts = exploded["tags"].value_counts().reset_index()
tag_counts.columns = ["tag", "mentions"]
tag_counts = tag_counts[tag_counts["tag"].notna()]

if not tag_counts.empty:
    if weighted:
        tag_sent = exploded.dropna(subset=["tags"]).groupby("tags").apply(
            lambda g: weighted_avg(g["compound"].to_numpy(), g["weight"].to_numpy())
        ).reset_index(name="avg_comp")
    else:
        tag_sent = exploded.dropna(subset=["tags"]).groupby("tags")["compound"].mean().reset_index(name="avg_comp")

    cta, ctb = st.columns(2)
    with cta:
        st.plotly_chart(px.bar(tag_counts.sort_values("mentions", ascending=False),
                               x="tag", y="mentions", title="Mentions by Tag"),
                        use_container_width=True)
    with ctb:
        st.plotly_chart(px.bar(tag_sent.sort_values("avg_comp", ascending=False),
                               x="tags", y="avg_comp", title="Average Sentiment by Tag"),
                        use_container_width=True)
else:
    st.info("No tags matched your posts. Add more tag rules to TAG_RULES.")

# ---------- Recent items (with search highlighting) ----------
st.subheader("Recent Items")
tbl = df_curr[["created_dt", "subreddit", "compound", "title", "body", "url", "matched_alias", "weight"]] \
         .sort_values("created_dt", ascending=False).head(200).copy()

# Make a compact preview with search highlighting for body
tbl["preview"] = tbl.apply(
    lambda r: highlight_keywords((r.get("body") or r.get("title") or ""), free_search), axis=1
)
# Clickable title column
tbl["title_md"] = tbl.apply(
    lambda r: (f"[{(r['title'] or 'link')[:90]}]({r['url']})" if r.get("url") else (r["title"] or "")), axis=1
)

st.dataframe(
    tbl[["created_dt", "subreddit", "compound", "weight", "matched_alias", "title_md", "preview"]],
    use_container_width=True
)

# ---------- Exports ----------
st.subheader("Export")
csv_bytes = bytes_csv(df_curr)
xlsx_bytes = bytes_excel(df_curr)

col_e1, col_e2, col_e3 = st.columns(3)
with col_e1:
    st.download_button("⬇️ Download CSV", data=csv_bytes, file_name="product_insights.csv", mime="text/csv")
with col_e2:
    st.download_button("⬇️ Download Excel", data=xlsx_bytes, file_name="product_insights.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

with col_e3:
    if st.button("🧾 Generate PDF Report"):
        missing = ensure_packages()
        if missing:
            st.warning(f"Install needed packages to enable PDF: pip install {' '.join(missing)}")
        else:
            # Build a simple PDF report (KPIs + two charts)
            from reportlab.lib.pagesizes import A4
            from reportlab.pdfgen import canvas
            from reportlab.lib.units import cm
            from reportlab.lib.utils import ImageReader

            # Save charts as images via kaleido if available
            figs_to_export = []
            if fig_timeline is not None:
                figs_to_export.append(("timeline.png", fig_timeline))
            if fig_sr_sent is not None:
                figs_to_export.append(("sent_by_subreddit.png", fig_sr_sent))

            img_buffers = []
            for fname, fig in figs_to_export:
                try:
                    buf = io.BytesIO()
                    fig.write_image(buf, format="png", engine="kaleido", scale=2)
                    buf.seek(0)
                    img_buffers.append((fname, buf))
                except Exception as e:
                    st.warning(f"Could not snapshot chart {fname}: {e}")

            # Build PDF
            out = io.BytesIO()
            c = canvas.Canvas(out, pagesize=A4)
            width, height = A4

            # Header
            c.setFont("Helvetica-Bold", 16)
            c.drawString(2*cm, height - 2*cm, f"Product Insights Report — {sel_product or 'Selected Product'}")
            c.setFont("Helvetica", 10)
            c.drawString(2*cm, height - 2.7*cm,
                         f"Window: {hours}h (prev {prev_hours}h)   Weighted: {weighted}    Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

            # KPIs
            c.setFont("Helvetica-Bold", 12)
            c.drawString(2*cm, height - 3.7*cm, "KPIs")
            c.setFont("Helvetica", 11)
            c.drawString(2.5*cm, height - 4.4*cm, f"Mentions: {m_now}  (Δ {m_delta:+})")
            c.drawString(2.5*cm, height - 5.1*cm, f"Avg Sentiment: {s_now:.3f}  (Δ {s_delta:+.3f})")

            y = height - 6.0*cm
            for name, buf in img_buffers:
                try:
                    img = ImageReader(buf)
                    img_w = width - 4*cm
                    img_h = img_w * 0.5  # keep it moderate size
                    if y - img_h < 2*cm:
                        c.showPage()
                        y = height - 2*cm
                    c.drawImage(img, 2*cm, y - img_h, width=img_w, height=img_h, preserveAspectRatio=True, mask='auto')
                    y -= (img_h + 0.8*cm)
                except Exception as e:
                    c.setFont("Helvetica", 10)
                    c.drawString(2*cm, y, f"[Chart failed: {name} — {e}]")
                    y -= 0.7*cm

            c.showPage()
            c.save()
            out.seek(0)
            st.download_button("⬇️ Download PDF Report", data=out.getvalue(),
                               file_name="product_insights.pdf", mime="application/pdf")

# ---------- Auto-refresh ----------
if refresh_sec:
    st.experimental_rerun()
