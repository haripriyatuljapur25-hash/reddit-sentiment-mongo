from __future__ import annotations
import os, time, csv, tomllib
from datetime import datetime, timezone
from typing import List, Tuple

import praw
from pymongo import MongoClient, ASCENDING, DESCENDING
from pymongo.errors import DuplicateKeyError
from rapidfuzz import fuzz  # NEW: fuzzy matching

from .sentiment import clean_text, score, compute_weight

CFG_PATH = os.environ.get("REDDIT_SENTIMENT_CONFIG", "config.toml")

def load_config(path: str) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)

def now_utc_ts() -> float:
    return datetime.now(timezone.utc).timestamp()

def load_products(csv_path: str) -> List[Tuple[str, str, list]]:
    out = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            aliases = [a.strip().lower() for a in row["aliases"].split(",")]
            out.append((row["product_id"], row["product_name"], [a for a in aliases if a]))
    return out

# ---------- Matching (exact + fuzzy) ----------
def build_matcher(products):
    pairs = []
    for pid, _, aliases in products:
        for a in aliases:
            if a:
                pairs.append((pid, a.lower()))
    # prefer longer aliases first
    pairs.sort(key=lambda x: len(x[1]), reverse=True)
    return pairs

def first_product_match(text: str, pairs, fuzzy_threshold: int = 85):
    """
    Return (product_id, matched_alias, is_exact).
    1) Try exact substring
    2) Fallback to fuzzy token_set_ratio >= threshold
    """
    tl = text.lower()
    # exact
    for pid, alias in pairs:
        if alias in tl:
            return pid, alias, True
    # fuzzy
    best = (None, None, 0)
    for pid, alias in pairs:
        sc = fuzz.token_set_ratio(alias, tl)
        if sc > best[2]:
            best = (pid, alias, sc)
    if best[2] >= int(fuzzy_threshold):
        return best[0], best[1], False
    return None, None, False

# ------------------------------------------------

def main():
    cfg = load_config(CFG_PATH)

    # --- Reddit: use client credentials only (no username/password) ---
    reddit = praw.Reddit(
        client_id=cfg["reddit"]["client_id"],
        client_secret=cfg["reddit"]["client_secret"],
        user_agent=cfg["reddit"]["user_agent"],
    )

    # --- Tracking config ---
    subs = cfg["tracking"]["subreddits"]
    # accept "a,b,c" OR "a+b+c"
    subs = subs.replace(",", "+").replace(" ", "")
    include_keywords = set([k.lower() for k in cfg["tracking"].get("include_keywords", []) if k])
    max_age_hours = float(cfg["tracking"].get("max_age_hours", 72))

    # --- Weighting config ---
    weights_cfg = cfg.get("weights", {})
    sub_map = {k.lower(): float(v) for k, v in weights_cfg.get("subreddit", {}).items()}
    half_life = float(weights_cfg.get("half_life_hours", 24))
    fuzzy_threshold = int(weights_cfg.get("fuzzy_threshold", 85))

    # --- MongoDB ---
    client = MongoClient(cfg["storage"]["mongo_uri"])
    db = client[cfg["storage"]["db_name"]]
    items = db["items"]
    products_col = db["products"]

    # indexes
    items.create_index([("rid", ASCENDING)], unique=True)
    items.create_index([("created_utc", DESCENDING)])
    items.create_index([("product_id", ASCENDING), ("created_utc", DESCENDING)])
    items.create_index([("subreddit", ASCENDING), ("created_utc", DESCENDING)])

    # seed products
    products = load_products("data/products.csv")
    for pid, name, aliases in products:
        products_col.update_one({"_id": pid}, {"$set": {"name": name, "aliases": aliases}}, upsert=True)
    pairs = build_matcher(products)

    def item_too_old(created_utc: float) -> bool:
        return (now_utc_ts() - created_utc) > (max_age_hours * 3600)

    def maybe_process(kind: str, obj):
        created = float(getattr(obj, "created_utc", now_utc_ts()))
        if item_too_old(created):
            return

        subreddit = str(getattr(obj, "subreddit", "")) or ""
        author_obj = getattr(obj, "author", None)
        author = getattr(author_obj, "name", None) if author_obj else None
        # author karma can error if private; be defensive
        author_karma = 0
        try:
            if author_obj:
                author_karma = (author_obj.link_karma or 0) + (author_obj.comment_karma or 0)
        except Exception:
            author_karma = 0

        title = getattr(obj, "title", None)
        body  = getattr(obj, "selftext", None) if kind == "submission" else getattr(obj, "body", None)
        url = getattr(obj, "url", None)
        parent_id = getattr(obj, "parent_id", None)
        score_val = getattr(obj, "score", 0)
        replies = 0
        try:
            if kind == "submission":
                replies = getattr(obj, "num_comments", 0) or 0
        except Exception:
            replies = 0

        title_c = clean_text(title or "")
        body_c  = clean_text(body or "")
        blob = f"{title_c} {body_c}".strip()
        bl = blob.lower()

        # optional keyword pre-filter
        if include_keywords:  # if the list is empty, don't filter
            if not any(k in bl for k in include_keywords):
                return

        pid, alias, exact = first_product_match(blob, pairs, fuzzy_threshold=fuzzy_threshold)
        if not pid:
            return

        c, n, u, p = score(blob)

        age_hours = max(0.0, (now_utc_ts() - created) / 3600.0)
        sub_weight = sub_map.get(subreddit.lower(), 1.0)
        text_len = len(blob)
        w = compute_weight(
            age_hours, score_val, replies, author_karma,
            sub_weight, text_len, exact, half_life_hours=half_life
        )

        doc = {
            "rid": obj.name,  # t3_xxx or t1_xxx
            "kind": kind,
            "subreddit": subreddit,
            "author": author,
            "title": title_c if kind == "submission" else None,
            "body": body_c if kind == "comment" else None,
            "created_utc": created,
            "url": url if kind == "submission" else None,
            "parent_id": parent_id if kind == "comment" else None,
            "product_id": pid,
            "matched_alias": alias,
            "sentiment": {"compound": c, "neg": n, "neu": u, "pos": p},
            "weight": w,
        }

        try:
            items.insert_one(doc)
        except DuplicateKeyError:
            pass

    sub = reddit.subreddit(subs)
    print(f"📡 Streaming from r/{subs} … (Ctrl+C to stop)")
    while True:
        try:
            for s in sub.stream.submissions(skip_existing=True):
                maybe_process("submission", s)
        except Exception as e:
            print("submission stream error:", e)
            time.sleep(3)

        try:
            for c in sub.stream.comments(skip_existing=True):
                maybe_process("comment", c)
        except Exception as e:
            print("comment stream error:", e)
            time.sleep(3)

if __name__ == "__main__":
    main()
