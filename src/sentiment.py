from __future__ import annotations
import re, math
from typing import Tuple
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_analyzer = SentimentIntensityAnalyzer()

def clean_text(s: str) -> str:
    s = re.sub(r"https?://\S+", "", s or "")
    s = re.sub(r"[\n\r]+", " ", s)
    return s.strip()

def score(text: str) -> Tuple[float, float, float, float]:
    vs = _analyzer.polarity_scores(text or "")
    return vs["compound"], vs["neg"], vs["neu"], vs["pos"]

def sigmoid(x: float) -> float:
    try:
        return 1 / (1 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0

def compute_weight(
    age_hours: float,
    score_val: int,
    replies: int,
    author_karma: int,
    sub_weight: float,
    text_len: int,
    exact_match: bool,
    half_life_hours: float = 24.0,
) -> float:
    """
    Dynamic context weighting:
      - Recency (half-life configurable)
      - Engagement (score + replies)
      - Author credibility (karma)
      - Subreddit relevance (config)
      - Text quality (length boost near ~80–200 chars)
      - Match confidence (exact alias boost)
    Result clamped to [0.2, 5.0].
    """
    half = max(1e-6, float(half_life_hours))
    w_recency = 2 ** (-max(age_hours, 0.0) / half)
    w_engage  = (math.log1p(max(score_val, 0)) + math.log1p(max(replies, 0))) + 1.0
    w_author  = math.log1p(max(author_karma, 0) / 1000.0) + 1.0
    w_sub     = max(sub_weight if sub_weight is not None else 1.0, 0.5)
    w_text    = 1.0 + sigmoid((text_len - 80) / 80.0) - 0.5
    w_match   = 1.3 if exact_match else 1.0

    w = w_recency * w_engage * w_author * w_sub * w_text * w_match
    return max(0.2, min(w, 5.0))
