"""Isolated synthetic fixture generator strictly for unit/integration testing.

WARNING: Synthetic fixtures must NEVER be used to train production models or
substantiate real-world benchmark claims.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

_GOOD_SNIPPETS = (
    "Build quality is sturdy and matches the product description exactly. "
    "After three weeks of daily use it still works smoothly without issues.",
    "Packaging was secure and delivery arrived on schedule. "
    "Instructions were clear and setup took less than five minutes.",
    "Texture feels gentle on sensitive skin and absorbs quickly with no residue. "
    "A small amount lasts a long time, making it solid value for the price.",
)
_MID_SNIPPETS = (
    "It works fine for basic use, though the finish feels slightly lighter than expected.",
    "Decent performance overall. Shipping was fast, but durability remains to be seen.",
)
_BAD_SNIPPETS = (
    "Stopped working after two days of normal use. "
    "Customer support did not respond to my replacement request.",
    "Sizing runs much smaller than advertised and the latch arrived cracked. "
    "Would not recommend buying without checking the return policy first.",
)
_GIBBERISH_SNIPPETS = (
    "asdf jkl qoieurop zxcvbnm qwert",
    "fnafrofpvavsjez qwkjhdfg plmkoij",
)


def make_synthetic_fixture(
    n_products: int = 12,
    reviews_per_product: int = 10,
    seed: int = 42,
    include_gibberish: bool = True,
) -> pd.DataFrame:
    """Create a deterministic, self-contained synthetic DataFrame for tests only."""
    rng = np.random.default_rng(seed)
    base_date = date(2023, 6, 1)
    rows: list[dict[str, object]] = []

    for p_idx in range(n_products):
        pid = f"SYNTH_PROD_{p_idx:03d}"
        for r_idx in range(reviews_per_product):
            rating = int(rng.choice([1, 2, 3, 4, 5], p=[0.12, 0.10, 0.18, 0.30, 0.30]))
            is_gib = include_gibberish and (p_idx % 4 == 0 and r_idx == reviews_per_product - 1)
            if is_gib:
                text = _GIBBERISH_SNIPPETS[r_idx % len(_GIBBERISH_SNIPPETS)]
                helpful = 0
                title = "asdf"
            elif rating >= 4:
                text = _GOOD_SNIPPETS[r_idx % len(_GOOD_SNIPPETS)]
                helpful = int(rng.choice([0, 1, 3, 7]))
                title = "Solid quality"
            elif rating == 3:
                text = _MID_SNIPPETS[r_idx % len(_MID_SNIPPETS)]
                helpful = int(rng.choice([0, 0, 1]))
                title = "Average"
            else:
                text = _BAD_SNIPPETS[r_idx % len(_BAD_SNIPPETS)]
                helpful = int(rng.choice([0, 2, 5]))
                title = "Disappointed"

            rev_date = base_date - timedelta(days=int(rng.integers(1, 700)))
            rows.append(
                {
                    "review_id": f"SYNTH_REV_{p_idx:03d}_{r_idx:03d}",
                    "product_id": pid,
                    "user_id": f"SYNTH_USER_{(p_idx * 7 + r_idx) % 25:03d}",
                    "title": title,
                    "review_text": text,
                    "rating": rating,
                    "helpful_votes": helpful,
                    "verified_purchase": bool(rng.random() > 0.2),
                    "has_images": bool(rng.random() > 0.8),
                    "review_timestamp_ms": int(
                        (rev_date - date(1970, 1, 1)).total_seconds() * 1000
                    ),
                    "review_date": rev_date.isoformat(),
                    "source": "synthetic_fixture",
                }
            )

    return pd.DataFrame(rows)
