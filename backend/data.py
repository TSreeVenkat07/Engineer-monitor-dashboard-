"""
MovieLens 1M data pipeline – download, parse, seed PostgreSQL, build DataLoaders.

Dataset: MovieLens 1M  (1 million ratings, 6,040 users, 3,952 movies)
Source:  https://files.grouplens.org/datasets/movielens/ml-1m.zip

Drift simulation uses a timestamp split: ratings before the midpoint are
"normal" and ratings after the midpoint represent concept drift.
"""

import io
import os
import time
import zipfile

import pandas as pd
import requests
import torch
from torch.utils.data import DataLoader, TensorDataset

from backend.config import (
    BATCH_SIZE,
    DATA_DIR,
    DRIFT_TIMESTAMP_SPLIT,
    MOVIELENS_URL,
)
from backend.database import get_db_connection, Interaction


# ──────────────────────────── Download & Parse ───────────────────────────
def _download_movielens() -> pd.DataFrame:
    """
    Download MovieLens 1M zip, extract ratings.dat, return a DataFrame.
    Caches the parsed CSV locally so subsequent runs are instant.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    cache_path = os.path.join(DATA_DIR, "ratings.csv")

    if os.path.exists(cache_path):
        print("📂 Loading cached MovieLens 1M ratings …")
        return pd.read_csv(cache_path)

    print("⬇️  Downloading MovieLens 1M dataset …")
    resp = requests.get(MOVIELENS_URL, timeout=120)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        with zf.open("ml-1m/ratings.dat") as f:
            df = pd.read_csv(
                f,
                sep="::",
                header=None,
                names=["user_id", "item_id", "rating", "timestamp"],
                engine="python",
                encoding="latin-1",
            )

    # Re-map IDs to 0-based contiguous indices
    df["user_id"] = df["user_id"].astype("category").cat.codes
    df["item_id"] = df["item_id"].astype("category").cat.codes
    df["rating"] = df["rating"].astype(float)

    df.to_csv(cache_path, index=False)
    print(f"✅ MovieLens 1M: {len(df):,} ratings, "
          f"{df['user_id'].nunique()} users, {df['item_id'].nunique()} items")
    return df


def _split_by_drift(df: pd.DataFrame):
    """
    Split the DataFrame into normal and drifted subsets using the
    DRIFT_TIMESTAMP_SPLIT threshold.

    Normal  = ratings recorded BEFORE the split  (earlier preferences)
    Drifted = ratings recorded AFTER  the split  (shifted preferences)
    """
    normal = df[df["timestamp"] < DRIFT_TIMESTAMP_SPLIT].copy()
    drifted = df[df["timestamp"] >= DRIFT_TIMESTAMP_SPLIT].copy()
    return normal, drifted


# ──────────────────────────── Seeding ────────────────────────────────────
def seed_database(drifted: bool = False):
    """
    Download MovieLens 1M (if needed), split by timestamp, and bulk-insert
    the chosen subset into the PostgreSQL `interactions` table.
    """
    db = get_db_connection()
    try:
        # Skip for normal data if already exists. Always re-seed for drifted to allow noise change.
        if not drifted:
            existing = (
                db.query(Interaction)
                .filter(Interaction.is_drifted == False)
                .limit(1)
                .first()
            )
            if existing:
                print("⏭️  Interactions (normal) already seeded — skipping.")
                return

        df = _download_movielens()
        normal, drifted_df = _split_by_drift(df)
        subset = drifted_df if drifted else normal
        subset = subset.head(50000) # Fast development seed

        # Add a subtle, realistic concept drift (e.g., a popular genre falling out of favor)
        if drifted:
            import numpy as np
            # -1.5 bias to simulate realistic user preference shifts, avoiding total collapse
            noise = np.random.normal(-1.5, 1.0, len(subset)) 
            subset["rating"] = subset["rating"] + noise
            subset["rating"] = subset["rating"].clip(1, 5)

        rows = [
            Interaction(
                user_id=int(row.user_id),
                item_id=int(row.item_id),
                rating=float(row.rating),
                is_drifted=drifted,
            )
            for row in subset.itertuples(index=False)
        ]
        
        # If drifted, clear old drifted data to allow re-seeding with new noise
        if drifted:
            db.query(Interaction).filter(Interaction.is_drifted == True).delete()
            db.commit()

        db.bulk_save_objects(rows)
        db.commit()
        print(f"✅ Seeded {len(rows):,} MovieLens interactions (drifted={drifted}).")
    finally:
        db.close()


# ──────────────────────────── DataLoader ─────────────────────────────────
def get_dataloader_from_db(drifted: bool = False) -> DataLoader:
    """
    Fetch interactions from PostgreSQL (or SQLite) and return a PyTorch DataLoader.
    Uses Pandas read_sql for orders of magnitude faster loading than SQLAlchemy ORM.
    """
    from sqlalchemy import text
    from backend.database import get_db_connection
    query = f"SELECT user_id, item_id, rating FROM interactions WHERE is_drifted = {1 if drifted else 0}"
    start_time = time.time()
    db = get_db_connection()
    try:
        res = db.execute(text(query)).fetchall()
        df = pd.DataFrame(res, columns=["user_id", "item_id", "rating"])
    finally:
        db.close()
    elapsed = time.time() - start_time
    print(f"📊 Loaded {len(df):,} rows in {elapsed:.2f}s (drifted={drifted})")

    if df.empty:
        raise ValueError(
            f"No interactions found with is_drifted={drifted}. "
            "Did you seed the database?"
        )

    user_ids = torch.tensor(df["user_id"].values, dtype=torch.long)
    item_ids = torch.tensor(df["item_id"].values, dtype=torch.long)
    ratings = torch.tensor(df["rating"].values, dtype=torch.float32) / 5.0  # normalise to [0,1]

    dataset = TensorDataset(user_ids, item_ids, ratings)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
