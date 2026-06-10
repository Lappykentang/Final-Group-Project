"""Smoke test V2 on a subset of regions."""
import os
os.environ['SMOKE_TEST'] = '1'

from src.gbdt import main_v2 as M
import pandas as pd

orig_load = M.load_csv

def small_load(path, has_score):
    df = orig_load(path, has_score=has_score)
    # Use a small but matching subset for train and test (sorted region_ids).
    df_sorted = df.sort_values(['region_id', 'date'], kind='stable').reset_index(drop=True)
    keep = sorted(df_sorted['region_id'].unique())[:30]
    df_sorted = df_sorted[df_sorted['region_id'].isin(keep)].reset_index(drop=True)
    print(f'[smoke] limited to {len(keep)} regions: {len(df_sorted):,} rows')
    return df_sorted

M.load_csv = small_load
M.TRAIN_STRIDE = 56
M.LGB_ROUNDS = 400
M.LGB_EARLY_STOPPING = 50
M.OUT_PATH = M.SUBMIT_DIR / 'submission_smoke_v2.csv'

M.main()
