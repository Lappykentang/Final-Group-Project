"""Smoke test on a subset of regions to validate the pipeline before full run."""
import sys
import importlib

# Patch a smaller subset before importing main
import os
os.environ['SMOKE_TEST'] = '1'

from src.gbdt import main  # noqa
import pandas as pd

# Monkey-patch load_csv to only load first 20 regions
orig_load = main.load_csv

def small_load(path, has_score):
    df = orig_load(path, has_score=has_score)
    keep = df['region_id'].unique()[:20]
    df = df[df['region_id'].isin(keep)].reset_index(drop=True)
    print(f'[smoke] limited to {len(keep)} regions: {len(df):,} rows')
    return df

main.load_csv = small_load
main.TRAIN_STRIDE = 56  # fewer samples for faster test
main.LGB_ROUNDS = 200
main.OUT_PATH = main.SUBMIT_DIR / 'submission_smoke.csv'

main.main()
