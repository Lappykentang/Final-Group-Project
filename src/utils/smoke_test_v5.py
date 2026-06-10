"""Quick smoke test of V5 on a tiny subset."""
from src.gbdt import main_v5 as M

orig_load = M.load_csv

def small_load(path, has_score):
    df = orig_load(path, has_score=has_score)
    df_sorted = df.sort_values(['region_id', 'date'], kind='stable').reset_index(drop=True)
    keep = sorted(df_sorted['region_id'].unique())[:25]
    df_sorted = df_sorted[df_sorted['region_id'].isin(keep)].reset_index(drop=True)
    print(f'[smoke] limited to {len(keep)} regions: {len(df_sorted):,} rows')
    return df_sorted

M.load_csv = small_load
M.TRAIN_STRIDE = 56
M.LGB_ROUNDS = 200
M.LGB_EARLY_STOPPING = 50
M.OUT_PATH = M.SUBMIT_DIR / 'submission_smoke_v5.csv'

M.main()
