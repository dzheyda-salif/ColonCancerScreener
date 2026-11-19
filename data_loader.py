import pandas as pd
import numpy as np


def load_raw_data(file_path='GSE44076_series_matrix.txt'):
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()

    sample_titles = []
    start_idx = 0

    for i, line in enumerate(lines):
        if line.startswith('!Sample_title'):
            parts = line.strip().split('\t')
            sample_titles = [p.strip('"') for p in parts[1:]]
        if '!series_matrix_table_begin' in line:
            start_idx = i + 1
            break

    df = pd.read_csv(file_path, skiprows=start_idx, sep='\t', comment='!')
    df = df.dropna(subset=['ID_REF']).set_index('ID_REF')
    df_transposed = df.T

    if len(sample_titles) == len(df_transposed):
        df_transposed['Sample_Title'] = sample_titles
    else:
        df_transposed['Sample_Title'] = df_transposed.index

    labels, valid_rows = [], []
    for idx, row in df_transposed.iterrows():
        title = str(row['Sample_Title']).lower()
        if "healthy" in title and "adjacent" not in title:
            labels.append(0)
            valid_rows.append(idx)
        elif ("tumor" in title or "carcinoma" in title or "cancer" in title) and "adjacent" not in title:
            labels.append(1)
            valid_rows.append(idx)

    df_clean = df_transposed.loc[valid_rows].copy()
    df_clean['Label'] = labels

    X = df_clean.drop(columns=['Label', 'Sample_Title']).astype(float)
    y = df_clean['Label'].values

    return X, y