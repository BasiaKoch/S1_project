import pandas as pd
import numpy as np


def load_sample_data(filepath='sample.csv'):
    df = pd.read_csv(filepath)
    required_cols = ['E_true', 'E_rec'] #validates columns
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"CSV must contain columns: {required_cols}")

    # Get unique energy points (sorted)
    e0_values = np.array(sorted(df['E_true'].unique()))

    # Group data by true energy
    data_dict = {}
    for e0 in e0_values:
        data_dict[e0] = df[df['E_true'] == e0]['E_rec'].values

    return df, data_dict, e0_values


def get_residuals(df):
    return df['E_rec'].values - df['E_true'].values


def get_residuals_by_energy(data_dict): #residuals for each energy point
    residuals_dict = {}
    for e0, e_measurements in data_dict.items():
        residuals_dict[e0] = e_measurements - e0

    return residuals_dict
