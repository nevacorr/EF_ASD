import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

def examine_cv_folds(final_brain_df, brain_cols, df_hr, ef_col,
                     select_extremes=True):

    from sklearn.model_selection import StratifiedKFold

    df = pd.merge(
        final_brain_df[['Identifiers', ef_col]],
        df_hr,
        on='Identifiers',
        how='inner'
    ).dropna().reset_index(drop=True)

    y_ef = df[ef_col]

    if select_extremes:
        low = y_ef.quantile(0.25)
        high = y_ef.quantile(0.75)
        mask = (y_ef < low) | (y_ef > high)
        df = df.loc[mask].reset_index(drop=True)
        y_ef = df[ef_col]
        y = (y_ef > high).astype(int)
    else:
        y = (y_ef > y_ef.median()).astype(int)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for fold, (_, test_idx) in enumerate(cv.split(df, y), start=1):

        test = df.iloc[test_idx]

        print(f"\nFOLD {fold}")
        print(f"Low EF: {(y.iloc[test_idx] == 0).sum()}")
        print(f"High EF: {(y.iloc[test_idx] == 1).sum()}")
        print(f"EF mean: {test[ef_col].mean():.2f}")
        print(f"EF range: {test[ef_col].min():.2f}–{test[ef_col].max():.2f}")

        for col in ['Age', 'Final_Age_School_Age', 'Sex', 'Site']:
            if col in test.columns:
                print(f"{col}: {test[col].value_counts().to_dict()}")