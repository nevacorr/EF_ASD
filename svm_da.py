from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from joblib import Parallel, delayed
from matplotlib import pyplot as plt


def svm_da(final_brain_df, brain_cols, df_hr, ef_col,
           perform_norm_modeling, select_extremes, kernel,
           n_repeats=20):

    # ---------------- Prepare data ----------------
    if perform_norm_modeling:
        brain_cols = [col + '_z' for col in brain_cols]

    df_ef = final_brain_df[['Identifiers', ef_col, 'Group']].copy()

    df_all = pd.merge(
        df_ef,
        df_hr,
        on="Identifiers",
        how="inner"
    )

    df_all = df_all.dropna().reset_index(drop=True)

    X_brain = df_all[brain_cols].copy()
    y_EF = df_all[ef_col].copy()

    # ---------------- Define classification groups ----------------
    if select_extremes:

        q_low = y_EF.quantile(0.25)
        q_high = y_EF.quantile(0.75)

        mask = (y_EF < q_low) | (y_EF > q_high)

        X_group = X_brain[mask].reset_index(drop=True)
        y_group = y_EF[mask].reset_index(drop=True)

        # 0 = Low EF, 1 = High EF
        y_group = (y_group > q_high).astype(int)

    else:

        q_low = y_EF.quantile(0.25)
        q_high = y_EF.quantile(0.75)

        X_group = X_brain.reset_index(drop=True)

        y_group = pd.Series(
            np.where(y_EF < q_low, 0,
                     np.where(y_EF > q_high, 2, 1))
        )

    # ---------------- Nested CV ----------------
    outer_cv = RepeatedStratifiedKFold(
        n_splits=5,
        n_repeats=n_repeats,
        random_state=42
    )

    inner_cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=43
    )

    # ---------------- SVM pipeline ----------------
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(
            kernel=kernel,
            decision_function_shape='ovo'
        ))
    ])

    # ---------------- Parameter grid ----------------
    if kernel == 'linear':

        param_grid = {
            'svm__C': [0.001, 0.01, 0.1, 1, 10, 100]
        }

    else:

        param_grid = {
            'svm__C': [0.01, 0.1, 1, 10, 100],
            'svm__gamma': ['scale', 0.001, 0.01, 0.1]
        }

    # ---------------- Store out-of-fold predictions ----------------
    if select_extremes:

        repeat_scores = np.full(
            (n_repeats, len(y_group)), np.nan
        )

    else:

        pairs = [(0, 1), (0, 2), (1, 2)]

        repeat_scores = {
            pair: np.full(
                (n_repeats, len(y_group)), np.nan
            )
            for pair in pairs
        }

    # ---------------- Repeated outer CV ----------------
    for split_idx, (train_idx, test_idx) in enumerate(
            outer_cv.split(X_group, y_group)):

        repeat = split_idx // 5

        X_train = X_group.iloc[train_idx]
        X_test = X_group.iloc[test_idx]

        y_train = y_group.iloc[train_idx]
        y_test = y_group.iloc[test_idx]

        grid = GridSearchCV(
            pipeline,
            param_grid,
            scoring='roc_auc' if select_extremes
                    else 'balanced_accuracy',
            cv=inner_cv,
            n_jobs=-1
        )

        grid.fit(X_train, y_train)

        # Continuous SVM decision scores
        y_test_score = grid.decision_function(X_test)

        if select_extremes:

            repeat_scores[repeat, test_idx] = y_test_score

        else:

            y_arr = y_test.to_numpy()

            for col, (a, b) in enumerate(pairs):

                m = np.isin(y_arr, [a, b])

                repeat_scores[(a, b)][repeat, test_idx[m]] = (
                    y_test_score[m, col]
                )

    # ---------------- Calculate pooled AUC for each repetition ----------------
    repeat_aucs = []

    for repeat in range(n_repeats):

        if select_extremes:

            scores = repeat_scores[repeat]

            pooled_auc = roc_auc_score(
                y_group,
                scores
            )

        else:

            pair_aucs = []

            y_array = y_group.to_numpy()

            for a, b in pairs:

                m = np.isin(y_array, [a, b])

                scores = repeat_scores[(a, b)][repeat, m]

                pair_auc = roc_auc_score(
                    (y_array[m] == a).astype(int),
                    scores
                )

                pair_aucs.append(pair_auc)

            pooled_auc = np.mean(pair_aucs)

        repeat_aucs.append(pooled_auc)

    repeat_aucs = np.array(repeat_aucs)

    mean_auc = np.mean(repeat_aucs)
    sd_auc = np.std(repeat_aucs, ddof=1)

    print(
        f"\n{ef_col} SVM repeated CV AUC: "
        f"{mean_auc:.3f} (SD {sd_auc:.3f})"
    )

    print("Pooled AUC by repetition:")
    print(np.round(repeat_aucs, 3))

    print(
        f"Normative modeling: {perform_norm_modeling}, "
        f"Extremes only: {select_extremes}, "
        f"Kernel: {kernel}"
    )

    # ---------------- Final SVM feature weights ----------------
    final_grid = GridSearchCV(
        pipeline,
        param_grid,
        scoring='roc_auc' if select_extremes
                else 'balanced_accuracy',
        cv=inner_cv,
        n_jobs=-1
    )

    final_grid.fit(X_group, y_group)

    best_svm = final_grid.best_estimator_.named_steps['svm']

    if kernel == 'linear':

        if select_extremes:

            weights = best_svm.coef_[0]

            importance_df = pd.DataFrame({
                'Region': brain_cols,
                'Weight': weights,
                'Abs_Weight': np.abs(weights)
            }).sort_values(
                by='Abs_Weight',
                ascending=False
            )

        else:

            weights = best_svm.coef_

            importance_df = pd.DataFrame({
                'Region': brain_cols,
                'Weight': weights.mean(axis=0),
                'Abs_Weight': np.abs(weights).mean(axis=0)
            }).sort_values(
                by='Abs_Weight',
                ascending=False
            )

        print(f"\n{ef_col} Top 10 SVM feature weights:")
        print(importance_df.head(10).to_string(index=False))

    else:

        importance_df = None

    p_value = None

    return mean_auc, p_value, importance_df, df_all
