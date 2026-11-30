
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve


def rf_classification(final_brain_df, brain_cols, df_hr, ef_col,
                      perform_norm_modeling, select_extremes):

    # ---------------- Prepare data ----------------
    if perform_norm_modeling:
        brain_cols = [col + '_z' for col in brain_cols]

    df_ef = final_brain_df[['Identifiers', ef_col, 'Group']].copy()
    df_all = pd.merge(df_ef, df_hr, on="Identifiers", how="inner")
    df_all = df_all.dropna().reset_index(drop=True)

    X = df_all[brain_cols].copy()
    y_ef = df_all[ef_col].copy()

    # ---------------- Define binary classification groups ----------------
    if select_extremes:

        # Exclude middle 50%; classify bottom vs. top quartile
        q_low = y_ef.quantile(0.25)
        q_high = y_ef.quantile(0.75)

        mask = (y_ef < q_low) | (y_ef > q_high)

        X = X[mask].reset_index(drop=True)
        y_ef = y_ef[mask].reset_index(drop=True)

        y = (y_ef > q_high).astype(int)

        print(
            f"RF subjects in extreme groups: {len(y)} "
            f"(Low EF: {(y == 0).sum()}, "
            f"High EF: {(y == 1).sum()})"
        )

    else:

        # Keep everyone; classify below vs. above median
        q_median = y_ef.median()
        y = (y_ef > q_median).astype(int)

        print(
            f"RF subjects: {len(y)} "
            f"(Low EF: {(y == 0).sum()}, "
            f"High EF: {(y == 1).sum()})"
        )

    # Check data before CV
    assert X.shape[0] == len(y), "X and y have different numbers of subjects"
    assert y.nunique() == 2, "Classification requires two groups"

    class_counts = y.value_counts()
    print(f"Class counts: {class_counts.to_dict()}")

    assert class_counts.min() >= 5, (
        "At least 5 subjects per class are required for 5-fold CV"
    )


    # ---------------- Nested stratified CV ----------------
    outer_cv = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=42
    )

    inner_cv = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=43
    )

    rf = RandomForestClassifier(
        random_state=42,
        max_depth = 1,
       class_weight='balanced'
    )

    param_grid = {
        'n_estimators': [200, 500],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 5],
        'max_features': ['sqrt', 0.5]
    }

    fold_auc = []
    all_true = []
    all_prob = []

    # ---------------- Outer CV ----------------
    for train_idx, test_idx in outer_cv.split(X, y):

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        grid = GridSearchCV(
            rf,
            param_grid,
            scoring='roc_auc',
            cv=inner_cv,
            n_jobs=-1
        )

        grid.fit(X_train, y_train)

        # Probability of high EF
        y_prob = grid.predict_proba(X_test)[:, 1]

        fold_auc.append(
            roc_auc_score(y_test, y_prob)
        )

        all_true.extend(y_test)
        all_prob.extend(y_prob)

    # ---------------- Results ----------------
    mean_auc = np.mean(fold_auc)

    print(
        f"{ef_col} Random Forest AUC: {mean_auc:.3f} "
        f"(SD {np.std(fold_auc, ddof=1):.3f})"
    )

    # ---------------- Pooled out-of-fold ROC curve ----------------
    all_true = np.array(all_true)
    all_prob = np.array(all_prob)

    pooled_auc = roc_auc_score(all_true, all_prob)

    fpr, tpr, _ = roc_curve(all_true, all_prob)

    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f'Pooled AUC = {pooled_auc:.3f}')
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray')

    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'Random Forest: {ef_col}')
    plt.legend()
    plt.tight_layout()
    plt.show()

    print(f"Pooled out-of-fold AUC: {pooled_auc:.3f}")

    return mean_auc, df_all
