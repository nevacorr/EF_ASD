
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def gaussian_process_classification(
        final_brain_df, brain_cols, df_hr, ef_col,
        perform_norm_modeling, select_extremes):

    # ---------------- Prepare data ----------------
    if perform_norm_modeling:
        brain_cols = [col + '_z' for col in brain_cols]

    df_ef = final_brain_df[['Identifiers', ef_col, 'Group']].copy()
    df_all = pd.merge(df_ef, df_hr, on="Identifiers", how="inner")
    df_all = df_all.dropna().reset_index(drop=True)

    X = df_all[brain_cols].copy()
    y_ef = df_all[ef_col].copy()

    # ---------------- Define classification groups ----------------
    if select_extremes:

        # Bottom and top quartiles only
        q_low = y_ef.quantile(0.25)
        q_high = y_ef.quantile(0.75)

        mask = (y_ef < q_low) | (y_ef > q_high)

        X = X[mask].reset_index(drop=True)
        y_ef = y_ef[mask].reset_index(drop=True)

        y = (y_ef > q_high).astype(int)

        print(
            f"GPC subjects in extreme groups: {len(y)} "
            f"(Low EF: {(y == 0).sum()}, "
            f"High EF: {(y == 1).sum()})"
        )

    else:

        # Median split
        q_median = y_ef.median()
        y = (y_ef > q_median).astype(int)

        print(
            f"GPC subjects: {len(y)} "
            f"(Low EF: {(y == 0).sum()}, "
            f"High EF: {(y == 1).sum()})"
        )

    # ---------------- Check data ----------------
    assert X.shape[0] == len(y)
    assert y.nunique() == 2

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

    # ---------------- Gaussian Process pipeline ----------------
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('gp', GaussianProcessClassifier(
            kernel=RBF(length_scale=1.0),
            optimizer='fmin_l_bfgs_b',
            n_restarts_optimizer=5,
            max_iter_predict=200,
            random_state=42
        ))
    ])

    # ---------------- Outer CV ----------------
    fold_auc = []
    all_true = []
    all_prob = []

    for fold, (train_idx, test_idx) in enumerate(
        outer_cv.split(X, y), start=1
    ):

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Fit model on training data
        pipeline.fit(X_train, y_train)

        # Predict probability of high EF
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        fold_score = roc_auc_score(y_test, y_prob)
        fold_auc.append(fold_score)

        print(
            f"Fold {fold} AUC: {fold_score:.3f} "
            f"| Optimized kernel: {pipeline.named_steps['gp'].kernel_}"
        )

        all_true.extend(y_test)
        all_prob.extend(y_prob)

    # ---------------- Results ----------------
    mean_auc = np.mean(fold_auc)
    sd_auc = np.std(fold_auc, ddof=1)

    print(
        f"\n{ef_col} Gaussian Process AUC: "
        f"{mean_auc:.3f} (SD {sd_auc:.3f})"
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
    plt.title(f'Gaussian Process: {ef_col}')
    plt.legend()
    plt.tight_layout()
    plt.show()

    print(f"Pooled out-of-fold AUC: {pooled_auc:.3f}")

    return mean_auc, df_all, pooled_auc
