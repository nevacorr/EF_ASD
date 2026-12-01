import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score


def mlp_permutation_test(
    X,
    y,
    pipeline,
    param_grid,
    n_permutations=1000,
    random_state=42
):

    y = np.asarray(y)
    rng = np.random.default_rng(random_state)

    outer_cv = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=42
    )

    inner_cv = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=43
    )

    def nested_cv_auc(y_labels):

        fold_aucs = []

        for train_idx, test_idx in outer_cv.split(X, y_labels):

            # Handle either pandas DataFrames or NumPy arrays
            if hasattr(X, "iloc"):
                X_train = X.iloc[train_idx]
                X_test = X.iloc[test_idx]
            else:
                X_train = X[train_idx]
                X_test = X[test_idx]

            y_train = y_labels[train_idx]
            y_test = y_labels[test_idx]

            grid = GridSearchCV(
                clone(pipeline),
                param_grid,
                scoring='roc_auc',
                cv=inner_cv,
                n_jobs=1
            )

            grid.fit(X_train, y_train)

            y_test_prob = grid.predict_proba(X_test)[:, 1]

            fold_auc = roc_auc_score(y_test, y_test_prob)
            fold_aucs.append(fold_auc)

        return np.mean(fold_aucs)

    # Observed AUC
    observed_auc = nested_cv_auc(y)

    # Permuted AUCs
    permuted_aucs = []

    for i in range(n_permutations):
        print(f"Permutation {i}")

        y_perm = rng.permutation(y)

        perm_auc = nested_cv_auc(y_perm)
        permuted_aucs.append(perm_auc)

        if (i + 1) % 100 == 0:
            print(f"Completed {i + 1}/{n_permutations} permutations")

    permuted_aucs = np.array(permuted_aucs)

    # One-sided empirical p-value
    p_value = (
        1 + np.sum(permuted_aucs >= observed_auc)
    ) / (n_permutations + 1)

    print("\nPermutation Test Results")
    print("------------------------")
    print(f"Observed mean AUC: {observed_auc:.3f}")
    print(f"Mean permuted AUC: {np.mean(permuted_aucs):.3f}")
    print(f"95th percentile null AUC: {np.percentile(permuted_aucs, 95):.3f}")
    print(f"Permutation p-value: {p_value:.4f}")

    return observed_auc, permuted_aucs, p_value