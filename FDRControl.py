import numpy as np
from scipy.stats import norm
from typing import List


# ==========================================
# 1️⃣ NULL DISTRIBUTION ESTIMATION
# ==========================================

class NullScoreModel:
    """
    Models score distribution under H0 (irrelevant documents).
    Assumes Gaussian null.
    """

    def __init__(self):
        self.mu_null = None
        self.sigma_null = None

    def fit(self, scores: np.ndarray, labels: np.ndarray):
        """
        Fit null distribution using irrelevant documents only.
        """
        null_scores = scores[labels == 0]
        self.mu_null = np.mean(null_scores)
        self.sigma_null = np.std(null_scores) + 1e-8

    def p_values(self, scores: np.ndarray) -> np.ndarray:
        """
        One-sided test: P(null score >= observed score)
        """
        return 1 - norm.cdf(scores, loc=self.mu_null, scale=self.sigma_null)


# ==========================================
# 2️⃣ BENJAMINI–HOCHBERG PROCEDURE
# ==========================================

def benjamini_hochberg(pvals: np.ndarray, alpha: float) -> np.ndarray:
    """
    Returns boolean mask of discoveries under FDR control.
    """
    n = len(pvals)
    sorted_idx = np.argsort(pvals)
    sorted_pvals = pvals[sorted_idx]

    thresholds = alpha * np.arange(1, n + 1) / n

    below = sorted_pvals <= thresholds
    if not np.any(below):
        return np.zeros(n, dtype=bool)

    max_k = np.max(np.where(below)[0])

    keep = np.zeros(n, dtype=bool)
    keep[sorted_idx[: max_k + 1]] = True
    return keep


# ==========================================
# 3️⃣ FULL DYNAMIC FDR GATEKEEPER
# ==========================================

def dynamic_fdr_gate(
    raw_scores: List[float],
    null_model: NullScoreModel,
    alpha: float = 0.1,
    min_keep: int = 1
) -> List[bool]:

    scores = np.array(raw_scores)

    # Step 1: Compute p-values under null
    pvals = null_model.p_values(scores)

    # Step 2: Apply BH FDR control
    keep_mask = benjamini_hochberg(pvals, alpha)

    # Step 3: Salvage mode (never return zero)
    if keep_mask.sum() < min_keep:
        top_idx = np.argsort(scores)[-min_keep:]
        keep_mask = np.zeros_like(keep_mask, dtype=bool)
        keep_mask[top_idx] = True

    return keep_mask.tolist()


# ==========================================
# 4️⃣ EXAMPLE USAGE
# ==========================================

if __name__ == "__main__":

    np.random.seed(42)

    # Simulated validation data
    val_scores = np.random.normal(0.5, 0.15, 2000)
    val_labels = (val_scores > 0.65).astype(int)

    null_model = NullScoreModel()
    null_model.fit(val_scores, val_labels)

    print("Null mean:", null_model.mu_null)
    print("Null std:", null_model.sigma_null)

    # Easy batch
    easy_batch = [0.92, 0.95, 0.91, 0.89, 0.94, 0.93, 0.90, 0.88, 0.96, 0.91]
    print("Easy Batch:", dynamic_fdr_gate(easy_batch, null_model))

    # Hard batch
    hard_batch = [0.45, 0.42, 0.48, 0.44, 0.43, 0.46, 0.41, 0.47, 0.40, 0.49]
    print("Hard Batch:", dynamic_fdr_gate(hard_batch, null_model))

    # Mixed batch
    mixed_batch = [0.92, 0.88, 0.91, 0.45, 0.48, 0.44, 0.90, 0.47, 0.43, 0.46]
    print("Mixed Batch:", dynamic_fdr_gate(mixed_batch, null_model))