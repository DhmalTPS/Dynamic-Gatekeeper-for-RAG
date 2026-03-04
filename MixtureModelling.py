import numpy as np
from sklearn.mixture import GaussianMixture
from typing import List


def dynamic_mixture_gate(
    scores: List[float],
    min_keep: int = 1,
    posterior_threshold: float = 0.5,
    variance_floor: float = 1e-4,
    separation_threshold: float = 0.05
) -> List[bool]:
    """
    Batch-relative filtering via 2-component Gaussian Mixture.

    Args:
        scores: raw logits or probabilities
        min_keep: minimum number of documents to retain
        posterior_threshold: probability of belonging to high cluster
        variance_floor: numerical stability floor
        separation_threshold: minimum mean separation to trust mixture

    Returns:
        Boolean mask (True = Keep)
    """

    scores = np.array(scores).reshape(-1, 1)
    n = len(scores)

    if n == 0:
        return []

    if n <= 2:
        # Too small to model reliably — fallback to top-1
        keep = np.zeros(n, dtype=bool)
        keep[np.argmax(scores)] = True
        return keep.tolist()

    # Fit 2-component Gaussian mixture
    gmm = GaussianMixture(
        n_components=2,
        covariance_type="full",
        reg_covar=variance_floor,
        random_state=42
    )

    gmm.fit(scores)

    means = gmm.means_.flatten()
    covariances = gmm.covariances_.flatten()
    weights = gmm.weights_

    # Identify high-mean cluster
    high_cluster = np.argmax(means)
    low_cluster = 1 - high_cluster

    # Check separation strength
    mean_diff = abs(means[0] - means[1])

    # Posterior probabilities
    cluster_probs = gmm.predict_proba(scores)
    high_probs = cluster_probs[:, high_cluster]

    # If clusters are too close → treat as unimodal
    if mean_diff < separation_threshold:
        # Fallback: relative ranking
        sorted_indices = np.argsort(scores.flatten())
        keep = np.zeros(n, dtype=bool)
        keep[sorted_indices[-min_keep:]] = True
        return keep.tolist()

    # Otherwise use cluster membership
    keep_mask = high_probs > posterior_threshold

    # Guarantee survival
    if keep_mask.sum() < min_keep:
        top_indices = np.argsort(high_probs)[-min_keep:]
        keep_mask = np.zeros(n, dtype=bool)
        keep_mask[top_indices] = True

    return keep_mask.tolist()


# ==========================================
# Example Usage
# ==========================================

if __name__ == "__main__":

    # Scenario A (Easy Batch)
    easy_batch = [0.92, 0.95, 0.91, 0.89, 0.94, 0.93, 0.90, 0.88, 0.96, 0.91]
    print("Easy Batch:", dynamic_mixture_gate(easy_batch))

    # Scenario B (Hard Batch)
    hard_batch = [0.45, 0.42, 0.48, 0.44, 0.43, 0.46, 0.41, 0.47, 0.40, 0.49]
    print("Hard Batch:", dynamic_mixture_gate(hard_batch))

    # Mixed Batch
    mixed_batch = [0.92, 0.88, 0.91, 0.45, 0.48, 0.44, 0.90, 0.47, 0.43, 0.46]
    print("Mixed Batch:", dynamic_mixture_gate(mixed_batch))