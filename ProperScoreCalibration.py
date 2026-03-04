import numpy as np
from scipy.optimize import minimize
from scipy.special import expit  # sigmoid
from typing import List, Tuple


# ===============================
# 1️⃣ TEMPERATURE SCALING MODULE
# ===============================

class TemperatureScaler:
    """
    Calibrates model logits using temperature scaling.
    Requires validation logits + labels.
    """

    def __init__(self):
        self.temperature = 1.0

    def _nll_loss(self, T, logits, labels):
        T = T[0]
        scaled_logits = logits / T
        probs = expit(scaled_logits)
        probs = np.clip(probs, 1e-8, 1 - 1e-8)
        nll = -np.mean(labels * np.log(probs) + (1 - labels) * np.log(1 - probs))
        return nll

    def fit(self, logits: np.ndarray, labels: np.ndarray):
        """
        logits: raw judge logits from validation set
        labels: ground truth relevance (0/1)
        """
        result = minimize(
            self._nll_loss,
            x0=[1.0],
            args=(logits, labels),
            bounds=[(0.05, 10.0)],
        )
        self.temperature = result.x[0]

    def transform(self, logits: np.ndarray) -> np.ndarray:
        return expit(logits / self.temperature)


# ======================================
# 2️⃣ BATCH-RELATIVE FILTERING ALGORITHM
# ======================================

def robust_stats(scores: np.ndarray) -> Tuple[float, float]:
    """
    Compute robust mean and std using MAD.
    """
    median = np.median(scores)
    mad = np.median(np.abs(scores - median))
    robust_std = 1.4826 * mad + 1e-8  # Convert MAD to std estimate
    return median, robust_std


def dynamic_batch_filter(
    scores: List[float],
    min_absolute_floor: float = 0.2,
    z_threshold_strict: float = 0.5,
    min_keep: int = 1,
) -> List[bool]:
    """
    Batch-relative filtering.

    Args:
        scores: calibrated probabilities
        min_absolute_floor: absolute minimum probability allowed
        z_threshold_strict: relative z-score threshold
        min_keep: always keep at least this many docs

    Returns:
        Boolean mask (True = Keep)
    """

    scores = np.array(scores)
    n = len(scores)

    if n == 0:
        return []

    # Robust batch stats
    center, scale = robust_stats(scores)

    # Relative z-scores
    z_scores = (scores - center) / scale

    # Strict relative filtering
    keep_mask = (z_scores > z_threshold_strict) & (scores > min_absolute_floor)

    # Fallback safety: ensure at least min_keep docs
    if keep_mask.sum() < min_keep:
        top_indices = np.argsort(scores)[-min_keep:]
        keep_mask = np.zeros(n, dtype=bool)
        keep_mask[top_indices] = True

    return keep_mask.tolist()


# =====================================
# 3️⃣ COMPLETE PIPELINE ENTRY FUNCTION
# =====================================

def gatekeeper_pipeline(
    raw_logits: List[float],
    temperature_scaler: TemperatureScaler,
) -> List[bool]:
    """
    Full end-to-end inference step.
    """

    logits = np.array(raw_logits)

    # Step 1: Calibrate
    calibrated_probs = temperature_scaler.transform(logits)

    # Step 2: Dynamic batch filtering
    mask = dynamic_batch_filter(calibrated_probs)

    return mask


# =====================================
# 4️⃣ EXAMPLE USAGE
# =====================================

if __name__ == "__main__":

    # -----------------------------
    # Simulated validation fitting
    # -----------------------------
    np.random.seed(42)

    val_logits = np.random.randn(1000)
    val_labels = (val_logits + np.random.randn(1000) * 0.5 > 0).astype(int)

    scaler = TemperatureScaler()
    scaler.fit(val_logits, val_labels)

    print(f"Learned temperature: {scaler.temperature:.3f}")

    # -----------------------------
    # Inference batch (example)
    # -----------------------------
    batch_logits = [1.2, 1.1, 1.3, -0.4, -0.5, -0.3, 0.1, 0.2, -1.0, -0.8]

    mask = gatekeeper_pipeline(batch_logits, scaler)

    print("Keep mask:", mask)