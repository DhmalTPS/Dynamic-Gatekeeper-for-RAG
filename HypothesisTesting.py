import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm
from typing import List, Tuple


# ==========================================
# 1️⃣ TEMPERATURE SCALING (GLOBAL CALIBRATION)
# ==========================================

class TemperatureScaler:
    def __init__(self):
        self.temperature = 1.0

    def _nll(self, T, logits, labels):
        T = T[0]
        scaled = logits / T
        probs = expit(scaled)
        probs = np.clip(probs, 1e-8, 1 - 1e-8)
        return -np.mean(labels * np.log(probs) + (1 - labels) * np.log(1 - probs))

    def fit(self, logits: np.ndarray, labels: np.ndarray):
        result = minimize(
            self._nll,
            x0=[1.0],
            args=(logits, labels),
            bounds=[(0.05, 10.0)],
        )
        self.temperature = result.x[0]

    def transform(self, logits: np.ndarray) -> np.ndarray:
        return expit(logits / self.temperature)


# ==========================================
# 2️⃣ CLASS-CONDITIONAL GAUSSIAN ESTIMATOR
# ==========================================

class GaussianScoreModel:
    """
    Estimates p(score | relevant) and p(score | irrelevant)
    """

    def __init__(self):
        self.mu_rel = None
        self.sigma_rel = None
        self.mu_irrel = None
        self.sigma_irrel = None

    def fit(self, calibrated_scores: np.ndarray, labels: np.ndarray):
        rel_scores = calibrated_scores[labels == 1]
        irrel_scores = calibrated_scores[labels == 0]

        self.mu_rel = np.mean(rel_scores)
        self.sigma_rel = np.std(rel_scores) + 1e-8

        self.mu_irrel = np.mean(irrel_scores)
        self.sigma_irrel = np.std(irrel_scores) + 1e-8

    def likelihood_ratio(self, scores: np.ndarray) -> np.ndarray:
        p_rel = norm.pdf(scores, self.mu_rel, self.sigma_rel)
        p_irrel = norm.pdf(scores, self.mu_irrel, self.sigma_irrel)
        return p_rel / (p_irrel + 1e-12)


# ==========================================
# 3️⃣ BATCH-ADAPTIVE PRIOR ESTIMATION
# ==========================================

def adaptive_batch_prior(scores: np.ndarray,
                         global_prior: float = 0.3) -> float:
    """
    Adjust prior based on batch quality.
    High-mean batch → raise prior.
    Low-mean batch → lower prior.
    """
    batch_mean = np.mean(scores)

    # Soft scaling around 0.5 midpoint
    adjustment = (batch_mean - 0.5) * 0.5
    prior = global_prior + adjustment

    # Clamp to safe range
    prior = np.clip(prior, 0.05, 0.95)
    return prior


# ==========================================
# 4️⃣ BAYESIAN DECISION WITH BATCH RELATIVITY
# ==========================================

def dynamic_likelihood_gate(
    raw_logits: List[float],
    scaler: TemperatureScaler,
    score_model: GaussianScoreModel,
    global_prior: float = 0.3,
    posterior_threshold: float = 0.5,
    min_keep: int = 1
) -> List[bool]:

    logits = np.array(raw_logits)

    # Step 1: Calibration
    calibrated = scaler.transform(logits)

    # Step 2: Likelihood ratio
    lr = score_model.likelihood_ratio(calibrated)

    # Step 3: Adaptive prior
    prior = adaptive_batch_prior(calibrated, global_prior)

    # Step 4: Posterior via Bayes rule
    posterior = (lr * prior) / (lr * prior + (1 - prior))

    # Step 5: Decision rule
    keep_mask = posterior > posterior_threshold

    # Step 6: Catastrophe safety
    if keep_mask.sum() < min_keep:
        top_indices = np.argsort(posterior)[-min_keep:]
        keep_mask = np.zeros_like(keep_mask, dtype=bool)
        keep_mask[top_indices] = True

    return keep_mask.tolist()


# ==========================================
# 5️⃣ FULL TRAINING + INFERENCE DEMO
# ==========================================

if __name__ == "__main__":

    np.random.seed(42)

    # Simulated validation data
    val_logits = np.random.randn(2000)
    val_labels = (val_logits + np.random.randn(2000) * 0.7 > 0).astype(int)

    # Fit temperature scaler
    scaler = TemperatureScaler()
    scaler.fit(val_logits, val_labels)

    calibrated_val = scaler.transform(val_logits)

    # Fit Gaussian score model
    score_model = GaussianScoreModel()
    score_model.fit(calibrated_val, val_labels)

    print("Temperature:", scaler.temperature)
    print("Relevant mean:", score_model.mu_rel)
    print("Irrelevant mean:", score_model.mu_irrel)

    # Example inference batch
    batch_logits = [1.2, 1.1, 1.3, -0.4, -0.5, -0.3, 0.1, 0.2, -1.0, -0.8]

    mask = dynamic_likelihood_gate(
        batch_logits,
        scaler,
        score_model
    )

    print("Keep mask:", mask)