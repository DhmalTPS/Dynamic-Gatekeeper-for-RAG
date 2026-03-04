import numpy as np
from scipy.special import expit, logit
from scipy.stats import norm
from scipy.optimize import minimize


# ============================================================
# STEP 1 — GLOBAL TEMPERATURE CALIBRATION
# ============================================================

class TemperatureScaler:
    def __init__(self):
        self.temperature = 1.0

    def fit(self, logits, labels):
        logits = np.asarray(logits)
        labels = np.asarray(labels)

        def nll_loss(T):
            scaled = logits / T
            probs = expit(scaled)
            eps = 1e-9
            loss = -np.mean(
                labels * np.log(probs + eps) +
                (1 - labels) * np.log(1 - probs + eps)
            )
            return loss

        result = minimize(nll_loss, x0=[1.0], bounds=[(0.05, 10.0)])
        self.temperature = result.x[0]

    def transform(self, logits):
        return expit(logits / self.temperature)


# ============================================================
# STEP 2 — GLOBAL LIKELIHOOD MODELING
# Estimate P(score | relevant) and P(score | irrelevant)
# ============================================================

class LikelihoodModel:
    def __init__(self):
        self.mu_rel = None
        self.sigma_rel = None
        self.mu_irrel = None
        self.sigma_irrel = None
        self.global_prior = None

    def fit(self, calibrated_scores, labels):
        calibrated_scores = np.asarray(calibrated_scores)
        labels = np.asarray(labels)

        rel = calibrated_scores[labels == 1]
        irrel = calibrated_scores[labels == 0]

        self.mu_rel = np.mean(rel)
        self.sigma_rel = np.std(rel) + 1e-6

        self.mu_irrel = np.mean(irrel)
        self.sigma_irrel = np.std(irrel) + 1e-6

        self.global_prior = np.mean(labels)

    def posterior(self, scores, prior=None):
        if prior is None:
            prior = self.global_prior

        rel_likelihood = norm.pdf(scores, self.mu_rel, self.sigma_rel)
        irrel_likelihood = norm.pdf(scores, self.mu_irrel, self.sigma_irrel)

        numerator = rel_likelihood * prior
        denominator = numerator + irrel_likelihood * (1 - prior)

        return numerator / (denominator + 1e-12)


# ============================================================
# STEP 3 — BATCH-LEVEL PRIOR ESTIMATION (Empirical Bayes)
# Estimate how many relevant docs exist in this batch
# ============================================================

def estimate_batch_prior(scores, likelihood_model):
    """
    Use EM-style fixed point estimation for batch prior.
    """
    prior = likelihood_model.global_prior

    for _ in range(10):
        posteriors = likelihood_model.posterior(scores, prior)
        prior = np.mean(posteriors)

    return np.clip(prior, 1e-3, 1 - 1e-3)


# ============================================================
# STEP 4 — BENJAMINI–HOCHBERG FDR CONTROL
# ============================================================

def benjamini_hochberg(p_values, alpha=0.1):
    p_values = np.asarray(p_values)
    n = len(p_values)

    sorted_idx = np.argsort(p_values)
    sorted_p = p_values[sorted_idx]

    thresholds = alpha * np.arange(1, n + 1) / n
    below = sorted_p <= thresholds

    if not np.any(below):
        return np.zeros(n, dtype=bool)

    max_k = np.max(np.where(below))
    keep_sorted = np.zeros(n, dtype=bool)
    keep_sorted[:max_k + 1] = True

    keep = np.zeros(n, dtype=bool)
    keep[sorted_idx] = keep_sorted
    return keep


# ============================================================
# DYNAMIC GATEKEEPER PIPELINE
# ============================================================

class DynamicGatekeeper:
    def __init__(self, temperature_scaler, likelihood_model, alpha=0.1):
        self.scaler = temperature_scaler
        self.likelihood = likelihood_model
        self.alpha = alpha

    def filter_batch(self, raw_logits):
        raw_logits = np.asarray(raw_logits)

        # 1) Calibration
        calibrated_scores = self.scaler.transform(raw_logits)

        # 2) Estimate batch prior
        batch_prior = estimate_batch_prior(calibrated_scores, self.likelihood)

        # 3) Compute posterior probabilities
        posteriors = self.likelihood.posterior(calibrated_scores, batch_prior)

        # Convert to p-values for FDR:
        # Null hypothesis: document is irrelevant
        # So p-value ≈ P(relevant is false) = 1 - posterior
        p_values = 1 - posteriors

        # 4) Apply FDR
        mask = benjamini_hochberg(p_values, self.alpha)

        # Fallback safeguard: keep top doc if nothing survives
        if not np.any(mask):
            top_idx = np.argmax(posteriors)
            mask[top_idx] = True

        return mask, posteriors


# ============================================================
# EXAMPLE USAGE
# ============================================================

if __name__ == "__main__":

    # --- Simulated validation data ---
    np.random.seed(42)

    val_logits = np.concatenate([
        np.random.normal(2.0, 1.0, 500),   # relevant
        np.random.normal(-1.0, 1.0, 500)   # irrelevant
    ])
    val_labels = np.array([1]*500 + [0]*500)

    # --- Train calibration ---
    scaler = TemperatureScaler()
    scaler.fit(val_logits, val_labels)

    calibrated_val = scaler.transform(val_logits)

    # --- Fit likelihood model ---
    likelihood = LikelihoodModel()
    likelihood.fit(calibrated_val, val_labels)

    # --- Create gatekeeper ---
    gatekeeper = DynamicGatekeeper(scaler, likelihood, alpha=0.1)

    # --- Test batches ---

    easy_batch = np.random.normal(2.2, 0.5, 10)
    hard_batch = np.random.normal(-0.5, 0.5, 10)
    mixed_batch = np.concatenate([
        np.random.normal(2.0, 0.5, 4),
        np.random.normal(-0.5, 0.5, 6)
    ])

    for name, batch in [
        ("Easy", easy_batch),
        ("Hard", hard_batch),
        ("Mixed", mixed_batch)
    ]:
        mask, post = gatekeeper.filter_batch(batch)
        print(f"\n{name} Batch")
        print("Keep Mask:", mask)
        print("Posteriors:", np.round(post, 3))