# Adaptive Posterior-Based Gatekeeper for High-Stakes RAG  
## A Calibrated Empirical Bayes Filtering Framework

---

## Overview

This project implements a **Batch-Relative Filtering System** for Retrieval-Augmented Generation (RAG) in high-stakes domains such as legal precedent analysis.

For each query:

- A retriever returns **Top 10 candidate documents**
- A Judge model assigns each document a **raw logit score** \( z_i \)

These logits suffer from contextual drift:

- Easy batch → logits high
- Hard batch → logits low
- Mixed batch → heterogeneous distribution

A fixed global threshold fails because score distributions shift across queries.

This project designs a statistically principled filtering pipeline that:

- Adapts to batch-level difficulty
- Reduces noise in strong batches
- Preserves signal in weak batches
- Never returns zero documents
- Remains statistically interpretable

The solution combines calibration, likelihood modeling, empirical Bayes prior estimation, posterior inference, and FDR-controlled screening.

---

# Project Structure

```
.
├── BayesFDRCalibratedRetrieval.py
├── FDRControl.py
├── HypothesisTesting.py
├── MixtureModelling.py
├── ProperScoreCalibration.py
├── KNLPG_A1_Q2.pdf
├── KNLPG_A1_Q2_001.pdf
├── KNLPG_A1_Q2_002.pdf
├── Report.txt
└── README.md
```

---

# System Architecture

The system is composed of four conceptual layers.

---

## 1. Proper Score Calibration  
(File: `ProperScoreCalibration.py`)

Raw logits are globally calibrated using temperature scaling:

\[
p_i = \sigma(z_i / T)
\]

Where:

- \( \sigma \) is the sigmoid function  
- \( T \) is learned using negative log-likelihood minimization  

Interpretation:

If calibrated score = 0.8, approximately 80% of such items are relevant in validation data.

Calibration is performed once on labeled validation data and then fixed.

---

## 2. Mixture Modeling of Score Distributions  
(File: `MixtureModelling.py`)

Using labeled validation data, Gaussian densities are estimated:

Relevant:
\[
s \mid r=1 \sim \mathcal{N}(\mu_1, \sigma_1^2)
\]

Irrelevant:
\[
s \mid r=0 \sim \mathcal{N}(\mu_0, \sigma_0^2)
\]

This provides likelihood functions:

\[
p(s \mid r=1), \quad p(s \mid r=0)
\]

These parameters remain fixed after training.

---

## 3. Empirical Bayes Prior Adaptation  
(File: `BayesFDRCalibratedRetrieval.py`)

Global relevance rate:

\[
\pi_0 = P(r=1)
\]

Because relevance prevalence varies per query, a batch-specific prior is estimated using fixed-point iteration:

1. Initialize \( \pi = \pi_0 \)
2. Compute posterior probabilities
3. Update \( \pi = \text{mean posterior} \)
4. Repeat for several iterations

This solves:

\[
\pi_{batch} = \frac{1}{n} \sum_i P(r=1 \mid s_i, \pi_{batch})
\]

Interpretation:

- Easy batch → prior increases  
- Hard batch → prior decreases  
- Mixed batch → prior stabilizes  

Only the prior adapts. Likelihood parameters remain global.

---

## 4️. Posterior Probability Inference

For each document:

\[
P(r=1 \mid s) =
\frac{p(s \mid r=1)\pi_{batch}}
{p(s \mid r=1)\pi_{batch} + p(s \mid r=0)(1 - \pi_{batch})}
\]

Posterior probability is the core inferential quantity of the system.

No raw-score thresholding is used.

---

## 5️. FDR-Controlled Screening  
(File: `FDRControl.py`)

The system defines:

\[
p_i = 1 - P(r=1 \mid s_i)
\]

These values represent posterior probabilities that a document is irrelevant.

The Benjamini–Hochberg procedure is applied at level \( \alpha \).

Interpretation:

Documents with sufficiently small posterior probability of irrelevance are retained.

This controls expected false discoveries under the model.

This is a posterior-based FDR mechanism, not classical null tail testing.

---

## 6️. Hypothesis Framing  
(File: `HypothesisTesting.py`)

The filtering logic can be interpreted as testing:

- \( H_0 \): Document is irrelevant  
- \( H_1 \): Document is relevant  

Posterior complements serve as ranking statistics.

This provides a formal decision-theoretic perspective on the retrieval filtering process.

---

## 7️. Survival Safeguard

If no document survives FDR screening:

The system selects the document with the highest posterior probability.

This guarantees:

- At least one document returned
- No catastrophic empty output

---

# Behavior Under Drift

### Easy Batch
- Calibrated scores high
- Posterior probabilities high
- FDR retains multiple documents

### Hard Batch
- Posterior probabilities low
- Most rejected
- Safeguard retains strongest candidate

### Mixed Batch
- Posterior separation emerges
- FDR selects high-confidence subset

Strictness adapts automatically through prior and posterior structure.

---

# How to Run

Install dependencies:

```
pip install numpy scipy
```

Run the main retrieval pipeline:

```
python BayesFDRCalibratedRetrieval.py
```

This will:

- Perform calibration
- Fit mixture model
- Estimate batch prior
- Compute posteriors
- Apply FDR filtering
- Output boolean keep/discard mask

---

# Key Properties

This system is:

✔ Globally calibrated  
✔ Likelihood-based  
✔ Empirical Bayes adaptive  
✔ Posterior-driven  
✔ FDR-controlled  
✔ Catastrophe-safe  

It does not:

✘ Use fixed raw-score thresholds  
✘ Use posterior > 0.5 cutoffs  
✘ Mix classical p-values with Bayesian posteriors  
✘ Depend on equal-variance monotonicity assumptions  

---

# Robustness

Although batch size is small (n=10):

- Density parameters are learned globally  
- Only the prior adapts locally  
- Prior is clipped to prevent degeneracy  
- Fallback prevents empty outputs  

If Gaussian assumptions are inadequate, density estimation can be replaced without changing the architecture.

---

# Report Documentation

Formal derivations and theoretical justification are provided in: `KNLPG_A1_Q2.pdf`

The report includes:

- Calibration derivations
- Empirical Bayes formulation
- Posterior equations
- FDR characterization
- Drift behavior analysis

---

# Final Characterization

This Dynamic Gatekeeper transforms drifting model scores into probabilistic evidence.

It does not threshold raw scores.

It performs adaptive evidence-based screening using posterior belief under an explicit generative model.

---

# Author

Tanmay Pratap Singh  
IIT Mandi

---

# License

For academic submission and educational use.