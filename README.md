# Problem-Set-5

**ECON 5200 · Causal Machine Learning & Applied Analytics**

## Overview

This project builds and evaluates a churn prediction model, then answers the central question: *can we use it to decide who gets a retention discount?*

The answer is no—a model that predicts who will churn does not identify who would be retained by a discount. This project demonstrates why, using simulated customer data with heterogeneous treatment response uncorrelated with churn risk.

## Contents

- **`Econ_5200_PS5.ipynb`** – The main notebook with all four phases:
  - Phase 1: Simulated customer data and churn model pipeline
  - Phase 2: Held-out evaluation, top-decile lift, and revenue calculation
  - Phase 2.2: Causal threats to identification; wasted spend analysis
  - Phase 3: Shipped module (`src/churn_pipeline.py`)
  - Phase 4: Uplift estimators (T-learner, S-learner) and engagement memo

- **`src/churn_pipeline.py`** – Production-ready module exporting:
  - `build_pipeline()` – fitted-inside-CV preprocessing and logistic regression
  - `evaluate(model, X, y)` – ROC AUC, AP, Brier, log loss, precision, recall, F1, calibration
  - `targeting_value(model, X, y, cost, depth, save_rate)` – expected retained revenue
  - `__main__` – end-to-end demo with leakage assertion

- **`ai-appendix.md`** – AI transcript for Phase 4, with both prompt versions and the model's output

## Key Findings

**Churn model (seed 2026):** ROC AUC 0.826, AP 0.565, top-decile lift 3.56×.

**Targeting by churn risk:** Reaches 200 non-responding customers (wasted spend $1,000 at $5 per offer). Oracle-informed targeting wastes only $770.

**Uplift estimators (seed 42, 8,000 customers):**
- S-learner captures 93% of oracle gain (Spearman correlation 0.118 with true uplift)
- T-learner captures 62% (Spearman 0.074)
- Churn risk alone captures 47% (Spearman 0.045)
- Bootstrap CI on the S-learner's advantage over risk includes 0—promising, not proven

**Recommendation:** Run a randomised experiment on the top 30% by predicted uplift, with n sized by power calculation, before rolling out uplift-based targeting.

## How to Run

```bash
# Install dependencies
pip install scikit-learn pandas numpy scipy matplotlib

# Run the notebook
jupyter notebook Econ_5200_PS5.ipynb

# Or run the module standalone
python src/churn_pipeline.py
