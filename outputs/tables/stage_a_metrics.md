| Probe | AUROC | FPR@95%TPR | Best F1 | Best Acc | Cliff's δ | p-value | Complexity ρ_s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Perplexity (PPL)** | 0.719 | 0.823 | 0.709 | 0.666 | +0.439 (medium) | 7.70e-25 | +0.396 |
| **Min-K% Prob (K=20%)** | 0.679 | 0.842 | 0.695 | 0.644 | +0.358 (medium) | 4.55e-17 | +0.409 |
| **Min-K%++ (K=20%)** | 0.652 | 0.831 | 0.693 | 0.621 | +0.305 (small) | 8.81e-13 | +0.366 |
| **Zlib-Normalized Likelihood** | 0.534 | 0.834 | 0.684 | 0.590 | +0.069 (negligible) | 1.07e-01 | +0.541 |
| **AST-Delta-MinK++ (Ours)** | 0.530 | 0.913 | 0.672 | 0.550 | +0.061 (negligible) | 1.54e-01 | +0.248 |
| **Prefix Completion Recall** | 0.500 | 0.950 | 0.667 | 0.500 | +0.000 (negligible) | 1.00e+00 | +0.000 |
| **AST Log-Likelihood Ratio** | 0.461 | 0.910 | 0.667 | 0.530 | -0.077 (negligible) | 7.01e-02 | -0.028 |
| **AST-Delta-MinK (Ours)** | 0.450 | 0.960 | 0.667 | 0.540 | -0.101 (negligible) | 1.80e-02 | -0.022 |
| **CoDeC Context Disruption** | 0.378 | 0.913 | 0.671 | 0.522 | -0.243 (small) | 1.14e-08 | +0.176 |