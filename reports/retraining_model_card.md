# Experimental challenger model card

- Experiment `9f5e356a1ddd324e57a3436c7d5740ea62db0649d61e6df77a0eee4bf68cfcb1` used real 2025 training and controlled synthetic 2026 training.
- complement_nb_cal used 1.96 MB with model p95 of 7.38 ms.
- Synthetic evaluation top-3 changed 79.79% → 84.17%.
- Real 2025 top-3 changed 80.22% → 80.06%.
- Synthetic holdout top-3 changed 80.88% → 85.29%.
- The quality gate passed. The registry decision was `eligible`.

This model supports offline career guidance drift research using simulated 2026 behavior. The experiment measures performance on job-role labels. Production release requires independently collected labelled data and explicit approval.
