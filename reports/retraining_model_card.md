# Experimental challenger model card

- Experiment `22c126364f1ceefcc09efd82543007e70df8bef1026d82a781c8ab1fa54c1b51` used real 2025 training and controlled synthetic 2026 training.
- complement_nb_cal used 1.96 MB with model p95 of 11.85 ms.
- Synthetic evaluation top-3 changed 79.79% → 84.12%.
- Real 2025 top-3 changed 80.22% → 80.04%.
- Synthetic holdout top-3 changed 80.88% → 85.42%.
- The quality gate passed. The registry decision was `eligible`.

This model supports offline career guidance drift research using simulated 2026 behavior. The experiment measures performance on job-role labels. Production release requires independently collected labelled data and explicit approval.
