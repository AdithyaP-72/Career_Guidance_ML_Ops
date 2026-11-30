# Experimental challenger model card

- Experiment `5ae93d01cb80a64449da2a6355cee0134cf5b84c44d8da4e0a7394ab1b816dfc` used real 2025 training and controlled synthetic 2026 training.
- complement_nb_cal used 1.96 MB with model p95 of 12.45 ms.
- Synthetic evaluation top-3 changed 79.79% → 84.12%.
- Real 2025 top-3 changed 80.22% → 80.04%.
- Synthetic holdout top-3 changed 80.88% → 85.42%.
- The quality gate passed. The registry decision was `eligible`.

This model supports offline career guidance drift research using simulated 2026 behavior. The experiment measures performance on job-role labels. Production release requires independently collected labelled data and explicit approval.
