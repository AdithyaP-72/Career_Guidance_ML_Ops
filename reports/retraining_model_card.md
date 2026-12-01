# Experimental challenger model card

- Experiment `c9defaf3a0b0661ea50228e8fefa75a9bf5018e305b04e52fe6097c34992aa09` used real 2025 training and controlled synthetic 2026 training.
- complement_nb_cal used 1.96 MB with model p95 of 7.86 ms.
- Synthetic evaluation top-3 changed 79.79% → 84.17%.
- Real 2025 top-3 changed 80.22% → 80.06%.
- Synthetic holdout top-3 changed 80.88% → 85.29%.
- The quality gate passed. The registry decision was `eligible`.

This model supports offline career guidance drift research using simulated 2026 behavior. The experiment measures performance on job-role labels. Production release requires independently collected labelled data and explicit approval.
