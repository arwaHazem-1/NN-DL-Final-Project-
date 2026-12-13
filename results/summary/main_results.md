| Source | Model | Accuracy | Precision | Recall | F1 | Specificity | Seeds |
|---|---|---|---|---|---|---|---|
| Paper (malaria, 2 classes, 5-fold CV) | Arch6 64x64x64 | 97.72 | 99.04 | 96.50 | 97.75 | 99.01 | - |
| Ours: brain MRI (4 classes, test) | Arch6 (paper model) | 90.99 ± 0.34 | 91.24 ± 0.37 | 90.89 ± 0.34 | 90.82 ± 0.36 | 97.00 ± 0.11 | 3 |
| Ours: brain MRI (4 classes, test) | MLP baseline | 83.23 ± 0.25 | 83.46 ± 0.12 | 83.09 ± 0.25 | 82.93 ± 0.23 | 94.41 ± 0.09 | 3 |
| Ours: brain MRI (4 classes, test) | Arch6 + augmentation (bonus) | 91.16 ± 0.36 | 91.83 ± 0.34 | 91.02 ± 0.37 | 90.90 ± 0.39 | 97.05 ± 0.12 | 3 |
| Ours: paper's malaria data (test) | Arch6 (paper model) | 93.97 ± 0.19 | 93.43 ± 0.52 | 94.60 ± 0.34 | 94.01 ± 0.17 | 93.34 ± 0.58 | 3 |
| Ours: paper's malaria data (test) | Arch6 + augmentation (bonus) | 95.27 ± 0.13 | 94.94 ± 0.17 | 95.63 ± 0.46 | 95.28 ± 0.15 | 94.90 ± 0.20 | 3 |
| Ours: Arabic letters AHCD (28 classes, test) | Arch6 (paper model) | 89.32 ± 0.48 | 89.67 ± 0.40 | 89.32 ± 0.48 | 89.31 ± 0.49 | 99.60 ± 0.02 | 3 |
| Ours: Arabic letters AHCD (28 classes, test) | MLP baseline | 77.68 ± 0.18 | 78.04 ± 0.12 | 77.68 ± 0.18 | 77.62 ± 0.15 | 99.17 ± 0.01 | 3 |
| Ours: Arabic letters AHCD (28 classes, test) | Arch6 + augmentation, no flip (bonus) | 92.61 ± 0.82 | 92.80 ± 0.77 | 92.61 ± 0.82 | 92.59 ± 0.82 | 99.73 ± 0.03 | 3 |

Brain MRI and Arabic: macro averages over classes. Malaria (and the paper): positive class = parasitized. Mean ± std over the seeds listed (42, 7, 2024).