| Variant (seed 42) | Val acc. | Val macro-F1 |
|---|---|---|
| Arch6 (original) | 95.58 | 95.62 |
| + augmentation only | 96.44 | 96.46 |
| + aug + dropout (no BN) | 83.44 | 83.77 |
| + aug + BN (no dropout) | 88.10 | 88.02 |
| + BN + dropout (no aug) | 80.61 | 77.82 |
| + aug + BN + dropout (all) | 80.98 | 81.08 |