| subset | model | protocol | n_test | seeds | AUC | TPR@0.1% | TPR@1% | F1 |
|---|---|---|---|---|---|---|---|---|
| all | Formal-7 LR | P2 in-time (W0) | 4054 | 3 | 0.782 ± 0.000 | 0.5 ± 0.0 | 9.6 ± 0.0 | 72.1 ± 0.0 |
| all | Formal-7 LR | P2 future (pooled) | 70908 | 3 | 0.707 ± 0.000 | 0.0 ± 0.0 | 2.9 ± 0.0 | 70.1 ± 0.0 |
| all | XGBoost (lexical) | P2 in-time (W0) | 4054 | 3 | 0.955 ± 0.001 | 44.6 ± 2.2 | 68.9 ± 2.7 | 87.6 ± 0.2 |
| all | XGBoost (lexical) | P2 future (pooled) | 70908 | 3 | 0.878 ± 0.001 | 18.0 ± 1.7 | 43.0 ± 3.2 | 77.1 ± 0.4 |
| all | CNN-BiLSTM | P2 in-time (W0) | 4054 | 3 | 0.981 ± 0.001 | 67.7 ± 3.9 | 83.5 ± 2.2 | 93.0 ± 0.3 |
| all | CNN-BiLSTM | P2 future (pooled) | 70908 | 3 | 0.893 ± 0.002 | 27.5 ± 4.3 | 48.0 ± 2.6 | 77.7 ± 1.2 |
| all | DistilBERT | P2 in-time (W0) | 4054 | 3 | 0.992 ± 0.000 | 79.4 ± 4.2 | 89.1 ± 1.2 | 95.5 ± 0.1 |
| all | DistilBERT | P2 future (pooled) | 70908 | 3 | 0.943 ± 0.001 | 43.2 ± 3.2 | 58.3 ± 2.2 | 83.2 ± 1.5 |
| strict | Formal-7 LR | P2 in-time (W0) | 3824 | 3 | 0.766 ± 0.000 | 0.2 ± 0.0 | 6.4 ± 0.0 | 69.8 ± 0.0 |
| strict | Formal-7 LR | P2 future (pooled) | 69303 | 3 | 0.702 ± 0.000 | 0.0 ± 0.0 | 2.9 ± 0.0 | 70.4 ± 0.0 |
| strict | XGBoost (lexical) | P2 in-time (W0) | 3824 | 3 | 0.952 ± 0.001 | 41.5 ± 2.3 | 67.3 ± 2.8 | 86.7 ± 0.2 |
| strict | XGBoost (lexical) | P2 future (pooled) | 69303 | 3 | 0.878 ± 0.001 | 17.8 ± 1.7 | 43.0 ± 3.3 | 77.2 ± 0.4 |
| strict | CNN-BiLSTM | P2 in-time (W0) | 3824 | 3 | 0.980 ± 0.001 | 66.4 ± 3.8 | 82.4 ± 2.3 | 92.3 ± 0.3 |
| strict | CNN-BiLSTM | P2 future (pooled) | 69303 | 3 | 0.893 ± 0.002 | 27.6 ± 4.3 | 48.1 ± 2.6 | 77.8 ± 1.3 |
| strict | DistilBERT | P2 in-time (W0) | 3824 | 3 | 0.992 ± 0.000 | 78.2 ± 4.3 | 88.3 ± 1.3 | 95.1 ± 0.1 |
| strict | DistilBERT | P2 future (pooled) | 69303 | 3 | 0.943 ± 0.001 | 43.3 ± 3.2 | 58.4 ± 2.2 | 83.3 ± 1.6 |
