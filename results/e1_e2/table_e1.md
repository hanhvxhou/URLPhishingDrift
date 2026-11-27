| subset | model | protocol | n_test | seeds | AUC | TPR@0.1% | TPR@1% | F1 |
|---|---|---|---|---|---|---|---|---|
| all | Formal-7 LR | P0 random | 75038 | 5 | 0.734 ± 0.002 | 0.1 ± 0.0 | 4.8 ± 0.1 | 72.9 ± 0.1 |
| all | Formal-7 LR | P1 domain-disjoint | 74962 | 5 | 0.741 ± 0.000 | 0.1 ± 0.0 | 4.8 ± 0.0 | 73.1 ± 0.0 |
| all | Formal-7 LR | P2 in-time (W0) | 1591 | 5 | 0.765 ± 0.000 | 0.7 ± 0.0 | 7.8 ± 0.0 | 70.0 ± 0.0 |
| all | Formal-7 LR | P2 future (pooled) | 73371 | 5 | 0.701 ± 0.000 | 0.1 ± 0.0 | 2.6 ± 0.0 | 63.7 ± 0.0 |
| all | XGBoost (lexical) | P0 random | 75038 | 5 | 0.952 ± 0.001 | 50.0 ± 2.3 | 69.2 ± 0.3 | 89.2 ± 0.1 |
| all | XGBoost (lexical) | P1 domain-disjoint | 74962 | 5 | 0.946 ± 0.000 | 45.0 ± 1.1 | 65.9 ± 0.2 | 88.3 ± 0.0 |
| all | XGBoost (lexical) | P2 in-time (W0) | 1591 | 5 | 0.960 ± 0.001 | 33.8 ± 2.8 | 75.5 ± 0.9 | 87.7 ± 0.7 |
| all | XGBoost (lexical) | P2 future (pooled) | 73371 | 5 | 0.860 ± 0.002 | 10.9 ± 1.7 | 48.0 ± 1.3 | 76.9 ± 1.9 |
| all | CNN-BiLSTM | P0 random | 75038 | 5 | 0.989 ± 0.000 | 79.3 ± 0.8 | 89.1 ± 0.4 | 95.4 ± 0.1 |
| all | CNN-BiLSTM | P1 domain-disjoint | 74962 | 5 | 0.985 ± 0.000 | 71.9 ± 0.8 | 85.0 ± 0.4 | 94.6 ± 0.1 |
| all | CNN-BiLSTM | P2 in-time (W0) | 1591 | 5 | 0.940 ± 0.008 | 33.3 ± 4.6 | 49.7 ± 1.7 | 84.8 ± 1.5 |
| all | CNN-BiLSTM | P2 future (pooled) | 73371 | 5 | 0.851 ± 0.006 | 11.1 ± 3.4 | 25.7 ± 1.6 | 79.1 ± 1.1 |
| all | DistilBERT | P0 random | 75038 | 5 | 0.992 ± 0.000 | 81.9 ± 0.7 | 91.3 ± 0.3 | 96.2 ± 0.1 |
| all | DistilBERT | P1 domain-disjoint | 74962 | 5 | 0.989 ± 0.000 | 71.6 ± 1.4 | 85.1 ± 0.3 | 95.3 ± 0.1 |
| all | DistilBERT | P2 in-time (W0) | 1591 | 5 | 0.983 ± 0.002 | 61.1 ± 10.2 | 75.4 ± 2.3 | 92.6 ± 0.2 |
| all | DistilBERT | P2 future (pooled) | 73371 | 5 | 0.933 ± 0.005 | 38.0 ± 9.2 | 57.0 ± 4.4 | 86.4 ± 1.3 |
| strict | Formal-7 LR | P0 random | 69276 | 5 | 0.731 ± 0.002 | 0.1 ± 0.0 | 4.7 ± 0.2 | 73.1 ± 0.1 |
| strict | Formal-7 LR | P1 domain-disjoint | 71225 | 5 | 0.739 ± 0.000 | 0.1 ± 0.0 | 4.8 ± 0.0 | 73.0 ± 0.0 |
| strict | Formal-7 LR | P2 in-time (W0) | 1515 | 5 | 0.752 ± 0.000 | 0.6 ± 0.0 | 4.9 ± 0.0 | 67.8 ± 0.0 |
| strict | Formal-7 LR | P2 future (pooled) | 71847 | 5 | 0.695 ± 0.000 | 0.1 ± 0.0 | 2.5 ± 0.0 | 63.8 ± 0.0 |
| strict | XGBoost (lexical) | P0 random | 69276 | 5 | 0.950 ± 0.001 | 49.9 ± 2.3 | 69.0 ± 0.3 | 89.0 ± 0.1 |
| strict | XGBoost (lexical) | P1 domain-disjoint | 71225 | 5 | 0.946 ± 0.000 | 45.1 ± 1.2 | 66.1 ± 0.2 | 88.2 ± 0.0 |
| strict | XGBoost (lexical) | P2 in-time (W0) | 1515 | 5 | 0.957 ± 0.001 | 30.9 ± 2.8 | 74.0 ± 1.1 | 86.8 ± 0.7 |
| strict | XGBoost (lexical) | P2 future (pooled) | 71847 | 5 | 0.861 ± 0.002 | 10.8 ± 1.7 | 47.9 ± 1.3 | 77.0 ± 1.9 |
| strict | CNN-BiLSTM | P0 random | 69276 | 5 | 0.989 ± 0.000 | 79.2 ± 0.8 | 89.2 ± 0.4 | 95.4 ± 0.1 |
| strict | CNN-BiLSTM | P1 domain-disjoint | 71225 | 5 | 0.985 ± 0.000 | 72.1 ± 0.7 | 85.1 ± 0.4 | 94.6 ± 0.1 |
| strict | CNN-BiLSTM | P2 in-time (W0) | 1515 | 5 | 0.937 ± 0.008 | 29.9 ± 4.6 | 46.6 ± 1.9 | 83.6 ± 1.6 |
| strict | CNN-BiLSTM | P2 future (pooled) | 71847 | 5 | 0.850 ± 0.006 | 11.2 ± 3.5 | 25.9 ± 1.6 | 79.3 ± 1.1 |
| strict | DistilBERT | P0 random | 69276 | 5 | 0.992 ± 0.000 | 81.7 ± 0.7 | 91.4 ± 0.3 | 96.2 ± 0.1 |
| strict | DistilBERT | P1 domain-disjoint | 71225 | 5 | 0.989 ± 0.000 | 71.7 ± 1.4 | 85.2 ± 0.3 | 95.4 ± 0.1 |
| strict | DistilBERT | P2 in-time (W0) | 1515 | 5 | 0.982 ± 0.002 | 58.9 ± 10.8 | 73.9 ± 2.3 | 92.0 ± 0.2 |
| strict | DistilBERT | P2 future (pooled) | 71847 | 5 | 0.934 ± 0.005 | 38.2 ± 9.2 | 57.1 ± 4.3 | 86.5 ± 1.4 |
