# Results (test set, after the 400 s normal baseline of each experiment)

|                                      |    F1 |   Precision |   Recall |   FAR % |   MAR % |   Median delay (s) |   F1 without filter |   Fidelity to detector |
|:-------------------------------------|------:|------------:|---------:|--------:|--------:|-------------------:|--------------------:|-----------------------:|
| Isolation Forest                     | 0.559 |       0.772 |    0.438 |  15.254 |  56.217 |             42.000 |               0.572 |                nan     |
| PCA (Q statistic)                    | 0.633 |       0.896 |    0.489 |   6.677 |  51.131 |             63.000 |               0.635 |                nan     |
| Autoencoder (MLP)                    | 0.739 |       0.751 |    0.728 |  28.525 |  27.194 |             47.000 |               0.741 |                nan     |
| Rules (explaining Autoencoder (MLP)) | 0.722 |       0.797 |    0.659 |  19.836 |  34.069 |             57.000 |             nan     |                  0.864 |

Best detector: **Autoencoder (MLP)**

## F1 per experiment family (best detector)

| family   |    F1 |
|:---------|------:|
| other    | 0.773 |
| valve1   | 0.729 |
| valve2   | 0.663 |

## Published SKAB results for context (F1, outlier detection)

|                         |   F1 |
|:------------------------|-----:|
| Conv-AE                 | 0.78 |
| MSET                    | 0.78 |
| T-squared+Q (PCA-based) | 0.76 |
| LSTM-AE                 | 0.74 |
| Vanilla AE              | 0.39 |
| Isolation forest        | 0.29 |
