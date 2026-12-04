# 6. MODEL PERFORMANCE METRICS

| Metric | Value | Notes |
|---|---:|---|
| CNN Test Accuracy | 94.44% | Correctly classified certificate images on the test dataset. |
| CNN Precision | 88.89% | Proportion of certificates predicted as tampered that are actually tampered. |
| CNN Recall | 100.00% | Proportion of actual tampered certificates correctly detected. |
| CNN F1-Score | 94.12% | Harmonic mean of precision and recall; calculated from test results. |
| Siamese Test Accuracy | 93.50% | Correctly classified matching and non-matching image pairs. |
| Siamese Precision | 93.27% | Proportion of predicted matching pairs that are genuine matches. |
| Siamese Recall | 94.17% | Proportion of actual matching pairs correctly identified. |
| Siamese F1-Score | 93.72% | Harmonic mean of Siamese precision and recall. |
| Isolation Forest Anomaly Score | Generated during analysis | Indicates how unusual an academic record is. |
| Average Inference Time | To be measured | Time taken to analyse one uploaded certificate. |
