# PaySim expanded temporal evaluation

On December 31, 2026, the existing AI Studio ensemble was evaluated on **all 93,637 transactions in the original temporal test window**, while streaming the full 6,362,620-row PaySim archive. The model is still the **two-tree, depth-two ensemble trained on a 1% label-blind sample of 63,195 transactions**. This evaluation did not train a new model.

The test window contained 92,249 normal and 1,388 fraud-labeled transactions. At the existing probability threshold of 0.5:

| Metric | Value |
| --- | ---: |
| True positives | 1,388 |
| False negatives | 0 |
| False positives | **18,295** |
| True negatives | 73,954 |
| Precision | **7.05%** |
| Recall | 100.00% |
| F1 | 0.1317 |
| Average precision | 0.2477 |
| Trapezoidal PR-AUC | 0.5762 |

The high recall comes with many false alarms. Passing inference or export tests does not establish useful fraud-detection performance. Average precision and trapezoidal PR-AUC are different calculations; neither value is asserted to equal Spark's binned approximation.

The sample run's time boundaries were retained: training before step 509.2, validation from 509.2 to before 618.1, and testing at step 618.1 onward (integer steps 619–726). This test window includes the 924 test rows scored historically. Weights and thresholds were not selected using the expanded test result. A vectorized scorer agreed with the scalar export on 32 checked cases.

**Full-dataset training and the nine-configuration validation search remain incomplete.** Future model selection must use validation data, with final performance checked on a suitably independent test set.

See [aggregate counts, metrics, confusion matrix and fingerprints](evaluation.json). Transaction rows and weights are excluded.
