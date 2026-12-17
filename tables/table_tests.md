| Comparison         | Against                     |   p (Wilcoxon) |   p (Holm) |   A12 |
|:-------------------|:----------------------------|---------------:|-----------:|------:|
| Automatic, F1      | B1 Spec validation          |          0.002 |     0.0137 |  1    |
| Automatic, F1      | B2 Execution filter         |          0.002 |     0.0137 |  1    |
| Automatic, F1      | B3 Self-consistency         |          0.002 |     0.0137 |  1    |
| Automatic, F1      | B4 Spec + execution         |          0.002 |     0.0137 |  1    |
| Automatic, F1      | B5 Execution + mutation     |          0.002 |     0.0137 |  1    |
| Automatic, F1      | OracleGuard-LR (auto)       |          0.002 |     0.0137 |  1    |
| Automatic, F1      | LR on raw signals (auto)    |          0.002 |     0.0137 |  1    |
| Automatic, RHR     | B1 Spec validation          |          0.002 |     0.0137 |  0    |
| Automatic, RHR     | B2 Execution filter         |          0.002 |     0.0137 |  0    |
| Automatic, RHR     | B3 Self-consistency         |          0.002 |     0.0137 |  0    |
| Automatic, RHR     | B4 Spec + execution         |          0.002 |     0.0137 |  0    |
| Automatic, RHR     | B5 Execution + mutation     |          0.002 |     0.0137 |  0    |
| Automatic, RHR     | OracleGuard-LR (auto)       |          0.002 |     0.0137 |  0    |
| Automatic, RHR     | LR on raw signals (auto)    |          0.002 |     0.0137 |  0    |
| Automatic, AUROC   | B1 Spec validation          |          0.002 |     0.0098 |  1    |
| Automatic, AUROC   | B2 Execution filter         |          0.002 |     0.0098 |  1    |
| Automatic, AUROC   | B3 Self-consistency         |          0.002 |     0.0098 |  1    |
| Automatic, AUROC   | OracleGuard-LR (auto)       |          0.002 |     0.0098 |  1    |
| Automatic, AUROC   | LR on raw signals (auto)    |          0.002 |     0.0098 |  1    |
| Human-in-loop, FDC | B6 Review all failures      |          0.002 |     0.0059 |  0    |
| Human-in-loop, FDC | B7 Random review, same load |          0.002 |     0.0059 |  1    |
| Human-in-loop, FDC | OracleGuard (auto)          |          0.002 |     0.0059 |  1    |
| Human-in-loop, RHR | B6 Review all failures      |          0.002 |     0.0059 |  0    |
| Human-in-loop, RHR | B7 Random review, same load |          0.002 |     0.0059 |  0.86 |
| Human-in-loop, RHR | OracleGuard (auto)          |          0.002 |     0.0059 |  0.86 |