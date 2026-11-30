# Stage 1 results

Candidates are ranked by Pareto layer, descending mean source_val, then descending minimum source_val.

| Candidate | Pareto layer | Mean source_val | Minimum source_val | Mean IID | Mean test_out |
|---|---|---|---|---|---|
| A05 | 0 | 0.888860 | 0.848917 | 0.825811 | 0.821702 |
| A06 | 1 | 0.888590 | 0.847796 | 0.824609 | 0.818507 |
| A09 | 1 | 0.888026 | 0.848559 | 0.827549 | 0.816601 |
| A01 | 2 | 0.888578 | 0.846689 | 0.819317 | 0.812845 |
| A03 | 2 | 0.888578 | 0.846689 | 0.819777 | 0.809490 |
| A07 | 2 | 0.888306 | 0.847168 | 0.824607 | 0.818607 |
| A10 | 2 | 0.887869 | 0.848559 | 0.829262 | 0.819650 |
| A04 | 3 | 0.888492 | 0.845716 | 0.820012 | 0.809871 |
| A02 | 3 | 0.888451 | 0.846689 | 0.819682 | 0.809871 |
| A11 | 3 | 0.887749 | 0.848065 | 0.830607 | 0.819840 |
| A08 | 4 | 0.888179 | 0.846166 | 0.824228 | 0.819078 |
| A12 | 4 | 0.887458 | 0.848065 | 0.828949 | 0.819830 |

Selected candidates are A05, A06, A09.

## Parameter sensitivity

- s_weight=0.5, 4 candidates, mean source_val=0.888525, mean minimum source_val=0.846445.
- s_weight=1, 4 candidates, mean source_val=0.888484, mean minimum source_val=0.847512.
- s_weight=2, 4 candidates, mean source_val=0.887775, mean minimum source_val=0.848312.
- condcov_weight=1, 3 candidates, mean source_val=0.888488, mean minimum source_val=0.848055.
- condcov_weight=2, 3 candidates, mean source_val=0.888303, mean minimum source_val=0.847681.
- condcov_weight=3, 3 candidates, mean source_val=0.888211, mean minimum source_val=0.847307.
- condcov_weight=5, 3 candidates, mean source_val=0.888043, mean minimum source_val=0.846649.
- rd_weight=0, 12 candidates, mean source_val=0.888261, mean minimum source_val=0.847423.
- contrastive_weight=0, 12 candidates, mean source_val=0.888261, mean minimum source_val=0.847423.

## Changes from the preceding control

- A01 versus A00, mean source_val change -0.001139, minimum source_val change -0.001898.
  - Caltech, source_val change -0.001898, IID change -0.002650, test_out change +0.000000.
  - LabelMe, source_val change -0.002977, IID change -0.016941, test_out change -0.018832.
  - Pascal, source_val change -0.001524, IID change +0.000740, test_out change +0.010370.
  - SUN, source_val change +0.001841, IID change -0.001904, test_out change -0.007622.
  - At least one source-validation objective failed to improve. Review the recorded raw and weighted losses for excessive constraint or interaction effects.
- A02 versus A00, mean source_val change -0.001266, minimum source_val change -0.001898.
  - Caltech, source_val change -0.001898, IID change -0.002650, test_out change +0.000000.
  - LabelMe, source_val change -0.002977, IID change -0.016941, test_out change -0.018832.
  - Pascal, source_val change -0.002033, IID change +0.002962, test_out change +0.000000.
  - SUN, source_val change +0.001841, IID change -0.002666, test_out change -0.009146.
  - At least one source-validation objective failed to improve. Review the recorded raw and weighted losses for excessive constraint or interaction effects.
- A03 versus A00, mean source_val change -0.001139, minimum source_val change -0.001898.
  - Caltech, source_val change -0.001898, IID change -0.002650, test_out change +0.000000.
  - LabelMe, source_val change -0.002977, IID change -0.016941, test_out change -0.018832.
  - Pascal, source_val change -0.001524, IID change +0.002962, test_out change +0.000000.
  - SUN, source_val change +0.001841, IID change -0.002285, test_out change -0.010671.
  - At least one source-validation objective failed to improve. Review the recorded raw and weighted losses for excessive constraint or interaction effects.
- A04 versus A00, mean source_val change -0.001226, minimum source_val change -0.002870.
  - Caltech, source_val change -0.002870, IID change -0.002650, test_out change +0.000000.
  - LabelMe, source_val change -0.002977, IID change -0.016000, test_out change -0.018832.
  - Pascal, source_val change -0.001524, IID change +0.002962, test_out change +0.000000.
  - SUN, source_val change +0.002469, IID change -0.002285, test_out change -0.009146.
  - At least one source-validation objective failed to improve. Review the recorded raw and weighted losses for excessive constraint or interaction effects.
- A05 versus A00, mean source_val change -0.000858, minimum source_val change +0.000331.
  - Caltech, source_val change +0.000331, IID change -0.003534, test_out change +0.000000.
  - LabelMe, source_val change -0.002541, IID change -0.003294, test_out change +0.000000.
  - Pascal, source_val change -0.003557, IID change +0.004813, test_out change +0.016296.
  - SUN, source_val change +0.002335, IID change +0.007235, test_out change +0.003049.
  - At least one source-validation objective failed to improve. Review the recorded raw and weighted losses for excessive constraint or interaction effects.
- A06 versus A00, mean source_val change -0.001127, minimum source_val change -0.000790.
  - Caltech, source_val change -0.000790, IID change -0.003534, test_out change +0.000000.
  - LabelMe, source_val change -0.002498, IID change -0.008471, test_out change -0.011299.
  - Pascal, source_val change -0.002929, IID change +0.005183, test_out change +0.014815.
  - SUN, source_val change +0.001707, IID change +0.007235, test_out change +0.003049.
  - At least one source-validation objective failed to improve. Review the recorded raw and weighted losses for excessive constraint or interaction effects.
- A07 versus A00, mean source_val change -0.001411, minimum source_val change -0.001418.
  - Caltech, source_val change -0.001418, IID change -0.003534, test_out change +0.000000.
  - LabelMe, source_val change -0.003006, IID change -0.008471, test_out change -0.009416.
  - Pascal, source_val change -0.002929, IID change +0.005553, test_out change +0.013333.
  - SUN, source_val change +0.001707, IID change +0.006855, test_out change +0.003049.
  - At least one source-validation objective failed to improve. Review the recorded raw and weighted losses for excessive constraint or interaction effects.
- A08 versus A00, mean source_val change -0.001538, minimum source_val change -0.002420.
  - Caltech, source_val change -0.002420, IID change -0.003534, test_out change +0.000000.
  - LabelMe, source_val change -0.003006, IID change -0.008471, test_out change -0.007533.
  - Pascal, source_val change -0.002929, IID change +0.005183, test_out change +0.013333.
  - SUN, source_val change +0.002201, IID change +0.005712, test_out change +0.003049.
  - At least one source-validation objective failed to improve. Review the recorded raw and weighted losses for excessive constraint or interaction effects.
- A09 versus A00, mean source_val change -0.001692, minimum source_val change -0.000028.
  - Caltech, source_val change -0.000028, IID change -0.002650, test_out change +0.000000.
  - LabelMe, source_val change -0.003528, IID change -0.010353, test_out change -0.011299.
  - Pascal, source_val change -0.005679, IID change +0.011847, test_out change +0.014815.
  - SUN, source_val change +0.002469, IID change +0.013328, test_out change -0.004573.
  - At least one source-validation objective failed to improve. Review the recorded raw and weighted losses for excessive constraint or interaction effects.
- A10 versus A00, mean source_val change -0.001848, minimum source_val change -0.000028.
  - Caltech, source_val change -0.000028, IID change -0.002650, test_out change +0.000000.
  - LabelMe, source_val change -0.003528, IID change -0.010353, test_out change -0.011299.
  - Pascal, source_val change -0.005679, IID change +0.011847, test_out change +0.014815.
  - SUN, source_val change +0.001841, IID change +0.020183, test_out change +0.007622.
  - At least one source-validation objective failed to improve. Review the recorded raw and weighted losses for excessive constraint or interaction effects.
- A11 versus A00, mean source_val change -0.001968, minimum source_val change -0.000521.
  - Caltech, source_val change -0.000521, IID change -0.002650, test_out change +0.000000.
  - LabelMe, source_val change -0.003514, IID change -0.004235, test_out change -0.007533.
  - Pascal, source_val change -0.005679, IID change +0.011107, test_out change +0.013333.
  - SUN, source_val change +0.001841, IID change +0.020183, test_out change +0.006098.
  - At least one source-validation objective failed to improve. Review the recorded raw and weighted losses for excessive constraint or interaction effects.
- A12 versus A00, mean source_val change -0.002260, minimum source_val change -0.000521.
  - Caltech, source_val change -0.000521, IID change -0.002650, test_out change +0.000000.
  - LabelMe, source_val change -0.003514, IID change -0.004235, test_out change -0.007533.
  - Pascal, source_val change -0.006217, IID change +0.003332, test_out change +0.014815.
  - SUN, source_val change +0.001214, IID change +0.021325, test_out change +0.004573.
  - At least one source-validation objective failed to improve. Review the recorded raw and weighted losses for excessive constraint or interaction effects.

Target-domain metrics are recorded for research interpretation. Source-validation metrics alone determine selection.
