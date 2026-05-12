# Judge Bias Report

## Bias Table

| Bias | Metric | Value | Observation |
|---|---|---:|---|
| Position bias | A wins when listed first | 10/30 (33.3%) | Within acceptable range |
| Length bias | B wins when longer | 15/29 (51.7%) | No major length bias |

## Supporting Table

| Sample | len(A) | len(B) | len(B)-len(A) | final winner |
|---|---:|---:|---:|---|
| 1 | 2 | 131 | 129 | B |
| 2 | 2 | 129 | 127 | A |
| 3 | 2 | 91 | 89 | B |
| 4 | 2 | 131 | 129 | B |
| 5 | 2 | 131 | 129 | B |
| 6 | 69 | 135 | 66 | tie |
| 7 | 76 | 121 | 45 | A |
| 8 | 8 | 98 | 90 | B |
| 9 | 2 | 140 | 138 | B |
| 10 | 2 | 147 | 145 | B |

## Mitigation Conclusion

- Keep swap-and-average for every pairwise comparison to reduce position bias.
- Add a rubric penalty for verbosity if future judges keep rewarding longer answers.
- Review multi-context pairs separately because they create the highest disagreement rate.