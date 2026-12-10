# Manuscript evidence map

## Validation-selected controller

The current selection and scoring implementation lives in [validation_protocol.py](tools/validation_protocol.py). Its [frozen specification](results/validation_protocol/frozen.json) records the estimator hashes, device IDs, dataset identity, group parameter values and validation score for each grouping. The gain-curve alternative reconstructs six training-only regressors. Selection uses 1,250 validation windows with all 16 measured error counts. When two settings have the same score, the first setting in the [declared order](results/validation_protocol/protocol.json) is used. The selected eight strata jointly produced 527,726 errors over 59,700,000 validation bits.

| Result | Evidence |
| --- | --- |
| RQ2 | Three test batches contain 179,100,000 bits. Validation-selected BOLT produced 2,198,801 errors, and the strongest baseline produced 2,310,863 errors. The paired reduction was 4.85%, with a receiver-bootstrap 95% interval of 1.59%–8.33%. BOLT's pooled EVM was 33.104% and its equivalent output SNR was 9.602 dB. |
| RQ3 | The four BER values were 1.3361% for direct/basic, 1.2850% for response/basic, 1.2796% for direct/conditioned and 1.2277% for BOLT. With conditioned allocation, adding response estimation reduced error counts by 4.06%. With response estimation, adding conditioned allocation reduced them by 4.46%. |
| RQ4 | Three Linux single-core timing passes ran the frozen validation-selected controller and verified each selected action. Their means were 0.424, 0.423 and 0.429 ms. The published [timing records](results/validation_explanation/time.csv.gz) use nanoseconds. |
| RQ5 | The [explanation code](source-code/validation-explanation) verifies the cost curves before applying substitutions, counts 32/40 mA rankings against paired waveform outcomes, and replays alternate current choices under the block budget. |
| Checks | The [new audit](tools/verify_validation.py) checks device disjointness, model and dataset hashes, the validation choices, 5,000 online actions, and paired final metrics against each of the 13 original baselines. Selection, decision and scoring run in separate processes. Read manifests accompany the [results](results/validation_protocol). |

This retrospective protocol evaluates a newly validation-selected configuration on the same 20 test receivers and three traffic batches used in prior investigations. The underlying model family has a history of research on these devices. The 4.85% estimate characterizes the current configuration on this device panel.

## Receiver model and RQ1 operating range

The [fixed-grid records](data/fixed_grid) contain 41,600 condition–duration windows from 10,400 initial states. At least one feasible current exists in 18,935 windows. The [sampling check](tools/sample_compact.py) reconstructs the compact edition and the [fixed-grid audit](tools/audit_grid.py) retains the original denominator. The [simulator checks](results/physics) document the nominal receiver and the physical-factor interventions. The [source for grouped physical comparisons](source-code/rq5-interpretability) and the [decision-explanation scripts](source-code/validation-explanation) operate on these receiver and traffic records.

The [earlier release](https://github.com/warmjademe/Microwave-Photonic-Receiver-Bias-Control/tree/3f6af0f203ecaeae15281e363ae0bad7c0e0ccf4) preserves the prior experimental protocol and its results.
