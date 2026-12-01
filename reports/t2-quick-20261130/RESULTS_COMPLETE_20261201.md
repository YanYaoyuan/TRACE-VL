# T2 quick128: complete fixed-final development results

All three final256 training runs and all six complete evaluations passed the common-input gate before scoring.

Training uses 2,418 distinct TRAIN QAs from 833 source videos. Each arm receives 4,096 additional QA presentations over 256 updates; 1,678 presentations repeat an already used QA. All arms inherit the same Plain128 LoRA and train new readers plus LM LoRA.

Observations are up to128 distinct real frames uniformly sampled from the complete declared causal source prefix. This is an offline sampled-prefix architecture pilot, not continuous2fps ingestion, persistent LM state, or a final official benchmark evaluation.

## nextqa

| Arm | Strict correct | Strict % | Choice correct | Choice % | Valid format | Gold-option NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pair | 1249/1744 | 71.617 | 1249/1744 | 71.617 | 1744/1744 | 0.791972 |
| unary | 1242/1744 | 71.216 | 1242/1744 | 71.216 | 1744/1744 | 0.786809 |
| marginal | 1243/1744 | 71.273 | 1243/1744 | 71.273 | 1744/1744 | 0.789962 |

Positive NLL gain means the pair reader has lower gold-option NLL. Accuracy differences are pair minus reference, in percentage points.

| Reference | NLL gain [95% CI] | Strict gain pp [95% CI] | Choice gain pp [95% CI] |
| --- | ---: | ---: | ---: |
| unary | -0.00516 [-0.00925, -0.00124] | +0.40138 [-0.17016, +0.97759] | +0.40138 [-0.17016, +0.97759] |
| marginal | -0.00201 [-0.00570, +0.00163] | +0.34404 [-0.23447, +0.94589] | +0.34404 [-0.23447, +0.94589] |

Actual frame-count inventory: {"128": 1744}.

## ovo

| Arm | Strict correct | Strict % | Choice correct | Choice % | Valid format | Gold-option NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pair | 350/674 | 51.929 | 350/674 | 51.929 | 674/674 | 1.174799 |
| unary | 356/674 | 52.819 | 356/674 | 52.819 | 674/674 | 1.157318 |
| marginal | 354/674 | 52.522 | 354/674 | 52.522 | 674/674 | 1.172802 |

Positive NLL gain means the pair reader has lower gold-option NLL. Accuracy differences are pair minus reference, in percentage points.

| Reference | NLL gain [95% CI] | Strict gain pp [95% CI] | Choice gain pp [95% CI] |
| --- | ---: | ---: | ---: |
| unary | -0.01748 [-0.02595, -0.00997] | -0.89021 [-2.04386, +0.29030] | -0.89021 [-2.04386, +0.29030] |
| marginal | -0.00200 [-0.00833, +0.00431] | -0.59347 [-1.77606, +0.50336] | -0.59347 [-1.77606, +0.50336] |

Actual frame-count inventory: {"18": 2, "20": 2, "22": 3, "24": 2, "26": 2, "28": 1, "34": 2, "38": 1, "40": 1, "42": 1, "44": 1, "46": 1, "50": 2, "52": 2, "54": 1, "58": 3, "60": 2, "62": 1, "64": 3, "70": 1, "72": 1, "74": 2, "76": 3, "78": 1, "80": 1, "90": 1, "92": 4, "94": 1, "96": 2, "98": 1, "102": 3, "104": 1, "106": 2, "108": 2, "110": 1, "112": 1, "114": 1, "116": 2, "118": 2, "120": 3, "124": 1, "126": 1, "128": 603}.

Available OVO category task macros are reported separately; no official overall score is constructed.

| Category | Arm | Strict macro % | Choice macro % | Gold-option NLL macro |
| --- | --- | ---: | ---: | ---: |
| backward | pair | 32.028 | 32.028 | 1.640586 |
| backward | unary | 31.833 | 31.833 | 1.610354 |
| backward | marginal | 31.704 | 31.704 | 1.641360 |
| realtime | pair | 66.084 | 66.084 | 0.881904 |
| realtime | unary | 67.325 | 67.325 | 0.871552 |
| realtime | marginal | 66.642 | 66.642 | 0.880478 |

| Category | Reference | NLL macro gain [95% CI] | Strict macro gain pp [95% CI] |
| --- | --- | ---: | ---: |
| backward | unary | -0.03023 [-0.04526, -0.01613] | +0.19553 [-1.62866, +2.15645] |
| backward | marginal | +0.00077 [-0.01095, +0.01256] | +0.32464 [-1.52099, +2.49625] |
| realtime | unary | -0.01035 [-0.01953, -0.00138] | -1.24165 [-2.61338, -0.00177] |
| realtime | marginal | -0.00143 [-0.00919, +0.00583] | -0.55856 [-1.64788, +0.24510] |

Per-task raw counts and all auxiliary intervals are retained in final_report.json.

## Interpretation

Both NExT-QA co-primary NLL intervals favor pair: **False**.
P−unary asks whether the complete pair-reader variant improves on the ordinary reader. P−marginal isolates joint value interaction beyond shared pair addressing. These are distinct claims. Nonzero gradients and successful execution alone establish neither.

These repeatedly used development cohorts and one-seed short training run cannot establish novelty, broad generalization, or continuous streaming memory. Strict and choice results are co-reported so output-format learning is not presented as a large understanding gain. No automatic training expansion is authorized by this report.

## Integrity and cost

All checkpoint files, initial tensors, realized QA/LR schedules, active reader gradients from update2 onward, parameter movement, media identities and matching native observations were audited. Prediction/source hashes are in final_report.json.

| Arm | Update wall seconds | Peak allocated GiB/rank | Trainable parameters |
| --- | ---: | ---: | ---: |
| pair | 1967.51 | 10.185 | 14,211,072 |
| unary | 1071.54 | 10.185 | 14,211,072 |
| marginal | 1082.03 | 10.185 | 14,211,072 |

Update wall totals include each arm's realized preparation/cache work. They are not isolated module-throughput measurements; cold-cache construction and warm reuse differ.
