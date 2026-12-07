# Forward test of the calibrated-probability models

Generated 2026-12-07T07:23:52Z from commit `053d3094e6`. The models were frozen at 2026-11-13T00:00:00Z: the served bundle as shipped, and every other method fitted once on the 964,103 training snapshots (prediction times 2022-07-25T20:00:00Z to 2026-11-10T20:37:30Z). The test uses contracts collected afterwards and, in the main set, only predictions made at or after the freeze, so each one is a prediction the frozen model could have made live.

## Data

15,234 resolved contracts in 4,588 events, 39,016 prediction snapshots after the freeze (prediction times 2026-11-13T00:00:33Z to 2026-12-06T01:57:45Z). Rows removed before scoring because the contract or its event is in the training data: 0 (of which 0 are training contracts).

| Venue | Contracts | Events | Snapshots | YES rate |
|---|---:|---:|---:|---:|
| kalshi | 9,499 | 2,821 | 24,286 | 0.326 |
| polymarket | 5,735 | 1,767 | 14,730 | 0.211 |

| Batch | Contracts | Events | Snapshots | Resolved |
|---|---:|---:|---:|---|
| 2026-11-13_2026-12-06 | 17,767 | 5,313 | 49,083 | 2026-03-06 to 2026-12-06 |

## Scores after the freeze

| Method | Brier | ECE (10 bins) | Brier vs market | 95% CI | Cross-validation |
|---|---:|---:|---:|---|---:|
| Market price | 0.11850 | 0.0427 | — | — | — |
| Market price + isotonic (price-only recalibration) | 0.11572 | 0.0185 | +2.3% | [+1.2%, +3.4%] | +3.8% |
| Wang (paper), λ per venue | 0.11519 | 0.0222 | +2.8% | [+2.1%, +3.4%] | +2.2% |
| Wang (paper), hierarchical λ | 0.11564 | 0.0215 | +2.4% | [+1.4%, +3.4%] | +3.0% |
| Penalized logistic | 0.11524 | 0.0185 | +2.8% | [+1.6%, +3.8%] | +3.4% |
| Spline GAM (penalized logistic on spline bases) | 0.11392 | 0.0185 | +3.9% | [+2.8%, +4.9%] | +3.8% |
| Random forest | 0.11235 | 0.0223 | +5.2% | [+3.9%, +6.5%] | +5.3% |
| LightGBM | 0.11162 | 0.0158 | +5.8% | [+4.7%, +7.0%] | +5.5% |
| LightGBM, monotone in price | 0.11237 | 0.0188 | +5.2% | [+4.0%, +6.3%] | +5.4% |
| XGBoost | 0.11253 | 0.0200 | +5.0% | [+3.9%, +6.2%] | +5.4% |
| CatBoost | 0.11226 | 0.0157 | +5.3% | [+4.0%, +6.5%] | +5.2% |
| MLP | 0.11319 | 0.0171 | +4.5% | [+3.2%, +5.7%] | +4.6% |
| Ensemble: mean of the eight learners | 0.11220 | 0.0195 | +5.3% | [+4.2%, +6.4%] | +5.4% |
| Ensemble: logistic stack of the eight learners | 0.11154 | 0.0141 | +5.9% | [+4.7%, +7.0%] | +5.5% |
| **Served bundle (LightGBM)** | 0.11162 | 0.0158 | **+5.8%** | [+4.7%, +7.0%] | +5.5% |

Positive percentages are reductions relative to the market price; the last column is the same method in the cross-validation. The served model's Brier score is 3.5% lower than the price-only recalibration's, and its expected calibration error is 63.0% lower than the market price's.
Refitted with the same procedure on the same file, the LightGBM learner reproduces the served bundle exactly.

All 49,083 snapshots of the new contracts, including those taken before the freeze (5,313 events): served model +6.2% [+5.0%, +7.3%] on Brier.

## Where the served model gains (after the freeze)

### Venue

| Slice | Snapshots | Events | Market Brier | Model Brier | Brier vs market | 95% CI | Cross-validation |
|---|---:|---:|---:|---:|---:|---|---:|
| kalshi | 24,286 | 2,821 | 0.11576 | 0.11269 | +2.7% | [+1.3%, +3.9%] | +4.4% |
| polymarket | 14,730 | 1,767 | 0.12301 | 0.10987 | +10.7% | [+8.5%, +12.8%] | +6.7% |

### Quote quality at prediction time

| Slice | Snapshots | Events | Market Brier | Model Brier | Brier vs market | 95% CI | Cross-validation |
|---|---:|---:|---:|---:|---:|---|---:|
| kalshi: spread <= 5c | 13,267 | 2,141 | 0.07281 | 0.07315 | -0.5% | [-0.9%, +0.1%] | -0.4% |
| kalshi: spread 5-20c | 5,048 | 1,402 | 0.12376 | 0.12462 | -0.7% | [-1.6%, +0.3%] | -0.1% |
| kalshi: spread > 20c | 5,971 | 1,075 | 0.20443 | 0.19043 | +6.8% | [+4.1%, +9.6%] | +11.7% |
| polymarket: price moved in last 24h | 12,926 | 1,672 | 0.11759 | 0.10872 | +7.5% | [+5.8%, +9.5%] | +6.1% |
| polymarket: no move in last 24h | 1,804 | 688 | 0.16190 | 0.11810 | +27.1% | [+21.7%, +33.0%] | +9.5% |

### Category

| Slice | Snapshots | Events | Market Brier | Model Brier | Brier vs market | 95% CI | Cross-validation |
|---|---:|---:|---:|---:|---:|---|---:|
| crypto | 1,896 | 232 | 0.06882 | 0.06268 | +8.9% | [-5.5%, +21.9%] | +16.8% |
| culture | 1,614 | 225 | 0.08579 | 0.07799 | +9.1% | [+0.6%, +17.5%] | +15.8% |
| economics | 4,139 | 469 | 0.05989 | 0.05491 | +8.3% | [+5.1%, +11.9%] | +6.0% |
| finance | 8,880 | 1,001 | 0.13090 | 0.12767 | +2.5% | [+0.2%, +4.6%] | +1.3% |
| politics | 1,605 | 274 | 0.09138 | 0.09198 | -0.6% | [-3.5%, +2.3%] | +1.9% |
| science_tech | 797 | 105 | 0.11310 | 0.09633 | +14.8% | [+5.2%, +24.9%] | +2.7% |
| sports | 13,435 | 1,652 | 0.16944 | 0.15827 | +6.6% | [+5.0%, +8.3%] | +4.8% |
| weather | 6,650 | 630 | 0.06480 | 0.05995 | +7.5% | [+4.6%, +10.8%] | +5.9% |

### Batch (contracts collected together)

| Slice | Snapshots | Events | Market Brier | Model Brier | Brier vs market | 95% CI | Cross-validation |
|---|---:|---:|---:|---:|---:|---|---:|
| 2026-11-13_2026-12-06 | 39,016 | 4,588 | 0.11850 | 0.11162 | +5.8% | [+4.6%, +6.9%] | — |

### Week after the freeze (by prediction time)

| Slice | Snapshots | Events | Market Brier | Model Brier | Brier vs market | 95% CI | Cross-validation |
|---|---:|---:|---:|---:|---:|---|---:|
| 1 | 12,664 | 2,060 | 0.11751 | 0.10849 | +7.7% | [+6.0%, +9.5%] | — |
| 2 | 11,263 | 1,854 | 0.11281 | 0.10555 | +6.4% | [+4.2%, +8.7%] | — |
| 3 | 11,081 | 1,498 | 0.12687 | 0.12311 | +3.0% | [+1.2%, +5.1%] | — |
| 4 | 4,008 | 522 | 0.11445 | 0.10685 | +6.6% | [+3.8%, +9.6%] | — |

## Reliability after the freeze (10 bins)

| Bin | Market: mean price | Outcome rate | n | Model: mean prediction | Outcome rate | n |
|---|---:|---:|---:|---:|---:|---:|
| 0.0–0.1 | 0.028 | 0.015 | 13,174 | 0.023 | 0.018 | 14,677 |
| 0.1–0.2 | 0.143 | 0.095 | 3,679 | 0.162 | 0.138 | 5,597 |
| 0.2–0.3 | 0.246 | 0.185 | 3,705 | 0.250 | 0.259 | 5,767 |
| 0.3–0.4 | 0.345 | 0.242 | 2,887 | 0.335 | 0.401 | 2,808 |
| 0.4–0.5 | 0.475 | 0.371 | 6,684 | 0.463 | 0.503 | 2,530 |
| 0.5–0.6 | 0.527 | 0.506 | 2,676 | 0.550 | 0.556 | 1,284 |
| 0.6–0.7 | 0.645 | 0.634 | 1,132 | 0.657 | 0.642 | 1,320 |
| 0.7–0.8 | 0.746 | 0.730 | 1,069 | 0.760 | 0.738 | 942 |
| 0.8–0.9 | 0.851 | 0.847 | 1,044 | 0.860 | 0.840 | 1,064 |
| 0.9–1.0 | 0.966 | 0.972 | 2,966 | 0.974 | 0.975 | 3,027 |

## Limits

- A few weeks of contracts give wider intervals than the cross-validation, and slices with few events are noisy.
- The mix differs from the cross-validation: the freeze cut keeps late snapshots of long-lived contracts and every snapshot of short-lived ones, so compare slices, not only the pooled number.
- Features come from the historical collection pipeline, as in training; this does not test the live feature path of the MCP tool.
- Contracts still unresolved when a batch was collected are not in it.
