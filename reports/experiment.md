# Experiment report

Run: December 28, 2026. Data and package metadata: metrics.json.

- 64,116 observations, 400 series; 49.35% stockout-day share.
- Official holdout: July 14–20, 2025. 2,800 forecasts, 1,411 in-stock evaluation rows.
- Two preceding validation weeks. Next-day predictions update history daily.

| Model | WAPE | MAE | Bias | Fill rate | Mean cost |
|---|---:|---:|---:|---:|---:|
| Seasonal naive | 32.60% | 0.635 | -5.60% | 80.90% | 1.750 |
| Raw median GBDT | 24.56% | 0.478 | -5.34% | 85.05% | 1.351 |
| Recovered median GBDT | 25.75% | 0.501 | +12.79% | 93.52% | 0.880 |
| Raw Q80 GBDT | 29.20% | 0.569 | +19.99% | 95.40% | 0.838 |
| Recovered Q80 GBDT | 41.82% | 0.814 | +38.46% | 98.32% | 0.912 |

Raw median is the strongest median model in holdout point accuracy. Recovered median gives a 34.9% lower cost than raw median at the specified 4:1 cost ratio; it does not beat raw Q80.
Raw Q80 is the validation-selected policy (row-weighted mean validation cost) and the lowest-cost candidate on the official holdout. Recovered Q80 achieves higher fill rate but 8.9% higher cost versus raw Q80.
Effective quantile coverage: raw Q80 75.55%, recovered Q80 90.36% versus nominal 80%. These are empirical one-sided coverage estimates, not calibrated intervals.

![Inventory cost by model](figures/inventory_cost.png)

See [hypotheses and confidence intervals](hypotheses.md) for all contrasts and negative results.

Limitations: normalized sales, controlled synthetic censoring, one-period cost proxy, no true stock capacities, lead times, actual business costs or live replenishment.
