# Hypothesis testing

Exploratory follow-up analysis, not a preregistered confirmatory study.
The initial held-out results were already inspected before formalizing these five contrasts.
The official holdout is July 14–20, 2025, using 1,411 in-stock records and 307 store clusters.

## Method

Each contrast is paired on the same row. The bootstrap resamples entire city/store clusters, retaining all SKU-day observations in each sampled store and weighting their loss differences by row count.
10,000 replicates use seed 42. Reported intervals are marginal 95% and Bonferroni-adjusted 99% percentile intervals (five contrasts, nominal familywise error rate 5%; exploratory approximate inference).
H1–H4 seek a negative contrast; H5 is two-sided. A directional hypothesis is supported when its adjusted interval is entirely negative, opposite when entirely positive, and inconclusive otherwise. For H5, an interval excluding zero supports an interaction.

| Hypothesis | Difference | 95% CI | 99% CI | Relative difference | Assessment |
|---|---:|---|---|---:|---|
| H1: Historical-prior recovery reduces masked reconstruction MAE | -0.3411 | [-0.3861, -0.2980] | [-0.3998, -0.2839] | -52.5% | supported |
| H2: Recovered median reduces next-day MAE versus raw median | +0.0231 | [-0.0027, +0.0484] | [-0.0114, +0.0553] | +4.8% | inconclusive |
| H3: Recovered median reduces asymmetric inventory cost versus raw median | -0.4714 | [-0.5607, -0.3889] | [-0.5923, -0.3653] | -34.9% | supported |
| H4: Recovered Q80 reduces inventory cost versus raw Q80 | +0.0748 | [+0.0327, +0.1139] | [+0.0208, +0.1256] | +8.9% | opposite |
| H5: Stockout history's MAE effect depends on training-label selection | +0.0026 | [-0.0057, +0.0109] | [-0.0089, +0.0133] | +0.5% | inconclusive |

H5's contrast is (clean_with − clean_without) − (all_with − all_without) in row-level absolute loss, normalized descriptively by all_without MAE.

## Factorial design (point forecasts)

| Training labels | Without availability history | With availability history |
|---|---:|---:|
| All recorded | 0.4894 | 0.4816 |
| In-stock only | 0.4467 | 0.4414 |

Both training-label policies show a modest descriptive improvement from availability history. The difference between effects is inconclusive.

![Paired hypothesis contrasts and uncertainty](figures/hypotheses.png)

## Sensitivity to mask severity

| Mask severity | n | Uncorrected MAE | Inverse availability MAE | Historical prior MAE |
|---|---:|---:|---:|---:|
| All stockout masks | 1411 | 0.649 | 0.560 | 0.308 |
| 1–4 hours | 426 | 0.160 | 0.255 | 0.215 |
| 5–8 hours | 566 | 0.528 | 0.450 | 0.315 |
| 9–16 hours | 419 | 1.310 | 1.020 | 0.393 |

Recovery can make mild stockouts worse: the 1–4 hour cohort is adverse. The strongest gain is concentrated in 9–16 hour masks.

## Cost sensitivity, holding order quantities fixed

| Shortage:excess | Raw median | Recovered median | Raw Q80 | Recovered Q80 |
|---|---:|---:|---:|---:|
| 1:1 | 0.478 | 0.501 | 0.569 | 0.814 |
| 2:1 | 0.769 | 0.628 | 0.658 | 0.847 |
| 4:1 | 1.351 | 0.880 | 0.838 | 0.912 |
| 8:1 | 2.515 | 1.385 | 1.196 | 1.043 |

The costs are simulated proxies in normalized units. A real decision needs on-hand inventory, lead times, costs, and operational constraints.

## Limitations

- Synthetic masks are a controlled reconstruction test, not truth for organic stockouts.
- The hypotheses were formalized after the initial holdout inspection, so inference is exploratory.
- Unobserved cross-store dependence and systematic censoring are not captured by store-cluster bootstrap.
- The factorial holds features fixed except stockout history and label selection; models predict observed sales, not latent demand.
- Cost sensitivity changes assumed costs, not the previously generated order quantities.
