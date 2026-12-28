# Research review (December 2026)

1. **Dingdong Inc., FreshRetailNet-LT (Feb 2026).**
   [Dataset card](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT).
   Explicit hourly stock flags allow a controlled recovery experiment. The
   historical data span 2023–2025; the data release is 2026. Sales are
   normalized, not literal physical quantities.

2. **A Reproducible, Leakage-Free Pipeline for Censored Demand Forecasting and
   Inventory Optimization on FreshRetailNet-50K** (2026).
   [Paper](https://www.mdpi.com/2411-5134/11/5/89).
   Compares recovery, gradient-boosted forecasting and inventory policies under
   chronological validation. Recovery is not guaranteed to dominate on point
   accuracy; decision performance and signed bias also matter. StockSense adopts
   an independent simple prior estimator, chronological features, comparisons
   and store-cluster inference, not the paper's implementation or results.

3. **Stockout-Aware Segmentation and Model Routing for Daily Store-SKU Demand
   Forecasting** (2026). [IEEE abstract](https://ieeexplore.ieee.org/abstract/document/11492883).
   Describes stock availability masks and rolling-origin evaluation across
   heterogeneous product series. StockSense reports cohort diagnostics rather
   than building a complex routing system for a small portfolio project.

4. **Ye et al., A Deep Learning Framework for Quantile Demand Forecasting in
   E-commerce with Doubly Censored Data** (Oct 2026, preprint).
   [arXiv](https://arxiv.org/abs/2610.40138).
   Treats stockout and promotion distortions jointly when estimating quantiles.
   Motivates a quantile decision baseline; StockSense does not implement the
   authors' censoring loss and forecasts demand conditional on planned promo,
   not a hypothetical non-promoted demand target.

5. **Lei & Wagner, Data-driven distributionally robust newsvendor models with
   censored demand** (Nov 2026, European Journal of Operational Research).
   [DOI](https://doi.org/10.1016/j.ejor.2026.05.001).
   Shows why uncertainty about censored demand matters for ordering decisions.
   Motivates asymmetric loss and a future robust policy; the implemented
   single-period quantile rule is deliberately simpler than their DRO model.

6. **Merlec et al., TR-MQLR: Transfer-Regularized Probabilistic Supply Chain
   Demand Forecasting Model for Launch-Phase Retail Products under Data
   Scarcity** (2026). [DOI](https://doi.org/10.1016/j.procs.2026.08.461).
   Uses information from related products for short-history cases and calibrates
   uncertainty. Motivates historical category fallback and a future grouped
   cold-start stress test, not a claim of transfer-learning implementation.

7. **Amazon, Chronos-3** (released Dec 6, 2026).
   [Model card](https://huggingface.co/amazon/chronos-3-base).
   A modern zero-shot multivariate/covariate-aware forecasting model with
   direct quantile and aggregate forecasts. A sensible later challenger,
   especially for cold start; compare with conventional baselines using the
   same forecasting origins. Check pretraining overlap. It is not part of
   the measured local experiment.

## Research question and hypotheses

Does stockout-aware historical-prior recovery improve demand estimates in a
controlled artificial-censoring experiment, reduce next-day median forecast
bias on in-stock days, and improve cost-sensitive replenishment? These are
separate hypotheses; results that contradict them should remain in the report.
A point model with lower MAE need not be the best stocking policy.

## December 2026 follow-up: controlled ablation and decision baseline

8. **Zhang, Chang, Chang et al., Training-label selection shapes the value of
   stockout history in probabilistic retail sales forecasting** (Scientific
   Reports, accepted article published December 2, 2026).
   [DOI](https://doi.org/10.1038/s41598-026-81756-8).
   Uses a crossed design contrasting stockout-history inputs and label
   eligibility on the earlier FreshRetailNet-50K. StockSense adapts
   the experimental *logic* using histogram gradient boosting on FreshRetailNet-LT:
   all recorded versus stockout-free training labels × availability history
   absent versus present. The model, target, horizon and data differ from the original study.
   The observed interaction is small and inconclusive; this is not a
   replication claim or the paper's probabilistic score.

9. **Mora et al., From Prediction to Prescription in Inventory Analytics
   with Demand-Aware Forecasting and Policy Backtesting** (Analytics,
   December 7, 2026). [DOI](https://doi.org/10.3390/analytics5040060).
   Separates prediction performance from inventory policy outcomes and
   examines operating constraints and service sensitivities. Motivates
   a matched raw/recovered Q80 comparison and cost sensitivity under
   fixed order quantities. Their medical inventory case is a different domain.

10. **Capacity-censored demand forecasting for inventory decisions**
    (International Journal of Production Economics, ScienceDirect).
    [Publisher abstract](https://www.sciencedirect.com/science/article/pii/S0925527326004020).
    Evaluates capacity-informed forecast correction on FreshRetailNet-LT under
    controlled capacity policies. Its emphasis on identifiable distribution
    support cautions against extrapolating demand tails. StockSense does not
    implement P-SCOPE: hourly flags alone do not reveal stocking capacities,
    and the controlled experiment masks hourly sales rather than simulating
    their four capacity policies.

## Research-to-experiment map

| Hypothesis | Motivation | Implemented comparison |
|---|---|---|
| H1 | Azar; capacity-censoring study | Historical prior vs masked recorded sales |
| H2 | Azar; Zhang et al. | Recovered vs raw median MAE |
| H3 | Lei & Wagner; Mora et al. | Recovered vs raw median newsvendor cost |
| H4 | Ye et al.; Mora et al. | Recovered Q80 vs raw Q80 cost |
| H5 | Zhang et al. (Dec 2) | 2×2 label-selection/history interaction |

See the computed [hypotheses report](../reports/hypotheses.md) for design,
effect sizes and interval-based decisions. These were formalized after the
initial holdout inspection, so the extension is exploratory, not preregistered.
