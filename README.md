# Multi-mission ML correction of NRLMSIS thermospheric density

A data-driven model that improves **thermospheric mass-density specification** over the
standard empirical model **NRLMSIS 2.x**, trained across four satellite missions and
validated strictly out-of-sample, including the **May-2024 Gannon superstorm**.

> **Scope (read this first, it is the honest framing):** this is **density specification** —
> the estimate of density *given observed solar-wind drivers* (a nowcast / data-assimilation
> quantity, what operational systems like HASDM produce). It is **not** a 3-day forecast.
> A 3-day forecast version was also built; it is *competent* (beats NRLMSIS-persistence by
> ~10-15% overall) but **not** state-of-the-art, because 3-day storm density is fundamentally
> limited by the unpredictability of the solar wind (IMF Bz is forecastable only ~hours ahead).
> The result that is genuinely strong is the **specification** number below.

## Why it matters
Thermospheric density sets satellite **drag → orbital decay → collision-avoidance and
reentry-prediction error**. This is Starlink's largest operational pain (hundreds of
thousands of avoidance maneuvers per year). NRLMSIS is the field-standard empirical model and
has known structured biases, especially during geomagnetic storms.

## Headline result (strict out-of-sample: train ≤2021 all missions → test Swarm-A 2022-2024)
| Regime | Density-error reduction vs NRLMSIS |
|---|---|
| Overall | **+19.9 %** |
| Geomagnetic storm (Dst ≤ −50 nT) | **+27.3 %** |
| Strong storm (Dst ≤ −100 nT) | **+37.1 %** |
| Independent test storms improved | **5 / 5** |

(skill = 1 − RMSE_model / RMSE_NRLMSIS, on log₁₀ orbit-mean density; n = 104,497 test orbits)

![per-storm](figures/fig2_perstorm.png)

## A small physics finding
The storm-time gain comes from solar-wind drivers the **ap** index omits. Adding the
**solar-wind–magnetosphere coupling** (merging electric field / Newell dΦ/dt) as a
**leaky-integrator over several response timescales** shows that the thermospheric storm
density response integrates the coupling over **~12–24 h** — those accumulators are the
dominant learned drivers and add a further gain on the strongest storms.

![timescale](figures/fig3_timescale.png)

## Honest limitations
- **Specification, not forecast** (see scope above).
- **Overshoots the sharpest, unprecedented peaks.** On the single Gannon peak day the model
  *over*-predicts (the coupling features over-extrapolate at never-before-seen forcing), even
  though it improves the broader storm episode and corrects NRLMSIS's quiet-time bias. Shown
  honestly below.
- Not state-of-the-art on the official MIT-ARCLab STORM-AI *forecast* benchmark; that metric
  rewards a different (propagation-based, closed) baseline this repo does not reproduce.
- Self-computed validation on equivalent public data, not an official leaderboard submission.

![gannon](figures/fig1_gannon.png)

## Data & method
- **Density:** TU Delft accelerometer/POD densities — CHAMP, GRACE-A, GRACE-FO, Swarm-A
  (2000-2024), `thermosphere.tudelft.nl` (CC-BY-4.0).
- **Drivers:** OMNI hourly solar wind / geomagnetic indices via `hapiclient` (CDAWeb).
- **Baseline:** NRLMSIS 2.1 via `pymsis`.
- **Model:** LightGBM + HistGradientBoosting ensemble predicting the **log-ratio**
  log₁₀(ρ_obs/ρ_NRLMSIS), with geometry, F10.7/ap, storm drivers, and the coupling
  accumulators. Strict temporal **and** cross-mission hold-out.
- **Methodology note:** during development two of my own early conclusions were caught and
  discarded by strict out-of-sample tests — an interleaved-split leakage that inflated skill,
  and an apparent storm-forecast gain that collapsed under causal evaluation.

## Reproduce
```bash
pip install -r requirements.txt
python src/storm_data.py       # download/cache densities + drivers + NRLMSIS baseline
python src/storm_figures.py    # train, print metrics, write figures/
```

Built solo, fast, from zero prior aerospace/space-weather background, by orchestrating AI.

*Ali Kemal Yavaş — 2026. Code CC-BY-4.0; TU Delft data CC-BY-4.0.*
