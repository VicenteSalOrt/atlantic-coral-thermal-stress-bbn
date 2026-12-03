# Probabilistic Modeling of Coral Thermal Stress & Bleaching Resilience in the Southwestern Atlantic (Abrolhos Bank)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![pgmpy](https://img.shields.io/badge/Bayesian_Networks-pgmpy-0D47A1.svg)](https://pgmpy.org/)
[![Data Source](https://img.shields.io/badge/Data-NOAA_OISST_v2.1_%7C_GCBD-teal.svg)](https://psl.noaa.gov/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end, reproducible **Bayesian Belief Network (BBN)** and satellite oceanography pipeline evaluating thermal stress accumulation (**Degree Heating Weeks — DHW**) and coral bleaching probability across **Southwestern Atlantic reefs (Brazil)**, with an operational case study on the **Abrolhos Bank** (`-17.875° S, -38.625° W`).

Unlike black-box classifiers trained on synthetic labels, this repository strictly uses **100% empirical field surveys** ($N = 166$ Southwestern Atlantic transects from van Woesik & Kratochwill, 2023) and **daily satellite SST observations** (NOAA OISST v2.1, 2015–2025). Partial field observations (`10.8%` missing depth records) are handled natively via **Expectation-Maximization (EM)** parameter learning.

---

## 1. Oceanographic Signal at Parcel dos Abrolhos (2015–2025)

Spatial averaging over broad offshore boxes dilutes shallow reef thermal peaks with deep continental-slope waters. Extracting the exact reef-platform pixel (`-17.875° S, -38.625° W`) recovers the true thermal climatology and marine heatwave (MHW) history of Abrolhos:

* **Maximum Monthly Mean (`MMM`):** `27.74 °C` (austral late summer peak in April).
* **HotSpot Threshold (`MMM + 1.0 °C`):** `28.74 °C`.
* **2019 South Atlantic Marine Heatwave:** Accumulated **`1.55 °C-weeks` DHW** between March and May 2019, crossing the NOAA *Bleaching Watch* threshold (`1.0 °C-weeks`) and aligning with documented mass bleaching episodes across Abrolhos and Rocas Atoll (Duarte et al., 2020; Gaspar et al., 2021).

![Abrolhos SST and DHW Time Series](figures/abrolhos_sst_dhw_timeseries.png)

---

## 2. Causal Bayesian Network & Empirical Validation

### Directed Acyclic Graph (DAG) Architecture
To capture the physical attenuation of light by coastal turbidity alongside acute thermal variability, the model encodes the following causal dependencies:

```text
   [DEPTH] ──────► [TURB]
      │               │
      ▼               ▼
  [BLEACH] ◄────── [DHW]
      ▲
      │
 [THERM_VAR]