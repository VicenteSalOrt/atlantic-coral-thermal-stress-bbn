"""
02_compute_dhw_abrolhos.py
Calcula métricas oceanográficas estándar de NOAA Coral Reef Watch (MMM, HotSpots, DHW)
a partir de la serie satelital real NOAA OISST v2.1 del píxel de Abrolhos (-17.875°, -38.625°),
cruza con el índice mensual ONI (ENSO) y genera la figura diagnóstica de estrés térmico.
100% datos reales medidos por satélite (sin variables sintéticas).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")
FIG_DIR = Path("figures")
PROC_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 1. Cargar series reales descargadas en el Script 01
sst_df = pd.read_csv(RAW_DIR / "abrolhos_sst_daily.csv", parse_dates=["date"])
oni_df = pd.read_csv(RAW_DIR / "noaa_oni_monthly.csv")

sst_df = sst_df.sort_values("date").reset_index(drop=True)
sst_df["year"] = sst_df["date"].dt.year
sst_df["month"] = sst_df["date"].dt.month

# 2. Climatología mensual y Maximum Monthly Mean (MMM) del arrecife
monthly_clim = sst_df.groupby("month")["sst_c"].mean()
mmm = monthly_clim.max()
warmest_month = int(monthly_clim.idxmax())
print(f"Climatología Abrolhos (-17.875°, -38.625°): MMM = {mmm:.2f} °C (Mes más cálido: {warmest_month})")

# 3. HotSpot (HS) y Degree Heating Weeks (DHW oficial NOAA Coral Reef Watch)
sst_df["clim_sst"] = sst_df["month"].map(monthly_clim)
sst_df["ssta"] = sst_df["sst_c"] - sst_df["clim_sst"]
sst_df["hotspot"] = np.maximum(0.0, sst_df["sst_c"] - mmm)

# NOAA CRW acumula HotSpots >= 1.0 °C en ventana móvil de 84 días (12 semanas)
hs_stress = np.where(sst_df["hotspot"] >= 1.0, sst_df["hotspot"], 0.0)
sst_df["dhw"] = pd.Series(hs_stress).rolling(window=84, min_periods=1).sum() / 7.0

daily_out = PROC_DIR / "abrolhos_dhw_daily.csv"
sst_df.to_csv(daily_out, index=False)
print(f"Serie diaria guardada en {daily_out} | DHW máximo (2015-2025): {sst_df['dhw'].max():.2f} °C-semanas")

# 4. Resumen mensual pareado con índice ONI (ENSO)
monthly_df = (
    sst_df.groupby(["year", "month"], as_index=False)
    .agg(
        sst_mean=("sst_c", "mean"),
        sst_max=("sst_c", "max"),
        ssta_max=("ssta", "max"),
        dhw_max=("dhw", "max"),
    )
    .merge(oni_df, on=["year", "month"], how="left")
)
monthly_out = PROC_DIR / "abrolhos_oceanographic_monthly.csv"
monthly_df.to_csv(monthly_out, index=False)
print(f"Resumen oceanográfico mensual guardado en {monthly_out} ({len(monthly_df)} meses).")

# 5. Gráfico diagnóstico actualizado con el píxel exacto de Abrolhos
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, dpi=150)

ax1.plot(sst_df["date"], sst_df["sst_c"], color="#1f77b4", lw=0.8, label="SST Diaria (NOAA OISST v2.1)")
ax1.axhline(mmm, color="#d62728", ls="--", lw=1.2, label=f"MMM Climatológico ({mmm:.2f} °C)")
ax1.axhline(mmm + 1.0, color="#ff7f0e", ls=":", lw=1.2, label=f"Umbral HotSpot ({mmm + 1.0:.2f} °C)")
ax1.set_ylabel("Temperatura (°C)")
ax1.set_title("Parcel dos Abrolhos (-17.875° S, -38.625° W) — Dinámica Térmica Satelital (2015–2025)", fontweight="bold")
ax1.legend(loc="upper right", fontsize=8.5)
ax1.grid(alpha=0.25)

ax2.fill_between(sst_df["date"], 0, sst_df["dhw"], color="#ff7f0e", alpha=0.55, label="Degree Heating Weeks (DHW)")
ax2.plot(sst_df["date"], sst_df["dhw"], color="#d62728", lw=0.9)
ax2.axhline(1.0, color="#e69f00", ls=":", lw=1.1, label="Bleaching Watch / Estrés Moderado (1 °C-sem)")
ax2.axhline(4.0, color="#b22222", ls="--", lw=1.1, label="Alerta Nivel 1: Blanqueamiento Probable (4 °C-sem)")
ax2.set_ylabel("DHW (°C-semanas)")
ax2.set_xlabel("Fecha")
ax2.legend(loc="upper right", fontsize=8.5)
ax2.grid(alpha=0.25)

plt.tight_layout()
fig_out = FIG_DIR / "abrolhos_sst_dhw_timeseries.png"
plt.savefig(fig_out)
print(f"Figura actualizada guardada en {fig_out}")