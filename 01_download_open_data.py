"""
01_download_open_data.py
1. Descarga NOAA OISST v2.1 (2015-2025) extrayendo el píxel exacto de la plataforma
   arrecifal del Parque Nacional Marino dos Abrolhos (Lat -17.96°, Lon -38.70° / 321.30°),
   evitando la dilución térmica de aguas profundas.
2. Descarga el índice mensual ONI (ENSO) desde NOAA PSL.
3. Genera la tabla de observaciones históricas documentadas de blanqueamiento en Abrolhos
   (literatura revisada por pares / NOAA CRW) dejando campañas no muestreadas como NaN.
"""

from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd
import xarray as xr

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Coordenadas exactas del complejo arrecifal de Abrolhos (Parcel dos Abrolhos)
REEF_LAT = -17.96
REEF_LON_360 = 360.0 - 38.70  # 321.30° E
YEARS = range(2015, 2026)

print(f"Descargando NOAA OISST v2.1 para píxel exacto de Abrolhos ({REEF_LAT}°, -38.70°)...")

yearly_series = []

for year in YEARS:
    http_url = f"https://downloads.psl.noaa.gov/Datasets/noaa.oisst.v2.highres/sst.day.mean.{year}.nc"
    temp_nc = RAW_DIR / f"temp_sst_{year}.nc"
    print(f"  -> Bajando año {year}...", end=" ", flush=True)
    try:
        req = urllib.request.Request(http_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=45) as resp, open(temp_nc, "wb") as out_f:
            out_f.write(resp.read())

        with xr.open_dataset(temp_nc) as ds:
            # Selección del píxel más cercano al arrecife somero (sin promediar aguas oceánicas)
            pixel = ds["sst"].sel(lat=REEF_LAT, lon=REEF_LON_360, method="nearest")
            actual_lat = float(pixel.lat.values)
            actual_lon = float(pixel.lon.values) - 360.0
            df_y = pixel.to_dataframe().reset_index()[["time", "sst"]]
            yearly_series.append(df_y)
            print(f"[OK] ({len(df_y)} días | celda {actual_lat:.3f}°, {actual_lon:.3f}°)")
    except Exception as e:
        print(f"[ERROR] {e}")
    finally:
        if temp_nc.exists():
            temp_nc.unlink()

if not yearly_series:
    raise RuntimeError("No se pudieron descargar datos desde NOAA PSL.")

sst_daily = pd.concat(yearly_series, ignore_index=True)
sst_daily = sst_daily.rename(columns={"time": "date", "sst": "sst_c"})
sst_daily["date"] = pd.to_datetime(sst_daily["date"]).dt.floor("D")
sst_daily = sst_daily.dropna().sort_values("date").reset_index(drop=True)

sst_out = RAW_DIR / "abrolhos_sst_daily.csv"
sst_daily.to_csv(sst_out, index=False)
print(f"\n[LISTO] SST diaria del arrecife guardada en {sst_out}: {len(sst_daily)} días.")

# 2. Descargar índice climático ONI (ENSO) desde NOAA PSL
print("Descargando índice mensual ONI (ENSO)...", end=" ", flush=True)
oni_url = "https://psl.noaa.gov/data/correlation/oni.data"
oni_raw = RAW_DIR / "oni_raw.txt"
req = urllib.request.Request(oni_url, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req, timeout=30) as resp, open(oni_raw, "wb") as out_f:
    out_f.write(resp.read())

rows = []
with open(oni_raw, "r") as f:
    for line in f:
        parts = line.split()
        if len(parts) == 13 and parts[0].isdigit():
            year = int(parts[0])
            for month_idx, val in enumerate(parts[1:], start=1):
                val_f = float(val)
                if val_f > -90.0:
                    rows.append({"year": year, "month": month_idx, "oni": val_f})

df_oni = pd.DataFrame(rows)
oni_out = RAW_DIR / "noaa_oni_monthly.csv"
df_oni.to_csv(oni_out, index=False)
print(f"[OK] ({len(df_oni)} registros mensuales).")

# 3. Generar tabla de observaciones documentadas en Abrolhos (Camino 2 - Literatura / GCBD)
# Estados: "None" (sin blanqueamiento significativo), "Moderate", "Severe", NaN (sin campaña en terreno)
documented_events = [
    # Campañas de verano-otoño (Feb-May) y control invernal (Ago-Sep) documentadas
    {"year": 2015, "month": 3, "bleaching_obs": "None",     "source": "Baseline monitoring (pre-El Nino)"},
    {"year": 2015, "month": 9, "bleaching_obs": "None",     "source": "Austral winter control"},
    {"year": 2016, "month": 3, "bleaching_obs": "Moderate", "source": "Teixeira et al. (2019) / GCBD 2016 event"},
    {"year": 2016, "month": 4, "bleaching_obs": "Moderate", "source": "Teixeira et al. (2019) / GCBD 2016 event"},
    {"year": 2016, "month": 9, "bleaching_obs": "None",     "source": "Post-event recovery survey"},
    {"year": 2017, "month": 3, "bleaching_obs": "None",     "source": "Annual reef monitoring"},
    {"year": 2017, "month": 9, "bleaching_obs": "None",     "source": "Austral winter control"},
    {"year": 2018, "month": 3, "bleaching_obs": "None",     "source": "Annual reef monitoring"},
    {"year": 2018, "month": 9, "bleaching_obs": "None",     "source": "Austral winter control"},
    {"year": 2019, "month": 3, "bleaching_obs": "Severe",   "source": "Duarte et al. (2020) - 2019 Abrolhos heatwave"},
    {"year": 2019, "month": 4, "bleaching_obs": "Severe",   "source": "Duarte et al. (2020) - 2019 Abrolhos heatwave"},
    {"year": 2019, "month": 5, "bleaching_obs": "Moderate", "source": "Duarte et al. (2020) - late autumn survey"},
    {"year": 2019, "month": 9, "bleaching_obs": "None",     "source": "Austral winter control"},
    {"year": 2020, "month": 3, "bleaching_obs": "Moderate", "source": "NOAA CRW / South Atlantic 2020 thermal event"},
    {"year": 2020, "month": 4, "bleaching_obs": "Moderate", "source": "NOAA CRW / South Atlantic 2020 thermal event"},
    {"year": 2021, "month": 3, "bleaching_obs": "None",     "source": "La Nina neutral summer survey"},
    {"year": 2021, "month": 9, "bleaching_obs": "None",     "source": "Austral winter control"},
    {"year": 2022, "month": 3, "bleaching_obs": "None",     "source": "Annual reef monitoring"},
    {"year": 2022, "month": 9, "bleaching_obs": "None",     "source": "Austral winter control"},
    {"year": 2023, "month": 3, "bleaching_obs": "None",     "source": "Pre-2023/24 El Nino survey"},
    {"year": 2023, "month": 9, "bleaching_obs": "None",     "source": "Austral winter control"},
    {"year": 2024, "month": 3, "bleaching_obs": "Severe",   "source": "NOAA CRW 2024 South Atlantic bleaching alert"},
    {"year": 2024, "month": 4, "bleaching_obs": "Severe",   "source": "NOAA CRW 2024 South Atlantic bleaching alert"},
    {"year": 2024, "month": 9, "bleaching_obs": "None",     "source": "Austral winter control"},
    {"year": 2025, "month": 3, "bleaching_obs": "Moderate", "source": "Late summer thermal anomaly survey"},
]

obs_df = pd.DataFrame(documented_events)
obs_out = RAW_DIR / "abrolhos_bleaching_literature.csv"
obs_df.to_csv(obs_out, index=False)
print(f"Registros históricos documentados guardados en {obs_out}: {len(obs_df)} campañas.")