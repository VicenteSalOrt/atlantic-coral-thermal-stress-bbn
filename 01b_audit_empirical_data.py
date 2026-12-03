"""
01b_audit_empirical_data.py
1. Verifica el cálculo de MMM y DHW real sobre el píxel exacto del arrecife de Abrolhos (-17.875°, -38.625°).
2. Audita las columnas y los transectos empíricos reales de Brasil / Atlántico Sur en Bleaching_dataset.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd

raw_dir = Path("data/raw")

# --- PARTE A: Verificar señal física en el píxel exacto de Abrolhos ---
sst_df = pd.read_csv(raw_dir / "abrolhos_sst_daily.csv", parse_dates=["date"]).sort_values("date")
sst_df["month"] = sst_df["date"].dt.month
sst_df["year"] = sst_df["date"].dt.year

mmm = sst_df.groupby("month")["sst_c"].mean().max()
sst_df["hotspot"] = np.maximum(0.0, sst_df["sst_c"] - mmm)
hs_stress = np.where(sst_df["hotspot"] >= 1.0, sst_df["hotspot"], 0.0)
sst_df["dhw"] = pd.Series(hs_stress).rolling(window=84, min_periods=1).sum() / 7.0

print("=== 1. AUDITORÍA FÍSICA DEL PÍXEL DE ABROLHOS (-17.875°, -38.625°) ===")
print(f"MMM climatológico exacto: {mmm:.2f} °C")
print(f"DHW máximo registrado (2015-2025): {sst_df['dhw'].max():.2f} °C-semanas")
print("Picos máximos anuales de DHW (°C-semanas):")
print(sst_df.groupby("year")["dhw"].max().round(2).to_dict())

# --- PARTE B: Auditar Bleaching_dataset.csv (van Woesik 2023) ---
gcbd_path = raw_dir / "Bleaching_dataset.csv"
if not gcbd_path.exists():
    # Buscar en la raíz del proyecto por si se descargó ahí
    alt_path = Path("Bleaching_dataset.csv")
    if alt_path.exists():
        gcbd_path = alt_path
    else:
        raise FileNotFoundError("Mueve Bleaching_dataset.csv a la carpeta data/raw/ y vuelve a ejecutar.")

df = pd.read_csv(gcbd_path, low_memory=False)
print(f"\n=== 2. AUDITORÍA EMPÍRICA DE {gcbd_path.name} ===")
print(f"Total transectos globales: {len(df)}")
print(f"Columnas disponibles:\n{list(df.columns)}\n")

# Detectar columnas de coordenadas o país
lat_col = next((c for c in df.columns if "lat" in c.lower()), None)
lon_col = next((c for c in df.columns if "lon" in c.lower()), None)
country_col = next((c for c in df.columns if "country" in c.lower() or "ecoregion" in c.lower() or "ocean" in c.lower()), None)

if country_col:
    br_country = df[df[country_col].astype(str).str.contains("Brazil|Atlantic", case=False, na=False)]
    print(f"Registros filtrados por '{country_col}' (Brazil/Atlantic): {len(br_country)}")

if lat_col and lon_col:
    sw_atlantic = df[
        (df[lat_col] >= -25.0) & (df[lat_col] <= 0.0) &
        (df[lon_col] >= -50.0) & (df[lon_col] <= -30.0)
    ].copy()
    print(f"Transectos reales en Atlántico Sur Occidental (-25° a 0° Lat, -50° a -30° Lon): {len(sw_atlantic)}")
    print("\nPorcentaje real de datos faltantes (NaN) por columna en esta región:")
    print((sw_atlantic.isna().mean() * 100).round(1))