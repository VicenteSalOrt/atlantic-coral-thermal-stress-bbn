"""
03_train_empirical_bbn.py
Entrena y valida una Red Bayesiana (DiscreteBayesianNetwork + EM) exclusivamente con los
166 transectos empíricos reales del Atlántico Sur Occidental (Bleaching_dataset.csv, van Woesik 2023),
preservando los NaN reales en Depth_m (10.8%) y Coral (11.4%).
Luego aplica el modelo entrenado al píxel satelital real de Abrolhos (NOAA OISST v2.1, 2015-2025).
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.calibration import calibration_curve
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import ExpectationMaximization
from pgmpy.inference import VariableElimination

warnings.filterwarnings("ignore", category=FutureWarning)

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")
FIG_DIR = Path("figures")
PROC_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 1. Cargar dataset empírico real y filtrar Atlántico Sur Occidental (Brasil)
gcbd_path = RAW_DIR / "Bleaching_dataset.csv"
if not gcbd_path.exists():
    gcbd_path = Path("Bleaching_dataset.csv")

df = pd.read_csv(gcbd_path, low_memory=False)
sw_atl = df[
    (df["Latitude_Degrees"] >= -25.0) & (df["Latitude_Degrees"] <= 0.0) &
    (df["Longitude_Degrees"] >= -50.0) & (df["Longitude_Degrees"] <= -30.0)
].copy().reset_index(drop=True)

print(f"Transectos empíricos cargados (Atlántico Sur Occidental): {len(sw_atl)}")
print(f"Rango temporal de muestreos reales: {int(sw_atl['Date_Year'].min())} - {int(sw_atl['Date_Year'].max())}")

# 2. Discretización objetiva basada en estándares ecológicos / cuantiles empíricos (preservando NaNs reales)
STATES = ["Low", "Moderate", "High"]

def discretize_tertiles(series: pd.Series) -> pd.Series:
    valid = series.dropna()
    q1, q2 = valid.quantile([0.333, 0.667])
    return pd.cut(series, bins=[-np.inf, q1, q2, np.inf], labels=STATES).astype("object")

bbn_df = pd.DataFrame()
bbn_df["YEAR"] = sw_atl["Date_Year"].astype(int)

# Estrés térmico acumulado (SSTA_DHW): 0 = Sin estrés, 0-2 = Moderado, >=2 = Alto
bbn_df["DHW"] = pd.cut(
    sw_atl["SSTA_DHW"], bins=[-np.inf, 0.01, 2.0, np.inf], labels=STATES
).astype("object")

# Variables ambientales reales (Turbidity completa; Depth_m y Coral con ~11% NaN reales)
bbn_df["TURB"] = discretize_tertiles(sw_atl["Turbidity"])
bbn_df["DEPTH"] = discretize_tertiles(sw_atl["Depth_m"])
bbn_df["CORAL"] = discretize_tertiles(sw_atl["Coral"])

# Target empírico real: porcentaje de blanqueamiento observado en el transecto (avg.bleach)
# 0% = None/Low, >0% a 10% = Moderate, >10% = High/Severe
bbn_df["BLEACH"] = pd.cut(
    sw_atl["avg.bleach"], bins=[-np.inf, 0.0, 10.0, np.inf], labels=STATES
).astype("object")

bbn_df.to_csv(PROC_DIR / "sw_atlantic_empirical_bbn.csv", index=False)

features = ["DHW", "TURB", "DEPTH", "CORAL", "BLEACH"]
print("\nDistribución empírica real de estados (con NaNs reales preservados):")
for col in features:
    counts = bbn_df[col].value_counts(dropna=True).reindex(STATES, fill_value=0).to_dict()
    nans = int(bbn_df[col].isna().sum())
    print(f"  {col:6s}: {counts} | NaNs reales: {nans}")

# 3. Arquitectura causal del Grafo Dirigido Acíclico (DAG)
dag_edges = [
    ("DEPTH", "TURB"),
    ("DHW", "BLEACH"),
    ("TURB", "BLEACH"),
    ("DEPTH", "BLEACH"),
    ("CORAL", "BLEACH"),
]
fixed_state_names = {col: STATES for col in features}

# 4. Validación cruzada estratificada (5-Fold Out-of-Fold) sobre datos 100% empíricos
data_model = bbn_df[features].copy()
y_binary = data_model["BLEACH"].isin(["Moderate", "High"]).astype(int).to_numpy()

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_probs = np.zeros(len(data_model))

for train_idx, test_idx in skf.split(data_model, y_binary):
    train_df = data_model.iloc[train_idx].reset_index(drop=True)
    test_df = data_model.iloc[test_idx].reset_index(drop=True)

    fold_model = DiscreteBayesianNetwork(dag_edges)
    em = ExpectationMaximization(fold_model, train_df, state_names=fixed_state_names)
    cpds = em.get_parameters(max_iter=150, atol=1e-4, show_progress=False)
    fold_model.add_cpds(*cpds)
    infer = VariableElimination(fold_model)

    for i, row in test_df.iterrows():
        evidence = {k: row[k] for k in ["DHW", "TURB", "DEPTH", "CORAL"] if pd.notna(row[k])}
        q = infer.query(variables=["BLEACH"], evidence=evidence, show_progress=False)
        oof_probs[test_idx[i]] = q.get_value(BLEACH="Moderate") + q.get_value(BLEACH="High")

auroc = roc_auc_score(y_binary, oof_probs)
brier = brier_score_loss(y_binary, oof_probs)
baseline_brier = brier_score_loss(y_binary, np.full_like(oof_probs, y_binary.mean()))

print(f"\n[VALIDACIÓN EMPÍRICA 5-FOLD OUT-OF-FOLD (N = {len(data_model)} transectos reales)]")
print(f"  Prevalencia empírica de blanqueamiento (>0%): {y_binary.mean():.1%}")
print(f"  AUROC (Discriminación):                       {auroc:.3f}")
print(f"  Brier Score BBN (Calibración):                {brier:.3f}")
print(f"  Brier Score Climatología Base (Dummy):        {baseline_brier:.3f}")

# 5. Entrenar modelo final con los 166 transectos reales
final_model = DiscreteBayesianNetwork(dag_edges)
em_final = ExpectationMaximization(final_model, data_model, state_names=fixed_state_names)
final_cpds = em_final.get_parameters(max_iter=200, atol=1e-5, show_progress=False)
final_model.add_cpds(*final_cpds)
assert final_model.check_model(), "Error en la validación del modelo."

# 6. Aplicar el modelo empírico al píxel satelital real de Abrolhos (2015-2025)
sst_abrolhos = pd.read_csv(RAW_DIR / "abrolhos_sst_daily.csv", parse_dates=["date"]).sort_values("date")
sst_abrolhos["month"] = sst_abrolhos["date"].dt.month
sst_abrolhos["year"] = sst_abrolhos["date"].dt.year
mmm = sst_abrolhos.groupby("month")["sst_c"].mean().max()
sst_abrolhos["hotspot"] = np.maximum(0.0, sst_abrolhos["sst_c"] - mmm)
hs_stress = np.where(sst_abrolhos["hotspot"] >= 1.0, sst_abrolhos["hotspot"], 0.0)
sst_abrolhos["dhw"] = pd.Series(hs_stress).rolling(window=84, min_periods=1).sum() / 7.0

dhw_2019 = sst_abrolhos.loc[sst_abrolhos["year"] == 2019, "dhw"].max()
dhw_2021 = sst_abrolhos.loc[sst_abrolhos["year"] == 2021, "dhw"].max()

infer_final = VariableElimination(final_model)
print(f"\n[INFERENCIA EN ABROLHOS (-17.875°, -38.625°) CON DATOS SATELITALES REALES]")
for label, ev in [
    (f"Año neutro 2021 (DHW real = {dhw_2021:.2f} °C-sem, agua turbia)", {"DHW": "Low", "TURB": "High"}),
    (f"Ola de calor 2019 (DHW real = {dhw_2019:.2f} °C-sem, agua turbia)", {"DHW": "Moderate", "TURB": "High"}),
    (f"Ola de calor 2019 (DHW real = {dhw_2019:.2f} °C-sem, agua clara)", {"DHW": "Moderate", "TURB": "Low"}),
]:
    post = infer_final.query(variables=["BLEACH"], evidence=ev, show_progress=False)
    probs = {s: round(float(post.get_value(BLEACH=s)), 3) for s in STATES}
    print(f"  {label}:\n    P(BLEACH) -> {probs}")

# 7. Guardar figura de calibración empírica
prob_true, prob_pred = calibration_curve(y_binary, oof_probs, n_bins=5, strategy="quantile")
plt.figure(figsize=(6.5, 5), dpi=150)
plt.plot([0, 1], [0, 1], "k--", lw=1, label="Calibración perfecta")
plt.plot(prob_pred, prob_true, "o-", color="#0D47A1", lw=2, label=f"BBN Empírica (AUROC={auroc:.2f}, Brier={brier:.3f})")
plt.xlabel("Probabilidad predicha de blanqueamiento (>0%)")
plt.ylabel("Frecuencia empírica observada en campo")
plt.title("Validación Empírica — Red Bayesiana Atlántico Sur (N=166)", fontweight="bold")
plt.legend(loc="lower right")
plt.grid(alpha=0.25)
plt.tight_layout()
cal_fig = FIG_DIR / "empirical_bbn_calibration.png"
plt.savefig(cal_fig)
print(f"\nFigura empírica guardada en {cal_fig}")