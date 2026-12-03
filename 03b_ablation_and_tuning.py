"""
03b_ablation_and_tuning.py
Experimento de ablación honesta sobre los 166 transectos empíricos del Atlántico Sur:
Compara el modelo térmico simple (solo DHW) frente a la Red Bayesiana con
variabilidad térmica (SSTA_Frequency_SD), turbidez y profundidad (con NaNs reales vía EM).
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import ExpectationMaximization
from pgmpy.inference import VariableElimination

warnings.filterwarnings("ignore", category=FutureWarning)

gcbd_path = Path("data/raw/Bleaching_dataset.csv")
if not gcbd_path.exists():
    gcbd_path = Path("Bleaching_dataset.csv")

df = pd.read_csv(gcbd_path, low_memory=False)
sw = df[
    (df["Latitude_Degrees"] >= -25.0) & (df["Latitude_Degrees"] <= 0.0) &
    (df["Longitude_Degrees"] >= -50.0) & (df["Longitude_Degrees"] <= -30.0)
].copy().reset_index(drop=True)

# Discretización limpia vía pd.cut (preserva NaNs reales sin errores de dtype en NumPy 2.x)
data = pd.DataFrame()
data["DHW"] = pd.cut(sw["SSTA_DHW"], bins=[-np.inf, 0.5, np.inf], labels=["Low", "High"]).astype("object")
data["THERM_VAR"] = pd.cut(
    sw["SSTA_Frequency_Standard_Deviation"],
    bins=[-np.inf, sw["SSTA_Frequency_Standard_Deviation"].median(), np.inf],
    labels=["Low", "High"]
).astype("object")
data["TURB"] = pd.cut(
    sw["Turbidity"],
    bins=[-np.inf, sw["Turbidity"].median(), np.inf],
    labels=["Low", "High"]
).astype("object")
data["DEPTH"] = pd.cut(
    sw["Depth_m"],
    bins=[-np.inf, sw["Depth_m"].median(), np.inf],
    labels=["Shallow", "Deep"]
).astype("object")

# Umbral ecológico estándar de blanqueamiento significativo (>= 10% de colonias)
data["BLEACH"] = pd.cut(
    sw["avg.bleach"], bins=[-np.inf, 10.0, np.inf], labels=["Low", "High"]
).astype("object")

print(f"Total transectos: {len(data)} | Casos con blanqueamiento > 10%: {(data['BLEACH'] == 'High').sum()} ({(data['BLEACH'] == 'High').mean():.1%})")
print(f"NaNs reales en DEPTH: {data['DEPTH'].isna().sum()} ({data['DEPTH'].isna().mean():.1%})")

def eval_dag(edges, cols, state_names, label):
    sub = data[cols].copy()
    y = (sub["BLEACH"] == "High").astype(int).to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(sub))

    for tr, te in skf.split(sub, y):
        m = DiscreteBayesianNetwork(edges)
        em = ExpectationMaximization(m, sub.iloc[tr].reset_index(drop=True), state_names=state_names)
        cpds = em.get_parameters(max_iter=150, atol=1e-4, show_progress=False)
        m.add_cpds(*cpds)
        inf = VariableElimination(m)
        pred_cols = [c for c in cols if c != "BLEACH"]
        for i, row in sub.iloc[te].reset_index(drop=True).iterrows():
            ev = {k: row[k] for k in pred_cols if pd.notna(row[k])}
            q = inf.query(["BLEACH"], evidence=ev, show_progress=False)
            oof[te[i]] = q.get_value(BLEACH="High")

    print(f"  {label:44s} -> AUROC: {roc_auc_score(y, oof):.3f} | Brier: {brier_score_loss(y, oof):.3f}")

print("\n[ESTUDIO DE ABLACIÓN EN ATLÁNTICO SUR (N=166)]")
eval_dag(
    [("DHW", "BLEACH")],
    ["DHW", "BLEACH"],
    {"DHW": ["Low", "High"], "BLEACH": ["Low", "High"]},
    "1. Modelo base (Solo DHW)"
)
eval_dag(
    [("DHW", "BLEACH"), ("THERM_VAR", "BLEACH"), ("TURB", "BLEACH")],
    ["DHW", "THERM_VAR", "TURB", "BLEACH"],
    {"DHW": ["Low", "High"], "THERM_VAR": ["Low", "High"], "TURB": ["Low", "High"], "BLEACH": ["Low", "High"]},
    "2. BBN Física + Turbidez"
)
eval_dag(
    [("DEPTH", "TURB"), ("DHW", "BLEACH"), ("THERM_VAR", "BLEACH"), ("TURB", "BLEACH")],
    ["DHW", "THERM_VAR", "TURB", "DEPTH", "BLEACH"],
    {"DHW": ["Low", "High"], "THERM_VAR": ["Low", "High"], "TURB": ["Low", "High"], "DEPTH": ["Shallow", "Deep"], "BLEACH": ["Low", "High"]},
    "3. BBN Completa + Profundidad (con NaNs EM)"
)