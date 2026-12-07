"""Predict water potability for one sample using the saved Random Forest pipeline.

Usage:
    python predict.py                      # runs on a built-in example
    python predict.py --ph 7.2 --hardness 190 --solids 20000 --chloramines 7 \
        --sulfate 330 --conductivity 420 --organic_carbon 14 \
        --trihalomethanes 66 --turbidity 4

Any omitted value is treated as missing and imputed (median from training data).
NOTE: a screening estimate only - NOT a substitute for laboratory water testing.
"""
import argparse
import joblib
import numpy as np
import pandas as pd

FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
            "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in FEATURES:
        ap.add_argument(f"--{f.lower()}", type=float, default=None)
    ap.add_argument("--model", default="models/random_forest_tuned.joblib")
    a = vars(ap.parse_args())

    values = {f: a[f.lower()] for f in FEATURES}
    if all(v is None for v in values.values()):
        values = dict(zip(FEATURES, [7.2, 190.0, 20000.0, 7.0, 330.0, 420.0, 14.0, 66.0, 4.0]))
        print("No input given - using example reading.")
    row = pd.DataFrame([{k: (np.nan if v is None else v) for k, v in values.items()}])

    model = joblib.load(a["model"])
    p = model.predict_proba(row)[0, 1]
    print(f"P(potable) = {p:.2f} -> {'Potable' if p >= 0.5 else 'Non-potable'}")
    print("Screening estimate only; confirm with certified laboratory testing.")

if __name__ == "__main__":
    main()
