# Water Quality Prediction and Analysis

Machine-learning project built during the **VOIS AICTE Internship (Batch 2, 2026–2027)**.
Predicts whether a water sample is **potable (1)** or **non-potable (0)** from 9 chemical/physical measurements, and evaluates honestly how far such a model can be trusted.

## Highlights
- **3,276 samples, 9 features**; handled 3 columns with missing values (ph 15%, Sulfate 24%, Trihalomethanes 5%) using **median imputation inside sklearn Pipelines** — no train/test leakage.
- **Class imbalance** (61% / 39%) handled with `class_weight="balanced"` and judged with precision / recall / F1 / ROC-AUC rather than accuracy alone.
- Compared **Logistic Regression, Decision Tree, Random Forest** against a majority-class baseline using **5-fold stratified cross-validation**, then tuned the Random Forest with `GridSearchCV` (F1).
- Final model checked **once** on a stratified 20% hold-out set; interpreted with impurity and **permutation feature importance**.
- Saved model pipelines (`joblib`) plus a CLI (`predict.py`) that accepts a water reading, including missing values.

## Results (hold-out test set, 656 samples)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Baseline (always non-potable) | 0.610 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic Regression | 0.524 | 0.415 | 0.531 | 0.466 | 0.547 |
| Decision Tree | 0.620 | 0.527 | 0.270 | 0.357 | 0.567 |
| Random Forest | 0.642 | 0.550 | 0.453 | 0.497 | 0.654 |
| **Random Forest (tuned)** | **0.666** | **0.600** | 0.434 | **0.503** | **0.663** |

**Takeaway:** the tuned Random Forest is the best model, but performance is **modest** (~67% accuracy vs 61% for always guessing "non-potable"). Feature distributions of potable and non-potable samples overlap heavily and every feature has |correlation| < 0.05 with the label, so the dataset itself limits what any model can achieve.

## Limitations (please read)
- Weak signal in the data; the model misses over half of truly potable samples and ~40% of its "potable" predictions are wrong.
- Public teaching dataset with no documented sampling method; labels may not match real standards (WHO / BIS).
- No microbiological, heavy-metal or pesticide data — central to real drinking-water safety.
- A false "potable" prediction is the dangerous error. **This model must never be used to declare water safe; it cannot replace certified laboratory testing.**

## Project structure
```
.
├── Water_Quality_Prediction.ipynb   # full documented workflow (outputs included)
├── predict.py                       # CLI: predict one sample
├── data/water_potability.csv
├── models/                          # saved pipelines + metrics (cv_metrics.csv, test_metrics.csv)
├── images/                          # exported charts
├── requirements.txt
└── README.md
```

## How to run
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook Water_Quality_Prediction.ipynb     # re-run all cells to reproduce (random_state=42)
python predict.py --ph 7.2 --hardness 190 --solids 20000 --chloramines 7 \
  --sulfate 330 --conductivity 420 --organic_carbon 14 --trihalomethanes 66 --turbidity 4
```

## Tech stack
Python · pandas · NumPy · scikit-learn · matplotlib · seaborn · joblib · Jupyter

## Possible next steps
Probability-threshold tuning to trade precision vs. recall, gradient boosting (XGBoost/LightGBM), SMOTE vs. class weights, SHAP explanations, and a small Streamlit demo.
