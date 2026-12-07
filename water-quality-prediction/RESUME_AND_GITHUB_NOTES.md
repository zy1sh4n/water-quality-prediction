# Resume bullets (pick 2–4; keep numbers exactly as in your notebook)

**Water Quality Prediction | VOIS AICTE Internship | Python, scikit-learn, pandas**
- Built an end-to-end ML pipeline on 3,276 water samples to classify potability; handled 15–24% missing values with leakage-safe median imputation inside sklearn Pipelines.
- Compared Logistic Regression, Decision Tree and Random Forest with 5-fold stratified cross-validation and GridSearchCV; tuned Random Forest reached 0.67 accuracy, 0.60 precision, 0.66 ROC-AUC on a held-out set (majority baseline: 0.61 accuracy).
- Addressed 61/39 class imbalance with class weighting and evaluated with precision/recall/F1/ROC-AUC rather than accuracy alone; interpreted results with permutation feature importance.
- Documented dataset limitations (weak feature–label signal, no microbiological data) and shipped saved models plus a CLI for single-sample prediction.

# Short one-liner (for LinkedIn / project list)
Water potability classifier (Random Forest, ROC-AUC 0.66) with leakage-safe pipelines, cross-validation and honest limitation analysis.

# GitHub steps
```bash
cd water-quality-prediction
git init
git add .
git commit -m "Water quality prediction: EDA, pipelines, model comparison, saved models"
git branch -M main
git remote add origin https://github.com/<your-username>/water-quality-prediction.git
git push -u origin main
```
Suggested repo name: `water-quality-prediction`. Add topics: machine-learning, scikit-learn, random-forest, data-science, classification.

# Be ready to explain in an interview
- Why accuracy is misleading here (61% baseline) and why you used F1/ROC-AUC.
- Why imputation is inside the Pipeline (avoids test-set leakage).
- Why results are modest, and why that is an honest finding, not a failure.
- Why a false "potable" prediction is the costly error.
