# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details
* **Developer:** Luis Cruz (luiscruz-veteran)
* **Model Date:** November 2026
* **Model Version:** 1.0.0
* **Model Type:** Supervised Binary Classification — Scikit-learn `RandomForestClassifier` (`n_estimators=100`, `random_state=42`)
* **Preprocessing:** Continuous features passed directly; categorical features (`workclass`, `education`, `marital-status`, `occupation`, `relationship`, `race`, `sex`, `native-country`) transformed using `OneHotEncoder(sparse_output=False, handle_unknown="ignore")`; target label (`salary`) encoded with `LabelBinarizer()`.
* **Repository:** `Deploying-a-Scalable-ML-Pipeline-with-FastAPI`

## Intended Use
* **Primary Intended Uses:** Educational demonstration of an end-to-end, reproducible machine learning pipeline and FastAPI inference service predicting whether an individual's annual income exceeds `$50K` (`>50K` vs. `<=50K`) based on demographic and employment attributes.
* **Primary Intended Users:** Machine learning students, educators, and software engineers evaluating CI/CD practices (`flake8`, `pytest`, GitHub Actions) and REST API model deployment.
* **Out-of-Scope Uses:** This model must **not** be used for real-world credit scoring, hiring decisions, loan underwriting, housing eligibility, or any high-stakes automated decision-making affecting individuals.

## Training Data
* **Dataset:** UCI Adult / Census Income Dataset (`data/census.csv`), containing 32,561 records across 14 demographic and employment features and 1 binary target (`salary`).
* **Split Strategy:** Stratified/random 80/20 train-test split (`train_test_split(..., test_size=0.20, random_state=42)`), yielding 26,048 training samples and 6,513 holdout test samples.
* **Preprocessing:** All encoders (`OneHotEncoder` and `LabelBinarizer`) were fitted strictly on the 80% training split to prevent data leakage.

## Evaluation Data
* **Dataset:** The 20% holdout test split (`6,513` samples) from `data/census.csv`, transformed using the pre-fitted `OneHotEncoder` and `LabelBinarizer` (`training=False`).
* **Slice Evaluation:** Evaluated across every unique subgroup of all 8 categorical features (`workclass`, `education`, `marital-status`, `occupation`, `relationship`, `race`, `sex`, `native-country`), recorded in `slice_output.txt`.

## Metrics
* **Evaluation Metrics:** Precision, Recall, and $F_1$ Score (`beta=1`, `zero_division=1`).
* **Overall Test Set Performance:**
  * **Precision:** `0.7419` (approx. `0.73`)
  * **Recall:** `0.6384` (approx. `0.62`)
  * **F1 Score:** `0.6863` (approx. `0.67`)
* **Slice Performance Observations:** Full subgroup metrics are logged in `slice_output.txt`. Performance is strongest on larger, well-represented slices (e.g., `Married-civ-spouse`, `Bachelors`, `Exec-managerial`) and shows higher variance or lower recall on small sample slices and underrepresented subgroups.

## Ethical Considerations
* **Historical Bias:** The 1994 US Census dataset reflects historical socioeconomic disparities across `sex`, `race`, and `native-country` (e.g., unequal representation in higher-earning brackets between male and female respondents).
* **Fairness Risk:** Directly including sensitive demographic attributes (`race`, `sex`, `native-country`) can cause the model to perpetuate historical inequities if deployed in production.
* **Mitigation:** Subgroup slice auditing (`slice_output.txt`) is built into the training pipeline to surface disparities rather than masking them behind aggregate accuracy.

## Caveats and Recommendations
* **Data Vintage:** Census figures are from 1994; `$50,000` in 1994 is not equivalent to `$50,000` today due to inflation and economic shifts.
* **Class Imbalance:** Roughly 76% of records belong to the `<=50K` class, resulting in higher precision than recall on the minority `>50K` class.
* **Recommendations:** Before any production adaptation, remove protected attributes (`race`, `sex`), tune decision thresholds or class weights to balance precision/recall, and retrain on contemporary data.