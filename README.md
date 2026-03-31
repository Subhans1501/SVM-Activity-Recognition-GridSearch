# Human Activity Recognition: SVM & GridSearchCV
### Supervised Learning | Support Vector Machines | Hyperparameter Tuning

This project develops a predictive model capable of classifying different types of physical activities. By leveraging a **Support Vector Machine (SVM)** and rigorously tuning its hyperparameters, the project demonstrates how to systematically extract the maximum predictive accuracy from a complex dataset.

---

# Key Implementation Details

## Data Engineering & Preprocessing
* **Target Encoding**: Transformed categorical text labels (Activity types) into machine-readable numeric formats using `LabelEncoder`.
* **Feature Scaling**: Applied `StandardScaler` to all numeric predictor columns. Scaling is strictly necessary for SVMs to prevent features with larger numeric ranges from dominating the objective function.
* **Class Distribution Analysis**: Visualized the frequency of each activity using Matplotlib bar charts to ensure balanced training dynamics.

## Hyperparameter Optimization (GridSearchCV)
Instead of relying on default parameters, the model's architecture was optimized using exhaustive search over specified parameter values:
* **Cross-Validation**: Utilized 5-fold cross-validation (`cv=5`) to ensure the model's performance metrics are robust and not overfitted to a specific data split.
* **Parameter Grid**: 
  * **Kernels Evaluated**: `linear` vs. `rbf` (Radial Basis Function).
  * **Regularization (C)**: Tested across multiple magnitudes `[1, 10, 100, 1000]`.
  * **Gamma**: Tuned for the `rbf` kernel at `[1e-3, 1e-4]`.

## Evaluation & Diagnostics
The script automatically isolates and reports the optimal configuration:
* Extracts the **Best Estimator**.
* Outputs the **Best C, Kernel, and Gamma** parameters alongside the peak cross-validated training score.

---

# Technical Toolbox
* **Language**: Python 3
* **Data Processing**: Pandas, NumPy
* **Machine Learning**: Scikit-Learn (`SVC`, `GridSearchCV`, `StandardScaler`, `LabelEncoder`)
* **Visualization**: Matplotlib, Seaborn

---

# Developer Information
* **Developer**: Muhammad Subhan Shahid
* **Affiliation**: National University of Computer and Emerging Sciences (FAST-NU)
