# 🏠 House Prices — Advanced Regression Techniques

![Python](https://img.shields.io/badge/Python-3.10-blue?style=flat-square&logo=python)
![Kaggle](https://img.shields.io/badge/Kaggle-House%20Prices-20BEFF?style=flat-square&logo=kaggle)
![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForestRegressor-F7931E?style=flat-square&logo=scikit-learn)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen?style=flat-square)

> End-to-end Kaggle regression notebook — EDA, log-transform, preprocessing pipeline, and submission.  

---

## 📌 Problem Statement

Predict the final sale price of residential homes in Ames, Iowa using 79 explanatory features describing almost every aspect of the property.  
Regression problem, evaluated on RMSE between log(predicted) and log(actual) SalePrice.

---

## 📁 Project Structure

```
kaggle-house-prices/
├── train.csv                      # Kaggle training data
├── test.csv                       # Kaggle test data
├── House_Prices.ipynb             # Main notebook
├── submission.csv                 # Final Kaggle submission
├── correlation_heatmap.png        # Top correlated features heatmap
├── requirements.txt
└── README.md
```

---

## 🔧 Approach

1. **EDA** — explored SalePrice distribution, found it right-skewed
2. **Log transform** — applied `np.log1p()` on SalePrice to normalize the target distribution
3. **Missing value analysis** — checked and handled missing values across 79 features
4. **Correlation analysis** — identified top features most correlated with SalePrice
5. **Preprocessing pipeline** — `ColumnTransformer` with separate numeric (impute + scale) and categorical (impute + one-hot encode) pipelines
6. **Model** — Random Forest Regressor trained on full pipeline
7. **Inverse transform** — predictions converted back with `np.expm1()` before submission

---

## 📊 Correlation Heatmap

![Correlation Heatmap](correlation_heatmap.png)

---

## 🤖 Model

- **Algorithm:** Random Forest Regressor (`n_estimators=200, max_depth=15`)
- **Cross-validation:** 5-fold CV
- **CV RMSE (log scale):** 0.1425 ± 0.0089
- **Kaggle Score (RMSE):** 0.14467

---

## 🚀 How to Run

```bash
git clone https://github.com/anayduggal22/kaggle-house-prices
cd kaggle-house-prices
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook House_Prices.ipynb
```

---

## 📦 Dependencies

```
pandas
numpy
matplotlib
seaborn
scikit-learn
jupyter
```

---

## 👨‍💻 Author

**Anay Duggal**

---

⭐ If you found this project helpful, consider giving it a star!
