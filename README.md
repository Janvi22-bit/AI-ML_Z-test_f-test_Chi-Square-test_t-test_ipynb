# 📊 Statistical Hypothesis Testing & Multiple Linear Regression in Python

A comprehensive Google Colab / Jupyter Notebook implementation covering fundamental **statistical hypothesis tests** (Z-test, T-test, Chi-Square test, and One-Way ANOVA / F-test) alongside an end-to-end **Multiple Linear Regression** pipeline for housing price prediction.

---

## 📌 Table of Contents
- [Overview](#-overview)
- [Notebook Breakdown](#-notebook-breakdown)
  - [1. Multiple Linear Regression (Housing Price Prediction)](#1-multiple-linear-regression-housing-price-prediction)
  - [2. One-Sample Z-Test](#2-one-sample-z-test)
  - [3. One-Sample T-Test](#3-one-sample-t-test)
  - [4. Chi-Square Test of Independence](#4-chi-square-test-of-independence)
  - [5. One-Way ANOVA / F-Test](#5-one-way-anova--f-test)
- [Tech Stack & Libraries](#-tech-stack--libraries)
- [Getting Started](#-getting-started)
- [Author](#-author)

---

## 📖 Overview
This repository serves as a practical reference for applying inferential statistics and supervised regression modeling in Python. Each section demonstrates data preprocessing, statistical computation, p-value evaluation against a significance level ($\alpha = 0.05$), and hypothesis decision-making.

---

## 🧪 Notebook Breakdown

### 1. Multiple Linear Regression (Housing Price Prediction)
* **Dataset:** `Housing.csv` (545 records, 13 features including `area`, `bedrooms`, `bathrooms`, `stories`, amenities, and `furnishingstatus`).
* **Preprocessing:**
  * Checked for missing values (`0` nulls across all columns).
  * Mapped binary categorical features (`mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `prefarea`) from `yes/no` to `1/0`.
  * Applied one-hot encoding (`pd.get_dummies` with `drop_first=True`) to `furnishingstatus`.
* **Model & Evaluation:**
  * Trained a `LinearRegression` model using an 80/20 train-test split (`random_state=42`).
  * **Performance Metrics:**
    * **R² Score:** `0.6529`
    * **Mean Absolute Error (MAE):** `970,043.40`
    * **Mean Squared Error (MSE):** `1.75 × 10¹²`
  * Included inference on unseen sample property data (`Predicted Price: 6,595,233.47`).

---

### 2. One-Sample Z-Test
* **Objective:** Determine whether a sample mean differs significantly from a known population mean when population standard deviation is known.
* **Parameters:** Sample size $n = 10$, Population Mean $\mu = 170$, Population Std $\sigma = 3$, $\alpha = 0.05$.
* **Results:**
  * **Z-Score:** `1.3703`
  * **P-Value:** `0.1706`
  * **Conclusion:** Since $p > 0.05$, we **fail to reject (accept) the null hypothesis**.

---

### 3. One-Sample T-Test
* **Objective:** Evaluate the sample mean against a hypothesized population mean using Student's t-distribution ($df = n - 1$).
* **Parameters:** Sample size $n = 10$, Population Mean $\mu = 170$, $\alpha = 0.05$.
* **Results:**
  * **P-Value:** `0.9823`
  * **Conclusion:** Since $p > 0.05$, we **fail to reject (accept) the null hypothesis**.

> **💡 Quick Code Note:** In cell 80 of the notebook, the denominator uses `sample_mean` instead of `sample_std` (`t_stats = (sample_mean - population_mean) / (sample_mean / np.sqrt(n - 1))`). Updating `sample_mean` in the denominator to `sample_std / np.sqrt(n)` will yield the exact standard t-statistic (`1.3703`) and p-value (`0.2038`).

---

### 4. Chi-Square Test of Independence
* **Objective:** Test whether passenger gender (`sex`) and survival (`survived`) are statistically independent using Seaborn's `titanic` dataset (891 rows).
* **Method:** Constructed a contingency table via `pd.crosstab()` and applied `scipy.stats.chi2_contingency()`.
* **Results:**
  * **Chi-Square Statistic ($\chi^2$):** `260.7170`
  * **Degrees of Freedom:** `1`
  * **P-Value:** `1.197 × 10⁻⁵⁸`

> **💡 Quick Code Note:** In cell 92, the comparison operator is written as `if alpha < p_value:`. Flipping it to `if p_value < alpha:` ensures that tiny p-values like `1.197e-58` properly print `"Reject the null hypothesis"`, confirming a strong association between gender and survival.

---

### 5. One-Way ANOVA / F-Test
* **Objective:** Compare mean passenger ages across three different passenger classes (`pclass` 1, 2, and 3) in the `titanic` dataset using `scipy.stats.f_oneway()`.
* **Results:**
  * **F-Statistic:** `57.4435`
  * **Conclusion:** Since $p < 0.05$, we **reject the null hypothesis** — average passenger age varies significantly across ticket classes.

---

## 🛠️ Tech Stack & Libraries
* **Language:** Python 3
* **Environment:** Google Colab / Jupyter Notebook
* **Libraries:**
  * `numpy` & `pandas` — Data manipulation and numerical operations
  * `scipy.stats` — Parametric and non-parametric statistical tests (`norm`, `t`, `chi2_contingency`, `f_oneway`)
  * `scikit-learn` — Train-test splitting, Linear Regression, and error metrics
  * `seaborn` & `matplotlib` — Built-in datasets (`titanic`) and visualization support

---

## 🚀 Getting Started

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Janvi22-bit/AI-ML_Z-test_f-test_Chi-Square-test_t-test_ipynb.git](https://github.com/Janvi22-bit/AI-ML_Z-test_f-test_Chi-Square-test_t-test_ipynb.git)
   cd AI-ML_Z-test_f-test_Chi-Square-test_t-test_ipynb
