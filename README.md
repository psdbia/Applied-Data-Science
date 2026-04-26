# Applied Data Science
## DBAS 5020 — Course Textbook

**Program:** Business Intelligence & Data Science (Graduate Certificate)  
**Credit Hours:** 6 weeks × 10 hours = 60 hours  
**Prerequisite:** Introduction to Data Science (DBAS 5015)  
**Author:** Patrick Dolinger, NSCC  
**Version:** 1.0 — 2026

---

## How to Use This Book

This textbook picks up where Introduction to Data Science left off. You already know how to load and explore data, build preprocessing pipelines, train and evaluate supervised models, tune hyperparameters with GridSearchCV, and communicate findings to non-technical audiences. This course applies those skills to harder problems: sequential data that evolves over time, models that need to run in production rather than just a notebook, and decisions that require you to explain *why* the model said what it said.

Each chapter pairs with a hands-on lab notebook and an answer key. The lab is where the learning happens — the chapter gives you the framework, the lab gives you the practice. Read the chapter first, then work through the lab.

**New libraries introduced in this course:**

| Library | Purpose | Install |
|---|---|---|
| `statsmodels` | Time series decomposition, ARIMA forecasting | `pip install statsmodels` |
| `xgboost` | Gradient boosted trees (XGBoost) | `pip install xgboost` |
| `lightgbm` | Gradient boosted trees (LightGBM) | `pip install lightgbm` |
| `mlxtend` | Association rule mining (Apriori algorithm) | `pip install mlxtend` |
| `shap` | Model explainability (SHapley values) | `pip install shap` |

All other tools (`sklearn`, `pandas`, `numpy`, `plotly`) carry over from DBAS 5015.

---

## Course Map

| Week | Chapter | Topics | Dataset |
|---|---|---|---|
| 1 | 1 | Time Series Analysis & Forecasting | Retail weekly sales |
| 2 | 2 | Advanced Ensemble Methods | Same retail sales dataset |
| 3 | 3 | Unsupervised & Semi-Supervised Learning | E-commerce transactions |
| 4 | 4 | ML in Production | Same transaction dataset |
| 5 | 5 | Model Explainability & Ethics | Credit risk applications |
| 6 | 6 | Final Project | Student's choice |

---

## Table of Contents

- [Chapter 1 — Time Series Analysis and Forecasting](#chapter-1--time-series-analysis-and-forecasting)
- [Chapter 2 — Advanced Ensemble Methods](#chapter-2--advanced-ensemble-methods)
- [Chapter 3 — Unsupervised and Semi-Supervised Learning](#chapter-3--unsupervised-and-semi-supervised-learning)
- [Chapter 4 — ML in Production](#chapter-4--ml-in-production)
- [Chapter 5 — Model Explainability and Ethics](#chapter-5--model-explainability-and-ethics)
- [Chapter 6 — Final Project](#chapter-6--final-project)

---

# Chapter 1 — Time Series Analysis and Forecasting

## 1.1 What Makes Time Series Data Different

Most of the datasets you worked with in DBAS 5015 were cross-sectional: each row was an independent observation, and the order of the rows did not matter. A customer's churn probability did not depend on which row came before or after theirs in the spreadsheet.

Time series data is fundamentally different. Each observation is linked to a point in time, and the order of observations carries information. Yesterday's sales are not independent of today's — demand tends to cluster, seasons repeat, and trends persist. Ignoring this structure leads to models that fit well on training data but perform poorly when the future arrives, because they have not learned anything about how the past constrains the present.

A time series is a sequence of observations indexed in chronological order. In business, common examples include weekly retail sales, monthly energy consumption, daily website traffic, quarterly revenue, and minute-by-minute stock prices. The core analytical question is always the same: given what we know about the past, what can we say about the future?

> 💼 **Business Context:** Demand forecasting is one of the most economically valuable applications of data science. A retailer that can predict which products will sell next week can reduce over-ordering (less waste, lower holding costs) and under-ordering (fewer stockouts, higher customer satisfaction). Even a 5% improvement in forecast accuracy can translate to millions of dollars of operational savings at scale.

---

## 1.2 Decomposing a Time Series

Before building any forecast model, you need to understand the structure of your time series. The classical decomposition framework breaks a time series into three components:

**Trend (T):** The long-run direction of the series — rising, falling, or flat. Weekly retail sales might show a gradual upward trend over several years as the business grows.

**Seasonality (S):** Regular, periodic fluctuations that repeat over a fixed cycle. Retail sales typically peak at Christmas and trough in January, repeating every 52 weeks.

**Residual (R):** What is left over after trend and seasonality are removed. This is random variation — noise, unexpected events, measurement error — that no structural model can predict.

The two standard decomposition models are additive and multiplicative. In an **additive model**, the observed value equals T + S + R. This works when the seasonal swings stay the same size regardless of the overall level. In a **multiplicative model**, the observed value equals T × S × R. This works when seasonal swings scale with the level — a business with growing sales will also have larger Christmas peaks each year.

```python
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose

# Perform additive decomposition
result = seasonal_decompose(series, model='additive', period=52)

# Access components
trend    = result.trend
seasonal = result.seasonal
residual = result.resid

# Plot all four panels
result.plot()
```

The decomposition plot shows four panels: the original series, the extracted trend, the seasonal pattern, and the residuals. If the residuals look like random noise (no obvious pattern), the decomposition has captured the structure well. If you see a clear pattern in the residuals, the model has missed something.

> 🤖 **ML Connection:** Decomposition is not a predictive model — it is a diagnostic tool. It tells you what kind of structure exists in your data so you can choose the right forecasting approach. A series with strong seasonality needs a model that can handle seasonality; a series with no trend needs a different setup than one with a clear upward slope.

---

## 1.3 Stationarity

Many classical forecasting models — including ARIMA — assume the time series is **stationary**: its statistical properties (mean, variance, autocorrelation) do not change over time. A trending series is not stationary because its mean is always changing. A series with growing variance is not stationary either.

Checking for stationarity is a required step before fitting ARIMA models. The standard test is the **Augmented Dickey-Fuller (ADF) test**:

```python
from statsmodels.tsa.stattools import adfuller

result = adfuller(series)
print(f'ADF Statistic: {result[0]:.4f}')
print(f'p-value:       {result[1]:.4f}')
```

The ADF test's null hypothesis is that the series has a unit root (i.e., is non-stationary). A p-value below 0.05 gives you confidence to reject the null and conclude the series is stationary. A p-value above 0.05 means you cannot reject non-stationarity — the series likely has a trend that needs to be removed.

**Differencing** is the standard way to make a non-stationary series stationary. First-order differencing computes the change from one period to the next:

```python
series_diff = series.diff().dropna()
```

If first-order differencing is not enough, second-order differencing (differencing the differenced series) is sometimes needed, though this is rare in business applications. The number of times you need to difference is called the **integration order**, denoted *d* in ARIMA notation.

---

## 1.4 Autocorrelation

Autocorrelation measures the correlation between a series and a lagged version of itself. If today's sales are positively correlated with last week's sales, the series has positive autocorrelation at lag 1. If sales at lag 52 are highly correlated (because the same week last year tends to look like this week), the series has seasonal autocorrelation.

Two plots are essential for diagnosing autocorrelation:

**ACF (Autocorrelation Function):** Shows the correlation between the series and each of its lags. A slowly decaying ACF suggests a non-stationary series. A sharp cutoff after lag *q* is a signal for the MA(*q*) component of an ARIMA model.

**PACF (Partial Autocorrelation Function):** Shows the direct correlation at each lag, controlling for the correlations at shorter lags. A sharp cutoff after lag *p* is a signal for the AR(*p*) component.

```python
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
plot_acf(series_diff, lags=40, ax=axes[0])
plot_pacf(series_diff, lags=40, ax=axes[1])
plt.tight_layout()
plt.show()
```

---

## 1.5 ARIMA Models

**ARIMA(p, d, q)** is the workhorse of classical time series forecasting. The three parameters define three components:

- **AR(p) — Autoregressive:** The value at time *t* is a linear function of the *p* most recent values. "Today is influenced by the last *p* days."
- **I(d) — Integrated:** The series is differenced *d* times to achieve stationarity.
- **MA(q) — Moving Average:** The value at time *t* is influenced by the last *q* forecast errors. "Today is influenced by how wrong the last *q* predictions were."

Fitting an ARIMA model in statsmodels is straightforward:

```python
from statsmodels.tsa.arima.model import ARIMA

model = ARIMA(train_series, order=(1, 1, 1))
result = model.fit()
print(result.summary())

# Generate forecasts
forecast = result.forecast(steps=12)
```

**Choosing p, d, q:** Use the ADF test to determine *d*. Use the ACF and PACF plots to get initial estimates for *q* and *p* respectively. Then use information criteria (AIC or BIC) to compare candidate models — lower is better. The `auto_arima` function from the `pmdarima` library automates this search if you prefer.

**SARIMA** extends ARIMA with seasonal components: SARIMA(p, d, q)(P, D, Q, m) where m is the seasonal period (52 for weekly data with annual seasonality, 12 for monthly data). The seasonal terms (P, D, Q) work the same way as the non-seasonal ones but operate at the seasonal lag.

```python
from statsmodels.tsa.statespace.sarimax import SARIMAX

model = SARIMAX(train_series, order=(1,1,1), seasonal_order=(1,1,1,52))
result = model.fit(disp=False)
forecast = result.forecast(steps=12)
```

---

## 1.6 Evaluating Forecast Models

Forecast accuracy is measured differently than classification or regression accuracy on a static dataset, because the evaluation is inherently temporal: you train on the past and test on the future.

**Walk-forward validation** (also called rolling-origin evaluation or time series cross-validation) is the correct way to evaluate a forecast model. You train on a fixed window of history, forecast one or more steps ahead, observe the actual values, then roll the window forward and repeat. This mimics the real-world forecasting process.

```python
# Simple walk-forward validation
errors = []
for t in range(test_size):
    train = series[:train_end + t]
    model = ARIMA(train, order=(1, 1, 1)).fit()
    forecast = model.forecast(steps=1)[0]
    actual = series[train_end + t]
    errors.append(abs(forecast - actual))

mae = sum(errors) / len(errors)
print(f'Walk-forward MAE: {mae:.2f}')
```

**Forecast metrics:**

- **MAE (Mean Absolute Error):** Average absolute difference between forecast and actual. Interpretable in the original units.
- **RMSE (Root Mean Squared Error):** Penalises large errors more than MAE. Useful when large misses are particularly costly.
- **MAPE (Mean Absolute Percentage Error):** Expresses error as a percentage of the actual value. Easy to communicate to stakeholders ("our forecasts are off by 8% on average") but undefined when actual values are zero.
- **MASE (Mean Absolute Scaled Error):** Error relative to a naïve benchmark (predicting last period's value). A MASE below 1.0 means your model beats the naïve baseline.

```python
import numpy as np

def mape(actual, forecast):
    return np.mean(np.abs((actual - forecast) / actual)) * 100

def mase(actual, forecast, naive_forecast):
    mae_model = np.mean(np.abs(actual - forecast))
    mae_naive = np.mean(np.abs(actual - naive_forecast))
    return mae_model / mae_naive
```

> 💼 **Business Context:** Forecast bias matters as much as accuracy. A model that is consistently 10% high will cause systematic over-ordering; one that is consistently 10% low will cause systematic stockouts. Always check whether your forecast errors are centred around zero — if they are not, the model has a structural bias that no amount of tuning will fix.

---

## 1.7 Naïve Benchmarks

Before declaring any model useful, you must beat the naïve benchmark. The two most common baselines are:

**Naïve (Last Value):** The forecast for all future periods is the last observed value. Surprisingly hard to beat for volatile, unpredictable series.

**Seasonal Naïve:** The forecast for each future period is the value from the same period in the previous season. For weekly data with annual seasonality, the week-52 forecast is last year's week-52 value. This is often the correct baseline for seasonal business data.

```python
# Seasonal naïve (period = 52)
seasonal_naive_forecast = test_series.copy()
for i in range(len(test_series)):
    seasonal_naive_forecast.iloc[i] = train_series.iloc[-(52 - i % 52)]
```

If your ARIMA model cannot beat the seasonal naïve benchmark on your test set, you should question whether ARIMA is the right tool, whether the data has enough signal to forecast, and whether your training window is long enough.

---

## Chapter 1 Summary

| Topic | Key Point |
|---|---|
| Time series structure | Observations are ordered and correlated — cross-sectional methods ignore this |
| Decomposition | Trend + Seasonality + Residual; additive vs. multiplicative depending on whether seasonal swings scale with level |
| Stationarity | Required for ARIMA; check with ADF test; achieve by differencing |
| Autocorrelation | ACF → MA order; PACF → AR order |
| ARIMA(p,d,q) | AR + differencing + MA; SARIMA adds seasonal terms |
| Evaluation | Walk-forward validation; MAE, RMSE, MAPE, MASE; always beat the naïve benchmark |
| Bias | Check that forecast errors are centred at zero |

### Review Questions

1. A retail dataset shows weekly sales that grow each year, with peaks every December and troughs every January. Which decomposition model (additive or multiplicative) would you choose if the December peaks also grow larger each year? Explain your reasoning.

2. Your ADF test returns a p-value of 0.42. What does this tell you, and what transformation should you apply before fitting an ARIMA model?

3. After examining your ACF and PACF plots, you observe that the ACF cuts off sharply after lag 2 and the PACF decays gradually. What ARIMA order would you try first?

4. Explain what walk-forward validation is and why you cannot use standard k-fold cross-validation on time series data.

5. Your ARIMA model achieves a MAPE of 7.2% on the test set, but your seasonal naïve baseline achieves 6.8%. What conclusions can you draw, and what would your next steps be?

---

# Chapter 2 — Advanced Ensemble Methods

## 2.1 Beyond Random Forest

In DBAS 5015 you used Random Forest as your go-to ensemble method. Random Forest builds many decision trees in parallel (bagging) and averages their predictions. It is robust, handles missing values gracefully, and rarely overfits badly. But it has a ceiling: once you have enough trees, adding more does not help because all the trees are trained on the same data with the same algorithm.

**Gradient boosting** takes a different approach. Instead of building trees in parallel and averaging them, gradient boosting builds trees sequentially, where each new tree corrects the errors of the ensemble so far. The result is typically more accurate than Random Forest on structured tabular data, at the cost of more hyperparameters to tune and a higher risk of overfitting if you are not careful.

The gradient boosting algorithm works by repeatedly fitting a tree to the **residuals** of the current ensemble — the difference between the current predictions and the true values. Each new tree pulls the ensemble's predictions a little closer to the truth. The **learning rate** controls how large a step each tree takes, and a smaller learning rate generally requires more trees but produces a better-generalising model.

> 🤖 **ML Connection:** Gradient boosting models — particularly XGBoost and LightGBM — have dominated structured data machine learning competitions for the past decade. If you look at the winning solutions of Kaggle competitions on tabular data from 2015 to the present, the overwhelming majority use XGBoost, LightGBM, or an ensemble of both.

---

## 2.2 XGBoost

**XGBoost** (eXtreme Gradient Boosting) introduced several engineering innovations that made gradient boosting practical on large datasets: second-order gradient information (using both the gradient and the Hessian of the loss function), built-in regularisation (L1 and L2) to prevent overfitting, handling of missing values natively, and parallelised tree building.

```python
import xgboost as xgb
from sklearn.pipeline import Pipeline

# XGBoost in a sklearn pipeline
pipe = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', xgb.XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='mae'
    ))
])

pipe.fit(X_train, y_train)
```

**Key XGBoost hyperparameters:**

| Parameter | What it controls | Typical range |
|---|---|---|
| `n_estimators` | Number of boosting rounds (trees) | 100–2000 |
| `learning_rate` | Step size per tree (shrinkage) | 0.01–0.3 |
| `max_depth` | Maximum depth of each tree | 3–10 |
| `subsample` | Fraction of rows sampled per tree | 0.5–1.0 |
| `colsample_bytree` | Fraction of columns sampled per tree | 0.5–1.0 |
| `min_child_weight` | Minimum sum of weights in a leaf | 1–10 |
| `reg_alpha` | L1 regularisation | 0–1 |
| `reg_lambda` | L2 regularisation | 0–10 |

The most impactful parameters are `learning_rate` and `n_estimators` — they interact strongly. A rule of thumb: lower the learning rate first (e.g., 0.05), then increase `n_estimators` until the model stops improving.

---

## 2.3 LightGBM

**LightGBM** was developed by Microsoft and introduced two key innovations over XGBoost: **Gradient-based One-Side Sampling (GOSS)**, which keeps all high-gradient (high-error) samples but only a fraction of low-gradient samples; and **Exclusive Feature Bundling (EFB)**, which bundles mutually exclusive sparse features together. The practical result is that LightGBM trains faster than XGBoost on large datasets while often achieving similar or better accuracy.

LightGBM also grows trees **leaf-wise** rather than **level-wise**. Instead of adding all the leaves at a given depth simultaneously, LightGBM always splits the leaf with the largest potential gain. This produces asymmetric trees that can achieve lower loss with fewer levels, but also increases the risk of overfitting on small datasets. The `num_leaves` hyperparameter (not `max_depth`) is the primary control.

```python
import lightgbm as lgb

pipe = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1
    ))
])

pipe.fit(X_train, y_train)
```

**Key LightGBM hyperparameters:**

| Parameter | What it controls | Typical range |
|---|---|---|
| `n_estimators` | Number of boosting rounds | 100–2000 |
| `learning_rate` | Step size per tree | 0.01–0.3 |
| `num_leaves` | Maximum number of leaves per tree | 15–255 |
| `subsample` | Row subsampling | 0.5–1.0 |
| `colsample_bytree` | Column subsampling | 0.5–1.0 |
| `min_child_samples` | Minimum samples per leaf | 10–100 |
| `reg_alpha` | L1 regularisation | 0–1 |
| `reg_lambda` | L2 regularisation | 0–10 |

---

## 2.4 Early Stopping

One of the most useful features of gradient boosting frameworks is **early stopping**: you provide a validation set alongside the training set, and training stops automatically once the validation metric has not improved for a specified number of rounds. This prevents overfitting and saves training time.

```python
# XGBoost early stopping via eval_set
model = xgb.XGBRegressor(n_estimators=2000, learning_rate=0.05)
model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    early_stopping_rounds=50,
    verbose=False
)
print(f'Best iteration: {model.best_iteration}')
```

Early stopping means you can set `n_estimators` to a large value (e.g., 2000) and let the algorithm find the right stopping point automatically, rather than tuning `n_estimators` as a hyperparameter.

---

## 2.5 Feature Importance in Gradient Boosting

Both XGBoost and LightGBM provide built-in feature importance, but the default measure — **gain-based importance** — differs from Random Forest's impurity-based importance. Gain importance measures the average improvement in the loss function brought by a feature when it is used to split. Features that produce large, consistent improvements score highly.

```python
import pandas as pd
import plotly.express as px

feature_names = preprocessor.get_feature_names_out()
importances = model.feature_importances_

imp_df = (pd.DataFrame({'feature': feature_names, 'importance': importances})
            .sort_values('importance', ascending=True)
            .tail(20))

fig = px.bar(imp_df, x='importance', y='feature', orientation='h',
             title='Feature Importance (Gain) — XGBoost')
fig.show()
```

> ⚠️ **Caution:** Built-in feature importance measures — for both Random Forest and gradient boosting — can be misleading when features are correlated. If two features carry the same information, the importance will be split between them, making each look less important than it is. SHAP values (Chapter 5) provide a more rigorous alternative.

---

## 2.6 Comparing Models: A Structured Framework

When comparing multiple models on the same problem, you need a structured approach to avoid cherry-picking. The recommended protocol is:

1. **Establish a baseline** (naïve or simple linear model)
2. **Compare using cross-validation** — report mean and standard deviation of the score
3. **Tune the winning model** using GridSearchCV or RandomizedSearchCV
4. **Evaluate the tuned model on the test set exactly once**
5. **Compare on multiple metrics** — a model that wins on RMSE might lose on MAE

```python
from sklearn.model_selection import cross_val_score
import numpy as np

models = {
    'Linear Regression':   LinearRegression(),
    'Random Forest':       RandomForestRegressor(n_estimators=100, random_state=42),
    'XGBoost':             xgb.XGBRegressor(n_estimators=200, random_state=42),
    'LightGBM':            lgb.LGBMRegressor(n_estimators=200, random_state=42, verbose=-1)
}

results = []
for name, model in models.items():
    pipe = Pipeline([('preprocessor', preprocessor), ('model', model)])
    scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring='neg_mean_absolute_error')
    results.append({'Model': name, 'CV MAE Mean': -scores.mean(), 'CV MAE Std': scores.std()})

pd.DataFrame(results).round(2)
```

---

## Chapter 2 Summary

| Topic | Key Point |
|---|---|
| Gradient boosting | Trees built sequentially; each corrects the previous ensemble's errors |
| XGBoost | Second-order gradients, regularisation, handles missing values; level-wise growth |
| LightGBM | GOSS + EFB; faster on large datasets; leaf-wise growth; use `num_leaves` not `max_depth` |
| Learning rate | Lower is better for generalisation; pair with more estimators |
| Early stopping | Set n_estimators high; let validation loss determine when to stop |
| Feature importance | Gain-based; misleading with correlated features; prefer SHAP (Chapter 5) |
| Model comparison | CV mean + std; multiple metrics; test set evaluated exactly once at the end |

### Review Questions

1. Explain the fundamental difference between bagging (Random Forest) and boosting (XGBoost/LightGBM) in terms of how the trees are built and combined.

2. You are tuning an XGBoost model and find that training MAE is 0.8 while validation MAE is 3.2. What does this indicate, and which hyperparameters would you adjust first?

3. LightGBM grows trees leaf-wise rather than level-wise. What is the advantage of this approach, and what risk does it introduce on small datasets?

4. Your XGBoost model's feature importance shows that `region` has near-zero importance, but you know from domain knowledge that region strongly affects sales in your business. Propose two explanations for this discrepancy.

5. Describe the early stopping procedure in gradient boosting. Why does it reduce the need to tune `n_estimators` explicitly?

---

# Chapter 3 — Unsupervised and Semi-Supervised Learning

## 3.1 Learning Without Labels

In DBAS 5015 you worked with clustering as an exploratory tool — finding natural groupings in customer behaviour data. This chapter goes deeper into two specific applications that are common in business analytics: **association rule mining** (finding items that tend to appear together in transactions) and **anomaly detection** (identifying observations that behave unusually relative to the rest).

Both are unsupervised in the sense that they do not require a labelled target variable. Association rule mining needs only a list of transactions and the items in each. Anomaly detection needs only the features of "normal" observations — it identifies anomalies by measuring how far each observation deviates from the learned normal pattern.

**Semi-supervised learning** sits between supervised and unsupervised: you have labels for a small fraction of your data and unlabelled data for the rest. Rather than discarding the unlabelled observations, semi-supervised methods use them to improve the model. This chapter introduces the concept and one practical technique — label propagation — that is accessible without deep mathematical prerequisites.

---

## 3.2 Association Rule Mining

**Association rules** take the form: "customers who buy X also tend to buy Y." More formally, a rule A → B says that transactions containing itemset A tend to also contain itemset B. The three core metrics are:

**Support:** The proportion of transactions containing both A and B.
> Support(A → B) = count(A ∪ B) / total transactions

**Confidence:** Given that a transaction contains A, the probability it also contains B.
> Confidence(A → B) = count(A ∪ B) / count(A)

**Lift:** How much more likely B is to appear given A, compared to its baseline rate.
> Lift(A → B) = Confidence(A → B) / Support(B)

A lift greater than 1.0 means A and B appear together more often than chance. A lift of 1.0 means they are independent. A lift below 1.0 means A actually makes B less likely.

> 💼 **Business Context:** Market basket analysis is used by retailers to drive cross-selling and promotional bundling. "Customers who bought this item also bought..." on e-commerce sites is a direct output of association rule mining. Grocery chains use it to optimise shelf placement — items with high lift are placed near each other to encourage co-purchase. Pharmacies use it to flag drug interaction patterns.

The **Apriori algorithm** generates association rules by first finding all frequent itemsets (those meeting a minimum support threshold), then generating rules from those itemsets and filtering by confidence. The `mlxtend` library implements this efficiently:

```python
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

# transactions: list of lists, each inner list is one transaction
te = TransactionEncoder()
te_array = te.fit_transform(transactions)
df_encoded = pd.DataFrame(te_array, columns=te.columns_)

# Mine frequent itemsets
frequent_itemsets = apriori(df_encoded, min_support=0.05, use_colnames=True)

# Generate rules
rules = association_rules(frequent_itemsets, metric='lift', min_threshold=1.5)
rules = rules.sort_values('lift', ascending=False)
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(10))
```

**Practical thresholds:** The right minimum support depends heavily on your dataset. A supermarket with millions of transactions can use min_support=0.001 and still find meaningful patterns. A small dataset with 500 transactions might need min_support=0.05 to get stable estimates. Start low and filter by lift and confidence to find actionable rules.

---

## 3.3 Anomaly Detection

**Anomaly detection** (also called outlier detection) identifies observations that differ significantly from the majority of the data. Anomalies can indicate fraud, equipment failure, data entry errors, novel customer behaviour, or rare but important events.

The key challenge is defining "normal" without labelled examples of "abnormal." Most anomaly detection methods work by modelling the density of normal observations and flagging points in low-density regions as anomalies.

**Isolation Forest** is one of the most widely used anomaly detection algorithms. Rather than modelling what normal looks like, it models what anomalies look like: they are rare and different, so they are isolated (split into a leaf) quickly when a decision tree randomly partitions the feature space. Normal observations require many random splits to isolate; anomalies require few.

```python
from sklearn.ensemble import IsolationForest

# Fit on the full dataset (no labels needed)
iso = IsolationForest(contamination=0.05, random_state=42)
df['anomaly_score'] = iso.fit_predict(X_scaled)  # -1 = anomaly, 1 = normal
df['anomaly'] = (df['anomaly_score'] == -1)

print(f"Anomalies detected: {df['anomaly'].sum()} ({df['anomaly'].mean()*100:.1f}%)")
```

The `contamination` parameter specifies the expected proportion of anomalies. In fraud detection contexts, this might be 0.001 (0.1%). For general data quality checking, 0.05 (5%) is a common starting point. If you do not know the contamination rate, use `contamination='auto'` and treat the scores as a ranking rather than a binary classification.

**Local Outlier Factor (LOF)** takes a density-based approach. It compares the local density of each point to the local density of its neighbours. Points with much lower density than their neighbours are flagged as anomalies.

```python
from sklearn.neighbors import LocalOutlierFactor

lof = LocalOutlierFactor(n_neighbors=20, contamination=0.05)
df['lof_label'] = lof.fit_predict(X_scaled)  # -1 = anomaly
```

> 🤖 **ML Connection:** Anomaly detection is inherently difficult to evaluate because, by definition, you rarely have ground truth labels for anomalies. In fraud detection, you might have labelled fraud cases, but even there the labels are often noisy (missed fraud is labelled as normal). The standard approach is: use a small labelled validation set if you have one, or evaluate anomaly detection qualitatively by inspecting the flagged records and asking domain experts whether they look suspicious.

---

## 3.4 Semi-Supervised Learning

Suppose you are building a fraud detection model. You have 100,000 transactions, but fraud investigators have only had time to review 500 of them, producing 500 labelled records (450 normal, 50 fraudulent). Discarding the 99,500 unlabelled records feels wasteful — they carry information about what normal transactions look like, even without explicit labels.

**Label propagation** is a graph-based semi-supervised method. It constructs a similarity graph where nodes are observations and edges connect similar observations. Labels from the labelled nodes "propagate" outward through the graph to unlabelled nodes, weighted by similarity. The result is predicted labels for all unlabelled nodes.

```python
from sklearn.semi_supervised import LabelPropagation

# -1 indicates unlabelled observations
y_semi = y_train.copy()
y_semi[labelled_mask == False] = -1

lp = LabelPropagation(kernel='rbf', gamma=0.1, max_iter=1000)
lp.fit(X_train_scaled, y_semi)

# Predicted labels for all training observations
y_pred_all = lp.transduction_
```

Semi-supervised methods are most useful when you have a small labelled set (a few hundred or a few thousand records) and a large unlabelled set (tens of thousands or more), and when the labelled records are representative of the unlabelled ones. If your 500 labelled cases are all from one time period and your unlabelled cases are from another, the propagated labels will be unreliable.

---

## Chapter 3 Summary

| Topic | Key Point |
|---|---|
| Association rules | Support (frequency), Confidence (precision), Lift (improvement over baseline) |
| Apriori algorithm | Finds frequent itemsets then generates rules; implemented in mlxtend |
| Thresholds | Start with low min_support; filter by lift > 1.5 and confidence > 0.5 |
| Anomaly detection | No labels needed; model what normal looks like; flag low-density observations |
| Isolation Forest | Isolates anomalies quickly; `contamination` sets expected anomaly rate |
| LOF | Density-based; compares local density to neighbourhood density |
| Semi-supervised | Labelled + unlabelled data; label propagation spreads labels via similarity graph |
| Evaluation challenge | Ground truth labels for anomalies are rare; use domain expert validation |

### Review Questions

1. A supermarket runs Apriori on 50,000 transactions and finds the rule {bread, butter} → {jam} with support = 0.12, confidence = 0.68, and lift = 2.3. Explain what each of these three numbers means in plain language.

2. You find an association rule with lift = 0.6. What does this tell you about the relationship between the antecedent and consequent? Is this rule actionable?

3. An Isolation Forest is fit with `contamination=0.01` on a dataset of 100,000 e-commerce transactions. It flags 1,200 records as anomalies. What went wrong in your setup, and how would you fix it?

4. Describe one business scenario where semi-supervised learning would be preferred over purely supervised learning. What condition must be met for label propagation to produce reliable results?

5. You are building a fraud detection system. Explain why evaluating your anomaly detection model purely on accuracy is misleading, and which alternative evaluation approach you would use.

---

# Chapter 4 — ML in Production

## 4.1 From Notebook to Production

The work you do in a Jupyter notebook — exploring data, training models, evaluating performance — is not the end of the data science process. It is the beginning. A model that lives only in a notebook cannot make predictions for the business. For a model to be useful, it needs to be deployed: its predictions need to flow into business processes, reports, or application interfaces on a regular basis.

"ML in production" encompasses everything that happens after the notebook is closed: packaging the model so it can be run reliably, serving predictions to users or downstream systems, monitoring whether the model continues to perform as expected, and retraining when performance degrades. These concerns are sometimes called **MLOps** (Machine Learning Operations), by analogy with DevOps in software engineering.

This chapter covers the practical skills most relevant to the analyst role: model serialisation, prediction pipelines, concept drift detection, and retraining strategies. Full MLOps infrastructure (CI/CD pipelines, containerisation, model serving APIs) is a specialisation beyond this course's scope, but the concepts here are the foundation.

> 💼 **Business Context:** The "last mile" problem in data science is real. Studies consistently find that fewer than half of machine learning models built in organisations are ever deployed, and many that are deployed are abandoned within a year because they are not monitored and start producing bad predictions silently. Learning to build maintainable, monitorable models is one of the most valuable skills you can develop.

---

## 4.2 Serialising Models with joblib

Once you have trained and validated your final model, you need to save it so it can be loaded and used later without retraining. **joblib** is the standard tool for serialising sklearn Pipeline objects and other Python objects efficiently.

```python
import joblib

# Save the trained pipeline
joblib.dump(pipe, 'models/churn_model_v1.pkl')

# Load it back in a different script or session
pipe_loaded = joblib.load('models/churn_model_v1.pkl')

# Make predictions exactly as before
predictions = pipe_loaded.predict(new_data)
```

**Versioning your models:** Always include a version number and training date in the filename. `churn_model_v1_2026-04.pkl` is much easier to manage than `model.pkl` when you have multiple versions. Store the model alongside metadata: training date, training set size, CV score, and the features it expects.

**What gets saved:** When you serialise a Pipeline, the entire object is saved — the fitted preprocessor (with its learned statistics like mean and standard deviation from StandardScaler), the trained model weights, and all hyperparameters. Loading the serialised Pipeline gives you an object ready to call `.predict()` on new data, with no refitting required.

---

## 4.3 Concept Drift

A model trained on historical data makes predictions about the future. The implicit assumption is that the future will look like the past: the same relationship between features and the target will hold. When this assumption breaks down, the model's performance degrades. This phenomenon is called **concept drift**.

There are two distinct types:

**Data drift (covariate shift):** The distribution of the input features changes. Customers' age distribution shifts as the platform's demographic changes. A new product category is introduced that was not in the training data. The average loan amount increases as inflation rises. The model was not trained on these new patterns, so it may extrapolate poorly.

**Concept drift (label shift):** The relationship between features and the target changes. A credit scoring model trained before a recession may find that features previously associated with low risk (stable employment history) are now poor predictors because the recession has changed the default dynamics.

```python
import numpy as np
from scipy import stats

def detect_drift(ref_series, new_series, alpha=0.05):
    """
    Kolmogorov-Smirnov test for distributional drift.
    Returns True if drift is detected at the given significance level.
    """
    stat, p_value = stats.ks_2samp(ref_series, new_series)
    drift_detected = p_value < alpha
    return drift_detected, stat, p_value

# Check each feature for drift
for col in feature_cols:
    drifted, stat, p = detect_drift(train_df[col], new_df[col])
    if drifted:
        print(f'Drift detected in {col}: KS={stat:.3f}, p={p:.4f}')
```

The **Kolmogorov-Smirnov (KS) test** compares two distributions and tests whether they could have come from the same underlying distribution. A low p-value (below your significance threshold) indicates the distributions differ significantly — a signal of data drift.

---

## 4.4 Performance Monitoring

Drift detection on input features tells you something might be wrong. Performance monitoring tells you whether something *is* wrong. The best monitoring strategy watches the model's actual prediction errors as ground truth labels become available.

```python
import pandas as pd

def monitor_performance(predictions_df, window=30):
    """
    Compute rolling performance metrics over a sliding window.
    predictions_df should have columns: date, predicted, actual
    """
    predictions_df = predictions_df.sort_values('date')
    predictions_df['abs_error'] = abs(predictions_df['predicted'] - predictions_df['actual'])

    rolling = predictions_df.set_index('date')['abs_error'].rolling(f'{window}D')
    return rolling.mean().rename('rolling_mae')

rolling_mae = monitor_performance(log_df)
fig = px.line(rolling_mae.reset_index(), x='date', y='rolling_mae',
              title=f'30-Day Rolling MAE — Production Model')
fig.add_hline(y=acceptable_threshold, line_dash='dash',
              annotation_text='Acceptable threshold')
fig.show()
```

**What to monitor:**

- **Prediction distribution:** Are predictions shifting over time? If a fraud score model that used to predict 2% fraud starts predicting 8% fraud, something has changed.
- **Feature distributions:** KS tests on each input feature, run weekly or monthly.
- **Error metrics:** Rolling MAE, RMSE, or F1, compared to the training-time benchmark.
- **Business metrics:** Ultimately, the model should be evaluated on its downstream impact — churn rate, approval rate, revenue — not just on technical metrics.

---

## 4.5 Retraining Strategies

When monitoring signals that performance has degraded, the model needs to be retrained. There are three main retraining strategies:

**Periodic retraining:** Retrain on a fixed schedule regardless of drift detection — monthly, quarterly, or annually. Simple to implement and manage. Works well when drift is gradual and predictable. The risk is that you may retrain too late (after performance has already degraded significantly) or too often (wasting compute and analyst time on models that were still performing fine).

**Triggered retraining:** Retrain only when a monitoring metric crosses a threshold — for example, when rolling 30-day MAE exceeds 1.5× the training MAE, or when drift is detected in more than three features simultaneously. More efficient than periodic retraining but requires careful threshold-setting.

**Continuous learning:** The model is updated incrementally as new data arrives, without full retraining. This is complex to implement and risks forgetting older patterns (catastrophic forgetting). It is most common in recommendation systems and real-time ranking models, not batch prediction pipelines.

```python
def should_retrain(current_mae, baseline_mae, threshold_multiplier=1.5):
    """Triggered retraining: flag when MAE exceeds threshold * baseline."""
    return current_mae > baseline_mae * threshold_multiplier

# In a monitoring script
baseline_mae = 320  # MAE at training time
current_mae  = evaluate_on_recent_data(pipe_loaded, recent_df)

if should_retrain(current_mae, baseline_mae):
    print(f'Performance degraded: current MAE {current_mae:.0f} vs baseline {baseline_mae:.0f}')
    print('Initiating retraining...')
    # Retrain on updated data
    new_pipe = pipe.fit(X_updated, y_updated)
    joblib.dump(new_pipe, f'models/model_v2_{pd.Timestamp.today().date()}.pkl')
```

---

## 4.6 The ML Model Lifecycle

A complete production ML model goes through a defined lifecycle:

1. **Problem definition:** What decision does this model support? What does success look like?
2. **Data collection and EDA:** Where does the data come from? What quality issues exist?
3. **Preprocessing and feature engineering:** What transformations are needed? Documented in a Pipeline.
4. **Training and validation:** Cross-validation, hyperparameter tuning, test set evaluation.
5. **Model documentation:** Model card (audience, intended use, limitations, evaluation).
6. **Deployment:** Serialisation, integration with downstream systems.
7. **Monitoring:** Feature drift, prediction drift, performance degradation.
8. **Retraining:** Triggered or periodic, with version tracking.
9. **Decommissioning:** When the model is replaced or retired, document why and what replaced it.

> 🤖 **ML Connection:** Steps 1–5 are what data science courses typically cover. Steps 6–9 are what production data science actually involves. The distinction between a data scientist who can build a good model and one who can build a good model *that works reliably in production for two years* is largely steps 6–9.

---

## Chapter 4 Summary

| Topic | Key Point |
|---|---|
| Model serialisation | `joblib.dump/load`; version and date your filenames; store training metadata alongside |
| Concept drift | Data drift: feature distributions change; Label drift: feature-target relationship changes |
| KS test | Compares two distributions; low p-value = distributions differ = drift likely |
| Performance monitoring | Rolling metrics; compare against training-time baseline; alert on threshold breach |
| Retraining strategies | Periodic (simple), triggered (efficient), continuous (complex) |
| ML lifecycle | Problem → Data → Preprocess → Train → Document → Deploy → Monitor → Retrain → Decommission |

### Review Questions

1. Explain the difference between data drift and concept drift. Give one real-world example of each in a retail forecasting context.

2. A KS test on the `age` feature of your loan application model returns p = 0.003 after six months in production. What does this indicate, and what actions would you consider?

3. You are monitoring a churn prediction model that was deployed six months ago. The rolling 30-day F1 has dropped from 0.76 (at deployment) to 0.61. List three possible causes and one investigation step for each.

4. What information should be stored alongside a serialised model file to support future debugging and retraining decisions?

5. Compare periodic retraining and triggered retraining. Under what business conditions would you prefer each strategy?

---

# Chapter 5 — Model Explainability and Ethics

## 5.1 The Black-Box Problem

Random Forest, XGBoost, and LightGBM are powerful predictors, but they are difficult to explain. When a model tells a loan officer that an applicant is high-risk, the loan officer — and the applicant — deserves to know why. When a model recommends reducing marketing spend in a region, the marketing director needs more than "the model said so" to justify the decision to their team.

The tension between predictive power and interpretability is real. Linear regression is highly interpretable — each coefficient has a clear meaning — but often underperforms on complex data. Gradient boosting models perform well but are harder to explain. **Explainability methods** bridge this gap: they provide principled, mathematically grounded explanations for the predictions of complex models, without sacrificing the accuracy that made you choose those models in the first place.

> 💼 **Business Context:** Explainability is not just a nice-to-have. In many regulated industries it is legally required. The European Union's GDPR includes provisions for "the right to explanation" for automated decisions affecting individuals. Canada's federal AI regulations and provincial privacy laws are moving in similar directions. A credit decision model that cannot explain its recommendations may not be legally deployable.

---

## 5.2 SHAP Values

**SHAP (SHapley Additive exPlanations)** is the gold standard for local model explainability. It is grounded in cooperative game theory — specifically, the concept of **Shapley values**, which provide a fair way to allocate credit among players who cooperate to produce a joint outcome.

In the ML context, each feature is a "player" and the model's prediction for a specific observation is the "payout." The Shapley value for feature *i* measures the average marginal contribution of feature *i* across all possible orderings of features. Features that consistently push the prediction in the same direction across many orderings get high Shapley values.

**Key properties of SHAP values:**

- **Additivity:** The prediction for any observation equals the base value (average prediction) plus the sum of all SHAP values for that observation.
- **Consistency:** If a feature has a larger effect in one model than another, its SHAP value will be larger in that model.
- **Null player:** A feature that has no effect on predictions always has a SHAP value of 0.

```python
import shap

# TreeExplainer is optimised for tree-based models (RF, XGBoost, LightGBM)
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# Summary plot: global feature importance
shap.summary_plot(shap_values, X_test, feature_names=feature_names)

# Waterfall plot: explain a single prediction
shap.plots.waterfall(explainer(X_test)[0])
```

---

## 5.3 SHAP Visualisations

SHAP provides several standard visualisation types, each suited to different questions:

**Summary plot (beeswarm):** Shows the distribution of SHAP values for each feature across all test observations. Features are ranked by mean absolute SHAP value (global importance). The colour of each point shows the feature value (red = high, blue = low). This plot answers: "Which features matter most globally, and in which direction do they push predictions?"

**Waterfall plot:** Shows the SHAP values for a single prediction, starting from the base value and building up to the final prediction. Each feature's bar shows how much that feature pushed the prediction up or down from the baseline. This answers: "Why did the model predict this specific value for this specific observation?"

**Dependence plot:** Shows the SHAP value for one feature against the raw feature value, across all observations. This answers: "How does the model's use of this feature change as the feature value changes?" Non-linearities and threshold effects are immediately visible.

```python
# Dependence plot: SHAP value for 'credit_score' vs raw credit_score
shap.dependence_plot('credit_score', shap_values, X_test,
                     feature_names=feature_names)

# Force plot: visualise a single prediction
shap.force_plot(explainer.expected_value, shap_values[0], X_test.iloc[0],
                feature_names=feature_names)
```

**Mean absolute SHAP (global importance):** The mean absolute SHAP value for a feature across all observations is a principled global importance measure that does not suffer from the correlation issues of built-in feature importance.

```python
mean_shap = pd.DataFrame({
    'feature': feature_names,
    'mean_abs_shap': np.abs(shap_values).mean(axis=0)
}).sort_values('mean_abs_shap', ascending=True)

fig = px.bar(mean_shap.tail(15), x='mean_abs_shap', y='feature',
             orientation='h', title='Mean |SHAP| — Global Feature Importance')
fig.show()
```

---

## 5.4 Fairness and Algorithmic Bias

A model can be mathematically accurate and ethically problematic at the same time. **Algorithmic bias** occurs when a model produces systematically different outcomes for different demographic groups — often as a result of historical patterns in the training data.

Consider a loan default model trained on historical loan decisions. If historically certain groups were denied loans at higher rates (not because of their creditworthiness, but because of discriminatory lending practices), the training data reflects those patterns. A model trained on this data may perpetuate the discrimination, even if sensitive attributes like race or gender are not explicitly included as features — correlated proxy variables (postal code, school attended, neighbourhood) can carry the same information.

**Fairness metrics:**

- **Demographic parity:** The positive prediction rate should be equal across groups. A hiring model that approves 60% of candidates from Group A and 35% from Group B may violate demographic parity.
- **Equalised odds:** Both the true positive rate and the false positive rate should be equal across groups. A recidivism prediction model might achieve overall accuracy but systematically misclassify one group at higher rates.
- **Individual fairness:** Similar individuals should receive similar predictions. Two applicants who are identical on all relevant features should not receive different scores.

```python
# Check approval rate by demographic group
approval_by_group = (test_df.assign(approved=y_pred)
                            .groupby('demographic_group')['approved']
                            .mean()
                            .round(3))
print(approval_by_group)

# Check false positive rate by group
from sklearn.metrics import confusion_matrix
for group in test_df['demographic_group'].unique():
    mask = test_df['demographic_group'] == group
    cm = confusion_matrix(y_test[mask], y_pred[mask])
    fpr = cm[0,1] / (cm[0,0] + cm[0,1])
    print(f'{group}: FPR = {fpr:.3f}')
```

> ⚠️ **No single definition of fairness is always correct.** Demographic parity and equalised odds are mathematically incompatible when base rates differ across groups — you cannot satisfy both simultaneously. The appropriate fairness criterion depends on the context, the legal framework, and careful ethical reasoning that goes beyond the data.

---

## 5.5 Responsible Model Deployment

Responsible deployment of ML models requires three things: documentation, review, and ongoing accountability.

**Documentation** means a model card that clearly states the model's intended use, its known limitations, the demographic groups it was evaluated on, and the conditions under which it should not be used. Model cards were introduced in Chapter 7 of DBAS 5015; they become even more important when models are deployed to affect real decisions.

**Review** means having someone other than the model builder critically evaluate the model before deployment. This includes checking the evaluation methodology, reviewing the training data for potential bias, inspecting SHAP values for suspicious patterns (e.g., a protected attribute appearing as a top-SHAP feature via a proxy), and asking whether the intended use is appropriate.

**Accountability** means maintaining a record of who deployed the model, when it was deployed, what it was evaluated on, and who is responsible for monitoring it. When something goes wrong — and eventually something will — you need to be able to trace the lineage of the decision.

---

## Chapter 5 Summary

| Topic | Key Point |
|---|---|
| Explainability need | Regulatory, trust, and debugging reasons — not just "nice to have" |
| SHAP values | Shapley-value-grounded; additive; consistent; works for any model |
| TreeExplainer | Efficient SHAP for tree-based models |
| Summary plot | Global importance + direction; features ranked by mean |SHAP| |
| Waterfall plot | Single-prediction explanation; base value + contributions |
| Dependence plot | Feature's effect as its value changes; shows non-linearities |
| Fairness metrics | Demographic parity, equalised odds, individual fairness; tradeoffs exist |
| Algorithmic bias | Trained on biased data → biased predictions; proxies carry sensitive info |
| Responsible deployment | Document, review, maintain accountability |

### Review Questions

1. Explain the Shapley value concept in your own words, without using game theory terminology. What question does a SHAP value answer for a specific prediction?

2. A SHAP summary plot shows that `postal_code` has the second-highest mean |SHAP| value in a loan default model. You have explicitly excluded `race` from the model's features. Why might this finding still raise a fairness concern?

3. Your model achieves equal demographic parity (50% approval rate) across two groups. A colleague argues the model is therefore fair. Explain why this might not be true, using the concept of equalised odds.

4. A waterfall plot shows that for a specific loan applicant, the `num_existing_loans` feature pushed the prediction from the base value of 0.22 up to 0.38. What does this tell you about this specific applicant's situation?

5. Describe three pieces of information that should appear in a model card for a credit risk model that will be used by loan officers to flag applications for manual review.

---

# Chapter 6 — Final Project

## 6.1 What the Final Project Is About

The Applied Data Science final project is the capstone of both this course and the data science graduate certificate sequence. You have now completed seven weeks of Introduction to Data Science and five weeks of Applied Data Science. You know how to build preprocessing pipelines, train and compare supervised and unsupervised models, work with sequential data, deploy models responsibly, and explain your results to both technical and non-technical audiences.

The final project asks you to apply all of these skills — not just the techniques from this course, but the full workflow — to a problem you choose. The only constraint is that your project must demonstrate at least one technique from DBAS 5020 that was not covered in DBAS 5015: time series forecasting, gradient boosting (XGBoost or LightGBM), association rule mining, anomaly detection, or SHAP explainability.

> 💼 **Business Context:** Your final project should be something you would be comfortable discussing in a job interview or including in a portfolio. It should demonstrate that you can take an ambiguous business question, collect or acquire appropriate data, make defensible modelling decisions, and communicate results clearly to a non-technical audience.

---

## 6.2 DBAS 5020-Specific Requirements

In addition to the core project requirements from DBAS 5015 Chapter 9, your Applied Data Science final project must include at least one of the following:

**Option A — Time Series Project:**
- Decompose the series and discuss trend, seasonality, and residuals
- Check stationarity (ADF test) and apply differencing if needed
- Fit and evaluate at least one ARIMA or SARIMA model
- Compare against a naïve benchmark using walk-forward validation
- Include a LightGBM or XGBoost model for comparison (this course's contribution)

**Option B — Supervised Learning with Advanced Ensembles:**
- Use XGBoost or LightGBM as one of your models
- Apply early stopping on a validation set
- Generate SHAP values and include both a summary plot and at least one waterfall plot for an individual prediction
- Discuss at least one fairness concern relevant to your dataset and problem

**Option C — Unsupervised / Anomaly Detection:**
- Use Isolation Forest or LOF for anomaly detection, OR use Apriori for association rule mining
- If anomaly detection: quantify and interpret the anomalies found; discuss evaluation limitations
- If association rules: report at least 10 rules with support, confidence, and lift; interpret the top 3 in plain language
- Supplement with a supervised or semi-supervised model if you have any labels

**Option D — Production-Ready Project:**
- Serialise your trained Pipeline using joblib
- Implement at least one concept drift check on a held-out "future" slice of your data
- Write a monitoring plan (what metrics to track, what thresholds trigger retraining, and on what schedule)
- Include a complete model card

---

## 6.3 Dataset Selection

All guidance from DBAS 5015 Chapter 9 applies here. For Applied Data Science specifically, look for datasets that:

- Have a temporal component if you are doing a time series project (at least 2–3 years of weekly or monthly data)
- Have transaction-level data if you are doing market basket analysis (at least 5,000 transactions with 10+ distinct items)
- Have enough features for gradient boosting to outperform simpler models meaningfully (at least 8–10 features)

**Additional suggested sources for applied projects:**

Time series: Statistics Canada CANSIM database, US Bureau of Labour Statistics, Google Trends (via pytrends), Yahoo Finance (via yfinance), M5 Forecasting competition dataset (Kaggle).

Gradient boosting / SHAP: Any of the DBAS 5015 suggested datasets work well here; add tabular datasets from OpenML or Kaggle with 10,000+ rows for gradient boosting to shine.

Anomaly detection / market basket: UCI Online Retail dataset (transactions from a UK retailer), Instacart grocery dataset (Kaggle), Credit card fraud dataset (Kaggle, with labelled fraud cases for evaluation).

---

## 6.4 Deliverables

Same three deliverables as DBAS 5015 Chapter 9:

1. **Project Notebook** (`project_notebook.ipynb`) — clean, fully executed, documented
2. **Executive Summary** (`executive_summary.pdf` or `.docx`) — plain language, no code, concrete recommendation
3. **Dataset** (`data/` folder or `data_source.txt` with URL and access date)

**Additional required section in the notebook:** A "Production Considerations" markdown cell (even if you chose Options A, B, or C rather than D) briefly addressing: how often would this model need to be retrained, what monitoring would you put in place, and what are the two biggest risks if this model were deployed in a real organisation?

---

## 6.5 Evaluation Criteria

| Dimension | Weight | What We Are Looking For |
|---|---|---|
| **Problem Definition & EDA** | 20% | Clear question; thorough exploration; domain-relevant visualisations |
| **DBAS 5020 Technique** | 25% | Correct implementation of at least one advanced technique; justified choice |
| **Modelling & Evaluation** | 20% | Proper cross-validation; final test evaluation done once; metrics interpreted |
| **Production Considerations** | 15% | Monitoring plan or drift check; retraining strategy; model card or equivalent |
| **Communication** | 20% | Notebook is clean and reproducible; executive summary is clear and actionable |

The higher weight on DBAS 5020 technique (25%) reflects that this project should demonstrate something beyond what was covered in the prerequisite course.

---

## 6.6 Common Pitfalls

All pitfalls from DBAS 5015 Chapter 9 apply. Applied Data Science-specific additions:

**Time series: using standard k-fold cross-validation.** K-fold randomly shuffles observations, which destroys the temporal ordering. Future observations can end up in the training fold, leaking information. Always use walk-forward validation or `TimeSeriesSplit` from sklearn.

**Gradient boosting: tuning on the test set.** If you run GridSearchCV and then choose the best parameters by looking at the test set, you have used the test set for model selection and your evaluation is no longer honest. Tune on training folds only.

**SHAP: interpreting global importance as causal.** A high SHAP value for a feature means the model relies heavily on that feature. It does not mean the feature *causes* the outcome. `credit_score` may have a high SHAP value because it correlates with the true cause (repayment history), not because score changes directly cause default rate changes.

**Production section: being vague.** "Monitor the model regularly" is not a production plan. Specify the metric, the threshold, and the retraining trigger. "Monitor rolling 30-day F1; retrain if F1 drops below 0.65 for two consecutive weeks" is a production plan.

---

## 6.7 Project Planning Checklist

### ✅ Week 1 of Project Period
- [ ] Dataset identified; source cited
- [ ] Project option selected (A, B, C, or D)
- [ ] Problem statement written
- [ ] Initial EDA begun

### ✅ Week 2 of Project Period
- [ ] EDA complete with visualisations
- [ ] Preprocessing pipeline defined and tested
- [ ] First model trained and cross-validated
- [ ] DBAS 5020 technique begun

### ✅ Week 3 of Project Period
- [ ] At least two models compared
- [ ] Advanced technique fully implemented (time series, boosting, SHAP, etc.)
- [ ] Hyperparameter tuning complete
- [ ] Final test evaluation run (exactly once)

### ✅ Final Week
- [ ] Notebook cleaned — all cells run without errors
- [ ] Production considerations section written
- [ ] Executive summary drafted and polished
- [ ] Submission package assembled

---

## Chapter 6 Summary

| Topic | Key Point |
|---|---|
| Project purpose | Capstone of both DBAS 5015 and 5020 — demonstrates full workflow mastery |
| DBAS 5020 requirement | At least one advanced technique: time series, XGBoost/LightGBM, market basket, anomaly detection, or SHAP |
| Options | A: Time Series; B: Advanced Ensembles + SHAP; C: Unsupervised; D: Production-Ready |
| Production section | Required in all options: monitoring plan, retraining strategy, top risks |
| Evaluation weight | DBAS 5020 technique (25%) and Communication (20%) are the two highest-weighted dimensions |
| Key pitfalls | k-fold on time series; tuning on test set; SHAP ≠ causation; vague production plans |

---

## License

**Creative Commons Attribution 4.0 International (CC BY 4.0)**

© 2026 Patrick Dolinger

This work is licensed under the [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/).

You are free to:
- **Share** — copy and redistribute the material in any medium or format
- **Adapt** — remix, transform, and build upon the material for any purpose, even commercially

Under the following terms:
- **Attribution** — You must give appropriate credit to the author
