# 🏢 Enterprise Customer Lifetime Value (CLV) & Revenue Forecasting

A regression and explainability pipeline that forecasts corporate annual contract value and account expansion spend.

I pulled account, contract, usage, and support records across five SQLite tables using Common Table Expressions (CTEs), scaled skewed telemetry with `RobustScaler` inside a leak-free `ColumnTransformer`, benchmarked Ridge ($L_2$) and Lasso ($L_1$) linear models against `XGBRegressor` with 5-fold `RandomizedSearchCV`, checked residual spread ($y=x$ and $e=0$), and built an interactive Streamlit app (`clv_app.py`) with live SHAP waterfall plots.

---

## 🛠️ Tech Stack & Tooling

* **Relational Database / SQL:** SQLite3 (CTEs, Multi-Table Inner Joins across 5 relational entities)
* **Data Manipulation & Preprocessing:** Pandas, NumPy, Scikit-Learn (`Pipeline`, `ColumnTransformer`, `RobustScaler`, `SimpleImputer`, `OneHotEncoder`)
* **Data Visualization & Diagnostics:** Matplotlib, Seaborn (Masked Pearson heatmaps `np.triu`, Bivariate Regressions, Distribution Skewness)
* **Regression Modeling & Benchmarking:** Scikit-Learn (`LinearRegression`, `Ridge`, `Lasso`), XGBoost (`XGBRegressor`)
* **Explainable AI (XAI):** SHAP (`TreeExplainer`, Global Beeswarm plots, Local Waterfall plots)
* **Production Deployment & Serialization:** `joblib`, Streamlit (`clv_app.py`, `@st.cache_resource`, real-time inference)

---

## 🏗️ Relational Schema (`enterprise_clv.db`)

The analytical dataset is partitioned across 5 normalized relational tables representing 2,500 corporate accounts:
1. `accounts`: Primary key `account_id`, `company_name`, `industry`, `company_size`, `region`, `contract_tier`, `created_date`.
2. `contract_metrics`: Account tenure (`tenure_months`), allocated `seat_licenses`, baseline annual recurring revenue (`base_arr`), negotiated `discount_pct`, `payment_terms`, and dedicated account manager flag (`has_dedicated_success_manager`).
3. `product_telemetry`: Monthly active users (`monthly_active_users`), monthly API volume (`api_call_volume_thousands`), cloud storage usage (`storage_gb`), platform feature score (`feature_adoption_score`), and active tool integrations count (`integrations_count`).
4. `support_and_satisfaction`: Historical support burden (`support_tickets_count`), mean time to resolution (`avg_resolution_hours`), manager escalations (`escalations_count`), client survey rating (`nps_score`), and open tickets (`unresolved_tickets`).
5. `clv_targets`: Target continuous outcome variable (`target_annual_clv_spend`).

---

## 📊 Regression Benchmark Leaderboard

| Model Architecture | Regularization | Test $R^2$ | Test MAE (\$) | Test RMSE (\$) | Test MAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ordinary Least Squares (OLS)** | None | 0.9947 | \$4,331.98 | \$6,157.95 | 13.60% |
| **Ridge Regression** | $L_2$ Penalty ($\alpha=10.0$) | 0.9945 | \$4,375.10 | \$6,242.38 | 13.60% |
| **Lasso Regression** | $L_1$ Penalty ($\alpha=5.0$) | 0.9947 | \$4,324.75 | \$6,152.94 | 13.52% |
| **XGBoost Regressor (Champion)** | Tree Ensemble (Depth=4, $\eta=0.08$) | **0.9922** | **\$4,947.09** | **\$7,425.20** | **12.40%** |

---

## 🔍 Model Explainability & Residual Diagnostics

* **Residual Diagnostics:** Evaluated on an unseen 20% test split. Predicted spend tracks the $y = x$ line from mid-market contracts up to enterprise tiers, and residuals ($e = y - \hat{y}$) stay centered near \$0 without megaphone fanning across account sizes.
* **SHAP Global Drivers:** Baseline contract size (`base_arr`), monthly API volume (`api_call_volume_thousands`), and dedicated CSM support raise predicted CLV most. High ticket escalations and steep discounts pull predictions down.

---

## 🚀 Interactive Streamlit Application (`clv_app.py`)

The trained pipeline and preprocessor are saved in `enterprise_clv_pipeline.joblib`, and `clv_app.py` exposes real-time scoring and SHAP inspection in Streamlit:

```bash
# Launch the live application
cd enterprise-clv-regression
streamlit run clv_app.py
```

### What `clv_app.py` Includes:
* **Interactive Telemetry Sliders:** Adjust seat count, API consumption, storage, and platform adoption.
* **Cached In-Memory Inference:** Zero-latency scoring via `@st.cache_resource`.
* **Embedded SHAP Waterfall Plot:** Visualizes the exact positive and negative dollar drivers pushing that specific account's valuation above or below baseline expected revenue.

---

## 👤 Author & Credentials
* **Engineer:** Omosaiye Nehemiah
* **Degree:** BTech in Mathematics (4.25/5.00 CGPA, Second Class Upper) | Federal University of Technology Owerri (FUTO)
* **GitHub:** [@Neabem](https://github.com/Neabem)
* **LinkedIn:** [linkedin.com/in/omosaiye-nehemiah-783a44288](https://www.linkedin.com/in/omosaiye-nehemiah-783a44288?utm_source=share_via&utm_content=profile&utm_medium=member_ios)
