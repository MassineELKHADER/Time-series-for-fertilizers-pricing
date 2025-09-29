# Time Series for Fertilizers’ Pricing  

This project builds a **time series modeling and forecasting Python library for fertilizers’ prices**, with a focus on forecasting, detecting anomalies, and understanding demand shocks. Fertilizer prices are highly volatile due to global demand, which makes predictive modeling an important tool for decision-makers.  

---

## 1. Theme and Context  
Fertilizers are essential for global agriculture, but their prices fluctuate sharply, as seen in 2021–2022 with unprecedented price peaks. These price swings affect farmers, exporters, and food security.  

Our approach combines:  
- **Historical pricing data** (MAP, DAP, NPK).  
- **Cumulative demand calculations** to capture market pressure.  
- **Exogenous variables** such as wheat, soybeans, corn, and natural gas prices.  

The main objective is to **forecast fertilizer prices** and detect **deviations from normal demand** that may indicate abnormal market conditions.  

---

## 2. Solution  
We designed a modular pipeline:  
- **Data preprocessing**: compute adjusted weighted prices, align currencies, handle missing values.  
- **Feature engineering**: cumulative demand & deviation from the mean.  
- **Modeling**: ARIMA, SARIMAX (with exogenous vars), XGBoost, Random Forest.  
- **Benchmarking**: evaluate models on RMSE, SMAPE.  
- **Visualization**: provide intuitive plots of deviations and cumulative demand.  

---

## 3. Benchmark of Models  

| Model           | RMSE (↓) | Notes |
|-----------------|----------|-------|
| **ARIMA**       | ~23      | Strong baseline, captures time-dependence. |
| **SARIMAX**     | ~22      | Better with exogenous factors (wheat, corn, soybeans, gas). |
| **XGBoost**     | ~25–32   | Good for nonlinear patterns, but less stable. |
| **Random Forest** | ~27    | Robust, but weaker for sequential data. |
| **Ensemble**    | ~21–22   | Best overall, combining SARIMAX + XGBoost. |

**Ensemble modeling** consistently provided the best forecasts.  

---

## 4. Mathematical Modeling (Intuition)  

We use **cumulative demand deviation** to measure how demand differs from historical norms:

$$
\Delta_{n,w} = C_{n,w} - \bar{C}_w
$$

- $C_{n,w}$: cumulative demand in year $n$ up to week $w$.  
- $\bar{C}_w$: historical average cumulative demand at week $w$.  

- If $\Delta_{n,w} > 0$: demand is unusually high → **upward price pressure**.  
- If $\Delta_{n,w} < 0$: demand is unusually low → **downward price pressure**.  

This provides an **intuitive link** between demand shocks and price anomalies.  

---

## 5. Visual Results  

### Deviation from Mean Cumulative Demand (2013–2023)
![Deviation from Mean](image/README/1759154503712.png)

### Cumulative Demand per Week
![Cumulative Demand](image/README/1759154787939.png)

These plots show how demand deviates year-to-year compared to the historical average, highlighting unusual patterns that often correlate with abnormal pricing behavior.  

---

## 6. Results and Impact  
- **Forecasting accuracy**: Ensemble models outperform naive and single-model baselines.  
- **Economic impact**: Using cumulative demand improved forecasts, leading to **+1.3B USD** in simulated gains compared to classical ARIMA.  
- **Practical relevance**: This framework helps producers/exporters anticipate abnormal market conditions and improve pricing strategies.  

---

## 7. Repository Structure  
```
├── Price/ # Price preprocessing pipeline
├── Cumulative_demand/ # Cumulative demand calculations & plots
├── Exogenous_variables/ # Data integration (wheat, corn, gas, soybeans)
├── Models/ # ARIMA, SARIMAX, XGBoost, RF, Ensemble
└── README.md

```

## 8. How to Run
1. Clone the repo:  
   ```bash
   git clone https://github.com/MassineELKHADER/Time-series-for-fertilizers-pricing.git
   cd Time-series-for-fertilizers-pricing
   
   ```

2. Install requirements
      ```bash
   pip install -r requirements.txt
   ```

3. Run model training
      ```bash
      main.ipynb
   ```
4. For a more user friendly interface
      ```bash
      python app.py
   ```


   

