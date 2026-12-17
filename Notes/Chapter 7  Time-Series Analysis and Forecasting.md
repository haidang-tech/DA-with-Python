> [!abstract] Chapter overview **Central question:** How do we model sequential, time-dependent observations to smooth out short-term noise, test for stationarity, capture autocorrelation and seasonal cycles, and evaluate competing forecasting models accurately? **You should already know:** Ordinary Least Squares ($\text{OLS}$) simple and multiple linear regression, dummy variable encoding for categorical features, root mean squared error ($\text{RMSE}$), hypothesis testing ($p$-values), and Pandas/Matplotlib basics from Chapters 5 and 6. **By the end, you can:**
> 
> - Evaluate and compare competing forecasting models using **MAD**, **SSE**, **MSE**, **RMSE**, and **MAPE**.
>     
> - Smooth time-series fluctuations and generate short-term forecasts using **Moving Averages** (`rolling`) and **Exponential Smoothing** (`ewm`).
>     
> - Model long-term linear growth using **Linear Trend Regression** and diagnose why standard time-trend regression fails when observations exhibit strong serial correlation.
>     
> - Check stationarity with the **Augmented Dickey-Fuller (ADF)** test, apply differencing ($d$), interpret **ACF** and **PACF** plots to select $(p, d, q)$, and fit **ARIMA** models (`statsmodels` and `pmdarima`).
>     
> - Forecast periodic time series exhibiting **Seasonality** using multiple regression with $k - 1$ seasonal dummy variables.
>     

## 1. The Big Picture

In Chapter 6, we built cross-sectional regression and classification models where the order of rows in a dataset did not matter—predicting store revenue from square footage or employee salary from years of experience. **Time-series data** is fundamentally different: observations $Y_1, Y_2, \dots, Y_t$ are recorded sequentially over time, meaning **past values, trends, and recurring calendar seasons directly influence future values**.

Choosing the right forecasting method depends on the structural components present in the historical series:

```mermaid
flowchart TD
    TS[Historical Time Series Y_t] --> C{What pattern dominates?}
    C -->|Irregular / Noisy Fluctuations| SM[Smoothing Methods]
    SM --> MA[Moving Average MA_L<br/>Equal weights over window L]
    SM --> ES[Exponential Smoothing EMA<br/>Exponentially decaying weights W]

    C -->|Steady Long-Term Growth| TR[Linear Trend Regression<br/>Y_hat = b_0 + b_1 * Time]
    C -->|Strong Autocorrelation / Non-Stationary| AR[ARIMA p, d, q<br/>Differencing + AR lags + MA errors]
    C -->|Recurring Calendar Cycles| SE[Seasonal Models<br/>Multiple Regression with k-1 Dummies<br/>or Holt-Winters]

    MA & ES & TR & AR & SE --> EV[Evaluate Forecast Accuracy<br/>MAD, SSE, MSE, RMSE, MAPE]

```

This chapter walks through the complete time-series forecasting toolkit:

1. **Forecast Accuracy & Model Selection (Section 7.1):** Measuring out-of-sample forecast errors with $\text{MAD}$, $\text{SSE}$, $\text{MSE}$, $\text{RMSE}$, and $\text{MAPE}$.
    
2. **Smoothing Techniques (Sections 7.2 – 7.3):** Filtering out irregular noise via Simple Moving Averages and Exponential Smoothing.
    
3. **Linear Trend Regression (Section 7.4):** Fitting a straight-line trend over a coded time index ($t = 0, 1, 2, \dots$).
    
4. **ARIMA Modeling (Section 7.5):** Testing stationarity via the Augmented Dickey-Fuller ($\text{ADF}$) test, differencing ($d$), reading $\text{ACF}$/$\text{PACF}$ plots, and fitting $\text{ARIMA}(p, d, q)$.
    
5. **Forecasting with Seasonality (Section 7.6):** Capturing recurring monthly/quarterly patterns using $k - 1$ seasonal dummy variables in multiple regression.
    

## 2. Forecast Accuracy and Model Selection

Because multiple forecasting models can be fit to the same historical series, we select the best model by holding out a validation window, generating forecasts $F_t$ against actual observations $y_t$ (or $A_t$), and computing error metrics over $n$ forecast periods:

|   |   |   |
|---|---|---|
|**Accuracy Metric**|**Formula**|**Key Characteristics & When to Use**|
|**Mean Absolute Deviation (**$\text{MAD}$**)**|$\text{MAD} = \dfrac{\sum_{t=1}^{n} \lvert y_t - F_t \rvert}{n}$|Measures average error magnitude in original units; treats all errors linearly. Use when large outliers should not dominate selection.|
|**Sum of Squared Errors (**$\text{SSE}$**)**|$\text{SSE} = \sum_{t=1}^{n} (y_t - F_t)^2$|Penalizes large forecast errors heavily due to squaring. **Choose** $\text{SSE}$ **when it is critical to avoid even a few large errors.**|
|**Mean Squared Error (**$\text{MSE}$**)**|$\text{MSE} = \dfrac{\sum_{i=1}^{n} (A_i - F_i)^2}{n}$|Average squared forecast error ($\text{SSE} / n$).|
|**Root Mean Squared Error (**$\text{RMSE}$**)**|$\text{RMSE} = \sqrt{\dfrac{\sum_{i=1}^{n} (A_i - F_i)^2}{n}}$|Square root of $\text{MSE}$; restores original measurement units while still penalizing large errors.|
|**Mean Absolute Percentage Error (**$\text{MAPE}$**)**|$\text{MAPE} = \dfrac{\sum_{i=1}^{n} \left\lvert \dfrac{A_i - F_i}{A_i} \right\rvert}{n} \times 100$|Scale-independent percentage error; useful for comparing accuracy across series of different magnitudes.|

> [!example] Worked Example 1: Comparing Three Forecasting Models (1991–1994) Three models trained on annual data (1963–1990) are evaluated over $n = 4$ holdout years:
> 
> |   |   |   |   |   |
> |---|---|---|---|---|
> |**Year**|**Actual (yty_tyt​)**|**Model 1 (F1F_1F1​)**|**Model 2 (F2F_2F2​)**|**Model 3 (F3F_3F3​)**|
> |**1991**|129|118|136|130|
> |**1992**|142|148|141|146|
> |**1993**|156|158|150|170|
> |**1994**|183|175|163|180|
> 
> **Computing** $\text{MAD}$ **and** $\text{SSE}$ **for each model:**
> 
> - **Model 1:** Errors $= [11, -6, -2, 8] \implies \text{MAD} = \frac{11 + 6 + 2 + 8}{4} = \mathbf{6.75}, \quad \text{SSE} = 11^2 + (-6)^2 + (-2)^2 + 8^2 = \mathbf{225}$  
>     
> - **Model 2:** Errors $= [-7, 1, 6, 20] \implies \text{MAD} = \frac{7 + 1 + 6 + 20}{4} = 8.50, \quad \text{SSE} = (-7)^2 + 1^2 + 6^2 + 20^2 = 486$  
>     
> - **Model 3:** Errors $= [-1, -4, -14, 3] \implies \text{MAD} = \frac{1 + 4 + 14 + 3}{4} = \mathbf{5.50}, \quad \text{SSE} = (-1)^2 + (-4)^2 + (-14)^2 + 3^2 = \mathbf{222}$  
>     
> 
> **Decision:** **Model 3** achieves both the lowest $\text{MAD}$ ($5.50$) and the lowest $\text{SSE}$ ($222$), making it the best-performing model.

## 3. Smoothing Methods: Moving Average & Exponential Smoothing

### 3.1. Moving Average ($\text{MA}$)

A **Moving Average** smooths out short-term irregular spikes by computing a rolling series of arithmetic means over a fixed window length $L$ (for annual time series, $L$ is conventionally chosen to be **odd**, such as $L = 3$ or $L = 5$):

$$\text{MA}(3)_1 = \frac{Y_1 + Y_2 + Y_3}{3}, \qquad \text{MA}(3)_2 = \frac{Y_2 + Y_3 + Y_4}{3}, \quad \dots$$

- **Trade-off:** Larger values of $L$ produce smoother trend lines but lose $L - 1$ initial observations (`NaN`) and react more slowly to genuine level shifts.
    

### 3.2. Simple Exponential Smoothing ($\text{EMA}$)

Unlike a simple moving average that weights the last $L$ observations equally ($1/L$) and drops older ones abruptly, **Exponential Smoothing** computes a weighted average of all past observations where weights **decay exponentially**—giving the highest weight to the most recent observation:

$$E_t = W Y_t + (1 - W) E_{t-1}, \qquad \text{with } E_1 = Y_1 \text{ and } 0 < W < 1$$

- **Choosing the smoothing constant** $W$ **(also denoted** $\alpha$**):**
    
    - $W$ **close to** $0$ (e.g., $W = 0.2$): Heavy smoothing; dampens cyclical and irregular noise.
        
    - $W$ **close to** $1$ (e.g., $W = 0.8$): Reacts rapidly to recent changes; preferred for short-term responsiveness.
        
- **Multi-step Forecast:** For any future horizon $k \ge 1$, the flat forecast from period $t$ is $\hat{Y}_{t+k} = E_t$.
    

> [!example] Worked Example 2: 3-Year Moving Average vs. Exponential Smoothing ($W = 0.2$) Tracing John's single-family home construction records (1994–1999):
> 
> |   |   |   |   |   |
> |---|---|---|---|---|
> |**Year**|**Units (YtY_tYt​)**|**3-Year Moving Avg (3MA)**|**Exponential Smoothing (EtE_tEt​, W=0.2W = 0.2W=0.2)**|**One-Step Forecast (Ft=Et−1F_t = E_{t-1}Ft​=Et−1​)**|
> |**1994**|2|`NaN`|$2.000$|`NA`|
> |**1995**|5|`NaN`|$(0.2)(5) + (0.8)(2) = \mathbf{2.600}$|$2.000$|
> |**1996**|2|$(2+5+2)/3 = \mathbf{3.000}$|$(0.2)(2) + (0.8)(2.6) = \mathbf{2.480}$|$2.600$|
> |**1997**|2|$(5+2+2)/3 = \mathbf{3.000}$|$(0.2)(2) + (0.8)(2.48) = \mathbf{2.384}$|$2.480$|
> |**1998**|7|$(2+2+7)/3 = \mathbf{3.667}$|$(0.2)(7) + (0.8)(2.384) = \mathbf{3.307}$|$2.384$|
> |**1999**|6|$(2+7+6)/3 = \mathbf{5.000}$|$(0.2)(6) + (0.8)(3.307) = \mathbf{3.846}$|$3.307$|

#### Python Implementation (`pandas`)

```
import pandas as pd
import matplotlib.pyplot as plt

df = pd.DataFrame({
    'Year': [1994, 1995, 1996, 1997, 1998, 1999],
    'Units': [2, 5, 2, 2, 7, 6]
}).set_index('Year')

# 1. 3-period Moving Average
df['3MA'] = df['Units'].rolling(3).mean()

# 2. Exponential Moving Average with smoothing weight alpha = 0.2
df['EMA'] = df['Units'].ewm(alpha=0.2, adjust=False).mean()

print(df)
df.plot(title='Units vs. 3MA and Exponential Smoothing')
plt.show()

```

## 4. Linear Trend Regression

When a time series exhibits a consistent upward or downward drift over time, we can fit an $\text{OLS}$ linear trend equation by encoding the time periods as sequential integers $X_t = 0, 1, 2, \dots, n - 1$:

$$\hat{Y}_t = b_0 + b_1 X_t$$

For the 6-year sales dataset (`2017` to `2022` coded as $X = 0, 1, 2, 3, 4, 5$ with $Y = [2, 5, 2, 2, 7, 6]$), $\text{OLS}$ yields:

$$\hat{Y}_t = 2.143 + 0.743 X_t$$

To project sales for `2023` ($X = 6$), substitute $X = 6 \implies \hat{Y}_{2023} = 2.143 + 0.743(6) = \mathbf{6.60}$.

```
import numpy as np
import pandas as pd
import statsmodels.api as sm

df = pd.DataFrame({
    'Year': [2017, 2018, 2019, 2020, 2021, 2022],
    'sales': [2, 5, 2, 2, 7, 6]
})
df['Time'] = np.arange(len(df))

# Fit OLS linear trend model
X = sm.add_constant(df['Time'])
model = sm.OLS(df['sales'], X).fit()
print(model.summary())

```

> [!warning] Why Simple Time-Trend Regression Often Fails In the `statsmodels` summary above, $R^2 = 0.371$ and the slope's $p$-value is $0.199$ (not statistically significant). More importantly, in real-world financial and operational series, $Y_t$ is strongly correlated with its own lagged values ($Y_{t-1}, Y_{t-2}, \dots$)—a phenomenon called **autocorrelation**—and often drifts over time (**non-stationarity**). When $Y_t$ depends heavily on $Y_{t-1}$, a straight line against $t$ misses the dynamic structure completely. That motivates **ARIMA**.

## 5. Time-Series Forecasting with ARIMA

**ARIMA** stands for **AutoRegressive Integrated Moving Average**, denoted $\text{ARIMA}(p, d, q)$, which combines three components into a unified framework:

- $\text{AR}(p)$ **— Autoregression (Order** $p$**):** Models $Y_t$ as a linear combination of its own $p$ past values:
    
    $$Y_t = \alpha + \beta_1 Y_{t-1} + \beta_2 Y_{t-2} + \dots + \beta_p Y_{t-p} + \epsilon_t$$
    
    _(For a first-order_ $\text{AR}(1)$ _process to be weakly stationary, we require_ $\lvert \beta_1 \rvert < 1$_, giving long-run mean_ $\mu = \frac{\alpha}{1 - \beta_1}$_.)_
    
- $\text{I}(d)$ **— Integrated / Differencing (Order** $d$**):** Removes trends and non-stationarity by subtracting prior observations $d$ times:
    
    - $d = 0$ (No differencing): $y_t = Y_t$  
        
    - $d = 1$ (First difference): $y_t = Y_t - Y_{t-1}$  
        
    - $d = 2$ (Second difference): $y_t = (Y_t - Y_{t-1}) - (Y_{t-1} - Y_{t-2}) = Y_t - 2Y_{t-1} + Y_{t-2}$  
        
- $\text{MA}(q)$ **— Moving Average of Forecast Errors (Order** $q$**):** Models $Y_t$ as a linear combination of $q$ lagged white-noise error terms $w_{t-1}, \dots, w_{t-q}$:
    
    $$Y_t = \mu + w_t + \theta_1 w_{t-1} + \theta_2 w_{t-2} + \dots + \theta_q w_{t-q}$$

Combining all terms on the stationary (differenced) series gives the full $\text{ARIMA}(p, d, q)$ equation:

$$y_t = \alpha + \beta_1 y_{t-1} + \dots + \beta_p y_{t-p} + \theta_1 w_{t-1} + \dots + \theta_q w_{t-q} + \epsilon_t$$

### 5.1. The Box-Jenkins ARIMA Workflow

```mermaid
flowchart LR
    S1[1. Test Stationarity<br/>Augmented Dickey-Fuller adfuller] -->|p-value > 0.05<br/>Non-Stationary| S2[2. Difference Series<br/>d = 1, 2... until p ≤ 0.05]
    S2 --> S1
    S1 -->|p-value ≤ 0.05<br/>Stationary| S3[3. Identify p and q<br/>PACF cutoff → p<br/>ACF cutoff → q<br/>or auto_arima min AIC]
    S3 --> S4[4. Fit ARIMA p, d, q<br/>Evaluate Residuals & AIC/BIC]
    S4 --> S5[5. Forecast Future Steps<br/>model_fit.forecast steps]

```

1. **Test Stationarity (Augmented Dickey-Fuller Test):**
    
    - $H_0$: The time series has a unit root (is **non-stationary**).
        
    - $H_1$: The time series is **stationary** (constant mean and variance over time).
        
    - If $\text{p-value} > 0.05$, fail to reject $H_0$ and apply differencing ($d = 1$), then re-test. (In the Bitcoin price example, raw prices give $p = 0.0775 > 0.05$, whereas first differencing `data.diff().dropna()` yields $p = 1.88 \times 10^{-17} < 0.05$, confirming stationarity at $d = 1$.)
        
2. **Select** $p$ **and** $q$ **via** $\text{PACF}$**,** $\text{ACF}$**, or `auto_arima`:**
    
    - **Partial Autocorrelation Function (**$\text{PACF}$**):** Measures direct correlation between $y_t$ and $y_{t-k}$ after removing intermediate lags; its sharp cut-off lag suggests the $\text{AR}$ **order** $p$.
        
    - **Autocorrelation Function (**$\text{ACF}$**):** Measures total correlation between $y_t$ and $y_{t-k}$; its sharp cut-off lag suggests the $\text{MA}$ **order** $q$.
        
    - **Automated Grid Search (`pmdarima.auto_arima`):** Searches candidate $(p, d, q)$ combinations to minimize the **Akaike Information Criterion (**$\text{AIC}$**)**.
        

### 5.2. Python Implementation (`statsmodels` & `pmdarima`)

```
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
import pmdarima as pm

# 1. Load time-series data
dt = pd.read_csv('bitcoin.csv')
data = dt.set_index('Date')['Price']

# 2. Check stationarity using Augmented Dickey-Fuller (ADF) test
print("Raw ADF p-value:", adfuller(data)[1])  # 0.0775 -> non-stationary

# 3. First-order differencing (d = 1) and re-test
data_diff = data.diff().dropna()
print("1st-Diff ADF p-value:", adfuller(data_diff)[1])  # 1.88e-17 -> stationary

# 4. Inspect ACF (for q) and PACF (for p) on differenced series
plot_acf(data_diff)
plot_pacf(data_diff)
plt.show()

# 5. Automated selection of (p, d, q) minimizing AIC
auto_model = pm.auto_arima(
    data, start_p=1, start_q=1, max_p=5, max_q=5,
    test='adf', seasonal=False, trace=True
)

# 6. Fit optimal ARIMA(5, 1, 5) model and forecast 10 steps ahead
model = ARIMA(data, order=(5, 1, 5))
model_fit = model.fit()
print(model_fit.summary())

forecast_10 = model_fit.forecast(steps=10)
print(forecast_10)

```

## 6. Forecasting Time Series with Seasonality

Many business and utility series exhibit **seasonality**—predictable, recurring peaks and troughs tied to calendar periods (e.g., residential natural gas usage surging every winter from December to February and dropping to near-zero every summer from June to September). Standard trend lines or non-seasonal $\text{ARIMA}$ models miss these periodic swings.

Two primary approaches handle seasonality:

1. **Multiple Regression with Seasonal Dummy Variables:** Represent a seasonal cycle of $k$ periods (e.g., $k = 12$ months or $k = 4$ quarters) using $k - 1$ **binary dummy variables**, leaving one period as the **reference (baseline) category** to avoid exact multicollinearity (the dummy variable trap).
    
2. **Holt-Winters Exponential Smoothing:** Extends exponential smoothing with separate smoothing constants for level, trend, and seasonal indices.
    

### Seasonal Dummy Regression Model (Monthly Gas Usage)

Setting **January** as the reference month ($k = 12 \implies 11$ dummy variables `Feb` through `Dec`), the seasonal regression model is:

$$\text{Gas Usage} = \beta_0 + \beta_1 \text{Feb} + \beta_2 \text{Mar} + \dots + \beta_{11} \text{Dec} + \epsilon$$

- **Interpreting Coefficients:**
    
    - The intercept $b_0 = 237.0$ represents the predicted average gas usage in the reference month (**January**).
        
    - Each monthly coefficient $b_j$ measures the **expected difference in gas usage compared to January**. For example, `Aug` has $b_{\text{Aug}} = -210.0$ ($p < 0.001$), meaning August gas usage averages $210.0$ units _lower_ than January, yielding a predicted August usage of $237.0 - 210.0 = \mathbf{27.0}$.
        

### Python Implementation (`statsmodels`)

```
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

# 1. Load 24 months of Gas Usage data with dummy columns Feb..Dec (Jan = reference)
df = pd.read_excel("GV-Thuc hanh-slides-2025-Cho HV.xlsx")

months = ['Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
X = sm.add_constant(df[months])
y = df['Gas use']

# 2. Fit OLS seasonal regression model (R-squared = 0.971, Adj. R-squared = 0.945)
model = sm.OLS(y, X).fit()
print(model.summary())

# 3. Generate predictions for Feb through Dec
X_new = pd.DataFrame(0, index=range(len(months)), columns=months)
for i, m in enumerate(months):
    X_new.loc[i, m] = 1
X_new = sm.add_constant(X_new)

result = pd.DataFrame({
    'Month': months,
    'Predicted Gas Use': model.predict(X_new)
})
print(result)

# 4. Visualize seasonal cycle
plt.plot(result['Month'], result['Predicted Gas Use'], marker='o')
plt.title("Predicted Gas Use by Month")
plt.xlabel("Month")
plt.ylabel("Gas Use")
plt.grid(True)
plt.show()

```

> [!note] Sources and scope
> 
> - **Primary source:** _Lecture 7: Time-series analysis and forecasting_ (`Lecture 7- Time series and forecast-2026 - SV.pdf`, Python for Data Analysis course).
>     
> - **Scope & connections:** Builds directly on Chapter 6's $\text{OLS}$ regression and $k - 1$ dummy-encoding framework. While Section 7.6 introduces **Holt-Winters** models conceptually alongside seasonal dummy regression, the lecture's mathematical formulation and Python code focus specifically on seasonal multiple regression (`statsmodels.api.OLS`).
>