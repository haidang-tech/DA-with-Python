> [!abstract] Chapter overview **Central question:** How do we diagnose, clean, standardize, and discretize raw, noisy operational data so that downstream statistical models and data-mining algorithms produce reliable insights? **You should already know:** NumPy array indexing/filtering, Pandas `DataFrame` column manipulation, and basic Matplotlib plotting. **By the end, you can:**
> 
> - Evaluate dataset health across four core data-quality dimensions and map the four stages of the preprocessing pipeline.
>     
> - Classify variables (`Continuous`, `Discrete`, `Ordinal`, `Nominal`) and compute measures of central tendency, variability, skewness, and relative standing (percentiles, quartiles, IQR, and box plots).
>     
> - Detect and treat missing values, statistical outliers (via IQR fences and Z-scores), and relational inconsistencies.
>     
> - Transform continuous features using Min-Max scaling, Z-score standardization, feature construction, and discretization (binning and clustering).
>     

## 1. The Big Picture

In Chapter 3, we assumed **FreshMart's** product table contained clean, complete numbers. In reality, raw data extracted from point-of-sale terminals, supplier databases, and customer surveys is messy: cashiers mistype prices (`-999` or `$50,000` for a loaf of bread), sensor logs drop records (`NaN`), different branches record supplier IDs inconsistently, and features span wildly incompatible scales (e.g., customer age `18–80` vs. annual spend `$50–$50,000`). Feeding uncleaned data into a predictive model produces unreliable patterns—a principle known as _garbage in, garbage out_.

**Data preprocessing** is the systematic transformation of raw data into clean, consistent, analysis-ready datasets. Throughout this chapter, we will build **FreshMart's** preprocessing pipeline—starting from diagnostic statistical profiling, moving through outlier and inconsistency removal, and ending with normalization and discretization.

```mermaid
flowchart LR
    A[Raw Data Sources<br/>Structured, Semi/Unstructured] --> B[1. Statistical Profiling<br/>Distributions, Center, Spread]
    B --> C[2. Data Cleaning<br/>Missing Values, Outliers, Keys]
    C --> D[3. Data Transformation<br/>Min-Max, Z-Score, Feature Construction]
    D --> E[4. Discretization & Reduction<br/>Binning, Clustering, Feature Selection]

    style A fill:#ffebee,stroke:#c62828,stroke-width:1px
    style E fill:#e8f5e9,stroke:#2e7d32,stroke-width:1px

```

The roadmap for this chapter follows a dependency-driven progression:

1. **Data Quality & Pipeline Overview:** Defining the four pillars of data quality and the four core preprocessing tasks inside the Knowledge Discovery in Databases (KDD) workflow.
    
2. **Descriptive Statistics & Variable Types:** Distinguishing numeric vs. categorical variables, measuring center, spread, and skewness, and constructing box plots via percentiles and the Interquartile Range (IQR).
    
3. **Data Cleaning:** Handling missing data, detecting outliers using IQR fences and the Empirical Rule / Z-scores, and enforcing relational foreign-key consistency.
    
4. **Data Transformation & Discretization:** Rescaling features onto uniform ranges (Min-Max and Z-score normalization), engineering derived features, and discretizing continuous variables into intervals.
    

## 2. Data Quality and the Preprocessing Pipeline

### 2.1. Four Dimensions of Data Quality

Raw data originates from structured relational databases, semi-structured logs (JSON/XML), or unstructured text. Before writing cleaning code, an analyst audits the dataset against four **data quality** dimensions:

1. **Accuracy:** Recorded values reflect the true real-world values (e.g., a unit price of `$4.50` rather than a typo of `$450.00`).
    
2. **Currency (Timeliness):** Recorded values are up to date and not obsolete (e.g., using current supplier addresses rather than closed warehouses).
    
3. **Completeness:** All required variables and attributes are recorded without unexplained missing values (`NaN`).
    
4. **Consistency:** The same entity or concept is represented identically across all tables and records (e.g., using `'OH'` everywhere instead of mixing `'OH'`, `'Ohio'`, and `'oh'`).
    

### 2.2. Where Preprocessing Fits in Knowledge Discovery

In the **Knowledge Discovery in Databases (KDD)** pipeline (Han, Kamber, & Pei), raw data passes through several preprocessing stages before data mining can extract valid patterns:

```mermaid
flowchart LR
    DS[(Data Sources)] --> DC[Data Cleaning &<br/>Data Integration]
    DC --> DW[(Data Warehouse)]
    DW --> ST[Selection &<br/>Transformation]
    ST --> TR[Task-Relevant Data]
    TR --> DM[Data Mining]
    DM --> PE[Pattern Evaluation &<br/>Presentation]
    PE --> K([Knowledge])

    PE -.->|Feedback loop| ST
    PE -.->|Feedback loop| DC

```

Specifically, preprocessing comprises four core techniques:

- **Data Cleaning (Cleansing):** Filling in missing values, smoothing noisy data, identifying/removing outliers, and resolving inconsistencies.
    
- **Data Integration:** Merging data from multiple heterogeneous sources (databases, data cubes, flat files) into a unified data store.
    
- **Data Transformation:** Converting data into forms suitable for mining, including smoothing, **normalization** (e.g., scaling `[-2, 32, 100, 59, 48]` into `[-0.02, 0.32, 1.00, 0.59, 0.48]`), and **feature construction**.
    
- **Data Reduction:** Reducing dataset volume while preserving analytical integrity—both vertically by reducing rows (via aggregation or clustering) and horizontally by removing redundant attributes/columns (e.g., shrinking a table from `2,000` transactions $\times$ `126` attributes down to `1,456` transactions $\times$ `115` attributes).
    

Before we can clean or transform a variable, however, we must know what type of variable it is and summarize its statistical distribution.

## 3. Variable Taxonomy and Descriptive Statistics

### 3.1. Variable Types

Statistical methods and preprocessing rules depend on the mathematical nature of each column (**variable**):

```mermaid
flowchart TD
    V[Variable] --> N[Numeric]
    V --> C[Categorical]
    N --> Cont["Continuous<br/>(Infinite values in an interval, e.g., weight, revenue)"]
    N --> Disc["Discrete<br/>(Countable integers, e.g., items sold, customer count)"]
    C --> Ord["Ordinal<br/>(Categories with meaningful order, e.g., Low, Medium, High)"]
    C --> Nom["Nominal<br/>(Categories with no intrinsic rank, e.g., city, supplier name)"]

```

### 3.2. Measures of Central Tendency and Skewness

**Descriptive statistics** summarize a dataset across three lenses: **distributions**, **measures of central tendency** (where the center lies), and **measures of variability** (how spread out the values are).

1. **Arithmetic Mean:** The sum of all measurements divided by the number of measurements.
    
    - **Sample mean:** $\bar{x} = \frac{\sum_{i=1}^{n} x_i}{n}$ (where $n$ is sample size).
        
    - **Population mean:** $\mu = \frac{\sum_{i=1}^{N} x_i}{N}$ (where $N$ is population size).
        
    - _Example:_ For the sample `[7, 3, 9, -2, 4, 6]`, $\bar{x} = \frac{7 + 3 + 9 + (-2) + 4 + 6}{6} = 4.5$.
        
2. **Median:** The middle value when observations are sorted in ascending order. Unlike the mean, the median is robust against extreme outliers.
    
    - **Odd** $n$**:** Sort values and pick the exact center element. For salaries `[26, 26, 28, 29, 30, 32, 109]` ($n=7$), the median is **`29`** (unaffected by the `109` outlier).
        
    - **Even** $n$**:** Average the two middle elements. Adding `31` gives `[26, 26, 28, 29, 30, 31, 32, 109]` ($n=8$), so the median is $\frac{29 + 30}{2} = \mathbf{29.5}$.
        
3. **Mode:** The most frequently occurring value in the dataset. A dataset can be unimodal, bimodal, or multimodal. For large continuous or grouped datasets, the **modal class** (the histogram bin with the highest frequency) is more informative than a single value.
    

Comparing the **mean**, **median**, and **mode** reveals the **skewness** (asymmetry) of a distribution:

|   |   |   |   |
|---|---|---|---|
|**Distribution Shape**|**Visual Tail Direction**|**Ordering of Central Measures**|**Why It Happens**|
|**Symmetrical**|Balanced left and right|$\text{Mean} = \text{Median} = \text{Mode}$|Values cluster evenly around a single central peak.|
|**Positively Skewed**|Long tail to the **right**|$\text{Mode} < \text{Median} < \text{Mean}$|Extreme high values pull the arithmetic mean upward.|
|**Negatively Skewed**|Long tail to the **left**|$\text{Mean} < \text{Median} < \text{Mode}$|Extreme low values pull the arithmetic mean downward.|

### 3.3. Measures of Variability

Two datasets can share the exact same mean yet behave completely differently—one tightly clustered around the average, the other wildly dispersed. **Measures of variability** quantify this spread:

1. **Range:** $\text{Range} = \max(x) - \min(x)$. Easy to compute, but ignores how data is distributed between the two extremes.
    
2. **Variance:** Measures the average squared deviation from the mean across all observations:
    
    - **Population variance:** $\sigma^2 = \frac{\sum_{i=1}^{N} (x_i - \mu)^2}{N}$  
        
    - **Sample variance:** $s^2 = \frac{\sum_{i=1}^{n} (x_i - \bar{x})^2}{n - 1}$ (dividing by $n - 1$ provides an unbiased sample estimate).
        
3. **Standard Deviation:** The square root of variance, restoring the original measurement units:
    
    - **Sample standard deviation:** $s = \sqrt{s^2}$, **Population standard deviation:** $\sigma = \sqrt{\sigma^2}$.
        
4. **Coefficient of Variation (**$CV$**):** Expresses standard deviation relative to the mean, allowing fair comparison of dispersion across variables with different units or scales:
    
    $$CV_{\text{sample}} = \frac{s}{\bar{x}}, \qquad CV_{\text{population}} = \frac{\sigma}{\mu}$$

### 3.4. Percentiles, Quartiles, IQR, and Box Plots

When distributions are skewed, standard deviation can be distorted by extremes. **Measures of relative standing** describe position using sorted ranks:

- **Percentile (**$P_p$**):** The value below which at most $p\%$ of observations fall (and above which at most $(100 - p)\%$ fall). Common benchmarks include the **first decile** ($P_{10}$), **first/lower quartile** ($Q_1 = P_{25}$), **second/middle quartile (median)** ($Q_2 = P_{50}$), **third/upper quartile** ($Q_3 = P_{75}$), and **ninth decile** ($P_{90}$).
    
- **Percentile Location Formula:** Given $n$ sorted observations, the position $L_P$ of the $P$-th percentile is:
    
    $$L_P = (n + 1)\frac{P}{100}$$
    
    If $L_P$ is a decimal (e.g., `3.5`), interpolate halfway between the 3rd and 4th sorted values.
    

> [!example] Step-by-Step Percentile & Quartile Calculation Given 13 measurements: `{30, 33, 30, 35, 30, 31, 34, 33, 27, 29, 28, 35, 37}`:
> 
> 1. **Sort ascending:** `27, 28, 29, 30, 30, 30, 31, 33, 33, 34, 35, 35, 37` ($n = 13$).
>     
> 2. $Q_1$ **(**$P_{25}$**):** $L_{25} = (13 + 1)\frac{25}{100} = 3.5 \implies \frac{29 + 30}{2} = \mathbf{29.5}$.
>     
> 3. $Q_2$ **(**$P_{50}$**):** $L_{50} = (13 + 1)\frac{50}{100} = 7 \implies$ 7th value = $\mathbf{31}$.
>     
> 4. $Q_3$ **(**$P_{75}$**):** $L_{75} = (13 + 1)\frac{75}{100} = 10.5 \implies \frac{34 + 35}{2} = \mathbf{34.5}$.
>     

- **Interquartile Range (**$\text{IQR}$**):** Measures the spread of the middle 50% of the data:
    
    $$\text{IQR} = Q_3 - Q_1$$
- **Box Plot (Five-Number Summary):** A visual summary displaying the **smallest measurement (**$S$**)**, $Q_1$, $Q_2$, $Q_3$, and **largest measurement (**$L$**)**. The central box spans from $Q_1$ to $Q_3$ (containing 50% of the data), with a vertical line at $Q_2$.
    

```
import pandas as pd
import matplotlib.pyplot as plt
from statistics import quantiles

data_list = [30, 33, 30, 35, 30, 31, 34, 33, 27, 29, 28, 35, 37]

# Python statistics.quantiles (with n=100 cuts into 99 percentile points)
q1 = quantiles(data_list, n=100)[24]  # 29.5
q2 = quantiles(data_list, n=100)[49]  # 31.0
q3 = quantiles(data_list, n=100)[74]  # 34.5

# Pandas DataFrame quantile and Matplotlib boxplot
df = pd.DataFrame({'scores': data_list})
print("Median via Pandas:", df['scores'].quantile(0.5))  # 31.0

plt.figure(figsize=(6, 4))
plt.boxplot(df['scores'])
plt.title("Box Plot of Scores")
plt.show()

```

## 4. Data Cleaning

With descriptive tools in hand, we can systematically repair three major defects in raw data: missing values, outliers/noise, and relational inconsistencies.

### 4.1. Handling Missing Data

When columns contain `NaN` or null entries, deleting entire rows can discard valuable information. Common **imputation** strategies replace missing entries with representative summary statistics:

- **Numeric variables:** Replace missing values with the column **mean** (for symmetric distributions) or **median** (for skewed distributions with outliers).
    
- **Categorical variables:** Replace missing values with the **mode** (most frequent category).
    

### 4.2. Detecting Outliers and Reducing Noise

**Outliers** are observations that deviate markedly from the general behavior of the dataset. Because extreme noise can skew regressions and clustering centroids, analysts detect outliers using statistical distributions, distance, density, or deviation, and filter them via two standard rules:

#### Method 1: IQR Fences (Non-Parametric / Any Distribution)

Using the quartiles from a box plot, we construct lower and upper **fences**. Any point falling outside these fences is flagged as an outlier:

$$\text{Lower Fence} = Q_1 - 1.5 \times \text{IQR}, \qquad \text{Upper Fence} = Q_3 + 1.5 \times \text{IQR}$$

_Example (Daily Petrol Station Customers):_ Given $S = 410$, $Q_1 = 530$, $Q_2 = 560$, $Q_3 = 590$, and $L = 700$:

- $\text{IQR} = 590 - 530 = 60$.
    
- $\text{Lower Fence} = 530 - 1.5(60) = \mathbf{440}$, $\text{Upper Fence} = 590 + 1.5(60) = \mathbf{680}$.
    
- Since $S = 410 < 440$ and $L = 700 > 680$, both extreme endpoints fall outside `{440, 680}` and are flagged as outliers.
    

#### Method 2: Empirical Rule & Z-Score Filtering (Normal / Mound-Shaped Distributions)

If a dataset follows a symmetric, bell-shaped (**normal**) distribution with mean $\mu$ and standard deviation $\sigma$, the **Empirical Rule (68–95–99.7 Rule)** dictates how data concentrates around the center:

- $(\mu - \sigma, \mu + \sigma)$ contains approximately **68%** of measurements ($34.13\%$ on each side).
    
- $(\mu - 2\sigma, \mu + 2\sigma)$ contains approximately **95%** of measurements ($34.13\% + 13.59\% = 47.72\%$ on each side).
    
- $(\mu - 3\sigma, \mu + 3\sigma)$ contains approximately **99.7%** of measurements (virtually all data; points beyond $\pm 3\sigma$ have only a $0.13\%$ tail probability on each side).
    

```
import numpy as np
from scipy import stats

data = np.arange(2, 9, 0.1)

# Filter observations within 1 standard deviation of the mean
upper = data.mean() + data.std()
lower = data.mean() - data.std()
filtered_data = data[np.where((data > lower) & (data < upper))]

# Convert raw values to standard Z-scores (mean = 0, std = 1)
data_zscore = stats.zscore(data)
print("Z-score mean:", round(data_zscore.mean(), 4), "std:", round(data_zscore.std(), 4))

```

### 4.3. Resolving Inconsistent Data

**Inconsistent data** occurs when identical real-world entities are recorded differently across records or tables, or when relational integrity breaks down:

- **Naming/Format Discrepancies:** Recording `"CBM Inc."` in one file and `"CBM Incorporated"` in another.
    
- **Foreign Key Violations:** In relational databases, a child table (such as `PART` with `Supplier_Number`) references the **Primary Key** of a parent table (`SUPPLIER`). If a record in `PART` references a `Supplier_Number` that does not exist in `SUPPLIER`, the table violates **foreign key constraints** and must be reconciled before joining tables.
    

## 5. Data Transformation and Discretization

Even after missing values and outliers are removed, raw features often cannot be fed directly into distance-based algorithms (like K-Means clustering or K-Nearest Neighbors) because variables with large numeric ranges dominate variables with small ranges.

### 5.1. Feature Normalization (Scaling)

**Normalization** scales numeric attributes onto a uniform range so all features contribute fairly:

1. **Min-Max Normalization:** Linearly maps original values $x$ into a fixed interval $[0, 1]$ (or a custom range $[\text{new\_min}, \text{new\_max}]$):
    
    $$x' = \frac{x - \min(x)}{\max(x) - \min(x)}$$
    - **Watch out:** Because Min-Max relies strictly on $\min(x)$ and $\max(x)$, a single uncleaned outlier will compress all normal values into a tiny sliver of $[0, 1]$.
        
2. **Z-Score Normalization (Standardization):** Centers the data at mean $0$ with standard deviation $1$, measuring how many standard deviations each point $x$ lies from the mean $\mu$:
    
    $$z = \frac{x - \mu}{\sigma}$$
    - **Advantage:** Much more resilient to outliers than Min-Max scaling and preserves the shape of the original distribution.
        

### 5.2. Feature Construction

**Feature construction** (feature engineering) creates new, higher-signal attributes from existing raw columns—for example, computing `Profit_Margin = (Revenue - Cost) / Revenue` or `RFM` (Recency, Frequency, Monetary) scores from raw timestamps and invoice amounts. Derived features help verify data accuracy, expose hidden relationships between attributes, and improve model performance.

### 5.3. Data Discretization

**Data discretization** reduces the number of distinct values in a **continuous attribute** by partitioning its domain into finite **intervals** and replacing raw numbers with discrete **labels** (e.g., turning exact ages `22, 35, 67` into `Youth, Adult, Senior`). Discretization can be applied hierarchically across multiple resolutions (concept hierarchies) using methods such as:

- **Binning:** Partitioning sorted values into equal-width bins (uniform interval size) or equal-frequency bins (equal number of records per bin), and smoothing values by bin mean, median, or boundaries.
    
- **Cluster Analysis:** Using clustering algorithms (such as K-Means) to group continuous data points into natural density-based clusters, then assigning each cluster a discrete label.
    

## 6. Putting It All Together

Let us run an end-to-end preprocessing pipeline on **FreshMart's** raw store transaction table—diagnosing statistics, cleaning missing values and IQR outliers, normalizing features with both Min-Max and Z-score formulas, constructing a new feature, and discretizing spend into customer tiers:

```
import numpy as np
import pandas as pd
from scipy import stats

# 1. Raw FreshMart customer table with missing values, an outlier, and inconsistent strings
raw_df = pd.DataFrame({
    'Customer_ID': [101, 102, 103, 104, 105, 106, 107],
    'Branch': ['HN', 'hanoi', 'HN', 'DN', 'DN', 'HN', 'DN'],
    'Visits': [5, 12, np.nan, 8, 10, 6, 9],
    'Annual_Spend': [420.0, 580.0, 510.0, 490.0, 550.0, 530.0, 4800.0]  # 4800 is an outlier
})

# 2. Data Cleaning: Standardize branch labels & impute missing Visits with median
raw_df['Branch'] = raw_df['Branch'].str.upper().replace({'HANOI': 'HN'})
raw_df['Visits'] = raw_df['Visits'].fillna(raw_df['Visits'].median())

# 3. Outlier Detection via IQR Fences on Annual_Spend
Q1 = raw_df['Annual_Spend'].quantile(0.25)
Q3 = raw_df['Annual_Spend'].quantile(0.75)
IQR = Q3 - Q1
lower_fence = Q1 - 1.5 * IQR
upper_fence = Q3 + 1.5 * IQR

clean_df = raw_df[(raw_df['Annual_Spend'] >= lower_fence) &
                    (raw_df['Annual_Spend'] <= upper_fence)].copy()

# 4. Feature Construction: Average Spend per Visit
clean_df['Spend_Per_Visit'] = (clean_df['Annual_Spend'] / clean_df['Visits']).round(2)

# 5. Normalization: Min-Max and Z-Score on Annual_Spend
s_min, s_max = clean_df['Annual_Spend'].min(), clean_df['Annual_Spend'].max()
clean_df['Spend_MinMax'] = ((clean_df['Annual_Spend'] - s_min) / (s_max - s_min)).round(3)
clean_df['Spend_Zscore'] = stats.zscore(clean_df['Annual_Spend']).round(3)

# 6. Discretization: Binning Annual_Spend into 3 equal-width tiers
clean_df['Spend_Tier'] = pd.cut(clean_df['Annual_Spend'],
                                bins=3,
                                labels=['Low', 'Medium', 'High'])

print(clean_df)

```

**Expected Output:**

|   |   |   |   |   |   |   |   |   |
|---|---|---|---|---|---|---|---|---|
||**Customer_ID**|**Branch**|**Visits**|**Annual_Spend**|**Spend_Per_Visit**|**Spend_MinMax**|**Spend_Zscore**|**Spend_Tier**|
|**0**|101|HN|5.0|420.0|84.00|0.000|-1.872|Low|
|**1**|102|HN|12.0|580.0|48.33|1.000|1.317|High|
|**2**|103|HN|8.5|510.0|60.00|0.562|-0.078|Medium|
|**3**|104|DN|8.0|490.0|61.25|0.438|-0.476|Medium|
|**4**|105|DN|10.0|550.0|55.00|0.812|0.719|High|
|**5**|106|HN|6.0|530.0|88.33|0.688|0.320|High|

Notice how removing Customer `107` (`$4,800` outlier) prevents `Spend_MinMax` from squeezing all normal customers into `[0.00, 0.04]`, producing a balanced feature set ready for downstream data visualization and predictive modeling.

> [!note] Sources and scope
> 
> - **Primary source:** _Lecture 4: Data Preprocessing_ (`Lecture 4-Data preprocessing-SV-new-2026.pdf`, Python for Data Analysis course).
>     
> - **Additional sources:** Han, J., Kamber, M., & Pei, J. (2011), _Data Mining: Concepts and Techniques_ (3rd ed.), Chapter 2 & Chapter 3 (referenced directly in the source slides).
>     
> - **Limitations:** The source slides introduced binning and cluster analysis conceptually under Section 4.5 without specific Python code snippets; `pd.cut()` is demonstrated in Section 6 as the standard Pandas implementation of equal-width binning.
>