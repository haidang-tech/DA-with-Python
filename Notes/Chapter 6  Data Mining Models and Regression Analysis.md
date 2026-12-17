> [!abstract] Chapter overview **Central question:** How do we transition from testing hypotheses about group differences to discovering hidden structural patterns in unlabeled data and building predictive mathematical models for continuous and binary outcomes? **You should already know:** Hypothesis testing ($t$-tests and ANOVA $F$-tests), variance partitioning ($\text{SST}$, $p$-values, confidence intervals), data normalization/standardization, and Pandas/NumPy data manipulation from Chapters 4 and 5. **By the end, you can:**
> 
> - Distinguish between **Knowledge Discovery** (unsupervised pattern mining) and **Prediction** (supervised learning) tasks in data mining.
>     
> - Mine frequent itemsets and strong association rules ($A \Rightarrow B$) using **Support**, **Confidence**, **Lift**, and the **Apriori algorithm** (`mlxtend`).
>     
> - Partition unlabeled numerical records into cohesive groups using **K-Means Clustering** (`scikit-learn`), including feature scaling to prevent unit domination.
>     
> - Construct and interpret **Decision Tree** classifiers using **Information Gain** (ID3), **Gain Ratio** (C4.5), and **Gini Index** (CART).
>     
> - Fit, evaluate, and diagnose **Simple and Multiple Linear Regression** models (`statsmodels` OLS) using $R^2$, Adjusted $R^2$, $\text{RMSE}$, $t$-tests, $F$-tests, and correlation matrices for multicollinearity.
>     
> - Model binary classification probabilities using **Logistic Regression** (`scikit-learn`) via the **Sigmoid function** and log-loss optimization.
>     

## 1. The Big Picture

In Chapter 5, we used statistical inference to test whether **FreshMart's** store branches or production machines differed significantly in average performance. However, modern analytics goes beyond testing pre-defined group differences—we want to **discover unknown patterns** hidden inside millions of receipts and **predict future outcomes** (such as customer purchase likelihood, employee salary, or store revenue) from historical attributes.

Data mining methods divide naturally into two major paradigms based on whether a target outcome variable ($Y$) is known during training:

```mermaid
flowchart TD
    DM[Data Mining Methods] --> KD[Knowledge Discovery<br/>Unsupervised: No Target Label Y]
    DM --> PR[Prediction<br/>Supervised: Known Target Label Y]

    KD --> AR[Association Rules<br/>Market Basket Analysis / Apriori]
    KD --> CL[Clustering<br/>K-Means Partitioning]
    KD --> VI[Visualization & Deviation Detection]

    PR --> RG[Regression<br/>Continuous Target Y]
    PR --> CF[Classification<br/>Discrete / Categorical Target Y]

    RG --> LR[Simple & Multiple Linear Regression<br/>OLS Estimation]
    CF --> DT[Decision Trees<br/>Entropy / Gain Ratio / Gini]
    CF --> LG[Logistic Regression<br/>Sigmoid Probability & Threshold]
```

This chapter brings together both paradigms across five core analytical pillars:

1. **Association Rule Mining (Lecture 6.1.1):** Discovering co-occurring products in transaction baskets using Support, Confidence, Lift, and the Apriori algorithm.
    
2. **Clustering Analysis (Lecture 6.1.2):** Grouping unlabeled numerical records by geometric similarity using K-Means and feature scaling.
    
3. **Decision Tree Classification (Lecture 6.1.3):** Building interpretable `if-then` classification trees by recursively splitting attributes on Entropy/Information Gain, Gain Ratio, or Gini Index.
    
4. **Simple & Multiple Linear Regression (Lecture 6.2):** Modeling continuous response variables via Ordinary Least Squares ($\text{OLS}$), evaluating fit ($R^2$, $\text{RMSE}$), testing slope significance ($t$ and $F$ tests), and resolving multicollinearity.
    
5. **Logistic Regression (Lecture 6.2):** Mapping linear combinations of predictors through the Sigmoid function to predict binary class probabilities.
    

## 2. Unsupervised Learning: Knowledge Discovery

Unsupervised methods analyze input features without a pre-assigned target label, uncovering natural co-occurrences or geometric groupings in the data.

### 2.1. Association Rule Mining (Market Basket Analysis)

#### Core Problem and Definitions

Market basket analysis answers a classic retail question: _"Which items are frequently purchased together by customers in a single transaction?"_ Retailers use these insights to optimize store layouts, bundle products, and design targeted promotions.

Let $I = \{I_1, I_2, \dots, I_n\}$ be the set of all distinct items, and $D$ be a database of $N$ transactions where each transaction $T \subseteq I$ has a unique identifier ($\text{TID}$). An **association rule** is an implication of the form:

$$A \Rightarrow B, \qquad \text{where } A \subset I,\; B \subset I,\; \text{and } A \cap B = \emptyset$$

Here, $A$ is the **antecedent** (left-hand side) and $B$ is the **consequent** (right-hand side). A set containing $k$ items is called a $k$**-itemset**, and its **support count** $n(A)$ is the number of transactions containing $A$.

#### Evaluation Metrics: Support, Confidence, and Lift

To filter out coincidental pairings, we evaluate rules against three standard metrics:

|   |   |   |   |
|---|---|---|---|
|**Metric**|**Formula**|**Probability Interpretation**|**Role in Mining**|
|**Support**|$\text{support}(A \Rightarrow B) = \dfrac{n(A \cup B)}{N}$|$P(A \cup B)$ — Fraction of all transactions containing both $A$ and $B$.|Filters out rare itemsets via threshold `min_sup`.|
|**Confidence**|$\text{confidence}(A \Rightarrow B) = \dfrac{n(A \cup B)}{n(A)}$|$P(B \mid A)$ — Fraction of transactions with $A$ that also contain $B$.|Measures rule reliability via threshold `min_conf`.|
|**Lift**|$\text{lift}(A \Rightarrow B) = \dfrac{\text{confidence}(A \Rightarrow B)}{\text{support}(B)}$|$\dfrac{P(A \cup B)}{P(A)P(B)}$ — Ratio of observed co-occurrence to expected independence.|$\text{Lift} > 1$: positive association; $= 1$: independent; $< 1$: negative association.|

Rules that simultaneously satisfy $\text{support} \ge \text{min\_sup}$ and $\text{confidence} \ge \text{min\_conf}$ are called **strong association rules**.

#### The Apriori Algorithm

Mining association rules follows a two-step process: (1) find all **frequent itemsets** ($L_k$) whose support meets `min_sup`, and (2) generate strong rules from those frequent itemsets. Because an itemset of length $100$ contains $\sum_{k=1}^{100} \binom{100}{k} = 2^{100} - 1$ non-empty subsets, brute-force enumeration is computationally impossible.

Introduced by R. Agrawal and R. Srikant (1994), the **Apriori algorithm** solves this using the **Apriori property** (anti-monotonicity): _All non-empty subsets of a frequent itemset must also be frequent._ Equivalently, if an itemset is infrequent, none of its supersets can ever be frequent and can be pruned immediately.

- **Iterative Level-Wise Workflow:**
    
    1. **Scan** $D$ to count 1-itemset candidates ($C_1$) and retain those meeting `min_sup_count` to form $L_1$.
        
    2. **Join Step:** Generate candidate $k$-itemsets ($C_k$) by self-joining $L_{k-1}$ itemsets that share their first $k-2$ items.
        
    3. **Prune Step:** Eliminate any candidate in $C_k$ that has an infrequent $(k-1)$-subset not present in $L_{k-1}$.
        
    4. **Scan** $D$ to count surviving candidates in $C_k$ and filter by `min_sup_count` to obtain $L_k$. Repeat until $L_k = \emptyset$.
        

> [!example] Worked Example 1: Step-by-Step Apriori Execution & Rule Generation Consider $N = 9$ transactions (`T100` to `T900`) over items `{I1, I2, I3, I4, I5}` with `min_sup_count = 2` ($\text{min\_sup} = 2/9 \approx 22.2\%$) and `min_conf = 50%`:
> 
> - **Pass 1 (**$L_1$**):** Counts are `{I1}: 6, {I2}: 7, {I3}: 6, {I4}: 2, {I5}: 2`. All 5 meet `min_sup_count = 2`.
>     
> - **Pass 2 (**$L_2$**):** Scanning $D$ for pairs yields 6 frequent 2-itemsets: `{I1, I2}: 4`, `{I1, I3}: 4`, `{I1, I5}: 2`, `{I2, I3}: 4`, `{I2, I4}: 2`, `{I2, I5}: 2`. (Pairs like `{I1, I4}: 1` and `{I3, I4}: 0` are dropped.)
>     
> - **Pass 3 (**$L_3$**):** Joining and pruning leaves only two candidates, both surviving: $L_3 = \{\{I1, I2, I3\}: 2,\; \{I1, I2, I5\}: 2\}$.
>     
> - **Generating Rules from** $l = \{I1, I2, I5\}$ **(**$\text{count} = 2$**):**
>     
>     - $I1 \land I2 \Rightarrow I5$: $\text{conf} = 2 / n(\{I1, I2\}) = 2/4 = 50\%$ (**Keep**)
>         
>     - $I1 \land I5 \Rightarrow I2$: $\text{conf} = 2 / n(\{I1, I5\}) = 2/2 = 100\%$ (**Keep**)
>         
>     - $I2 \land I5 \Rightarrow I1$: $\text{conf} = 2 / n(\{I2, I5\}) = 2/2 = 100\%$ (**Keep**)
>         
>     - $I5 \Rightarrow I1 \land I2$: $\text{conf} = 2 / n(\{I5\}) = 2/2 = 100\%$ (**Keep**)
>         
>     - $I1 \Rightarrow I2 \land I5$: $\text{conf} = 2 / 6 = 33.3\%$ (Discard, $< 50\%$)
>         
>     - $I2 \Rightarrow I1 \land I5$: $\text{conf} = 2 / 7 = 28.6\%$ (Discard, $< 50\%$)
>         

#### Python Implementation (`mlxtend`)

```
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

dataset = [
    ['I1', 'I2', 'I5'], ['I2', 'I4'], ['I2', 'I3'],
    ['I1', 'I2', 'I4'], ['I1', 'I3'], ['I2', 'I3'],
    ['I1', 'I3'], ['I1', 'I2', 'I3', 'I5'], ['I1', 'I2', 'I3']
]

# 1. One-hot encode transactions into a Boolean DataFrame
te = TransactionEncoder()
df_encoded = pd.DataFrame(te.fit(dataset).transform(dataset), columns=te.columns_)

# 2. Mine frequent itemsets with min_support = 0.2
frequent_itemsets = apriori(df_encoded, min_support=0.2, use_colnames=True)

# 3. Generate strong association rules with min_confidence = 0.5
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.5)
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']])
```

### 2.2. Clustering Analysis (K-Means Algorithm)

**Clustering** partitions a set of unlabeled records—each represented as a point in an $n$-dimensional numerical attribute space—into $K$ groups such that:

- Every record belongs to exactly one cluster, and every cluster contains at least one record.
    
- **High intra-cluster similarity:** Records within the same cluster are close together.
    
- **Low inter-cluster similarity:** Records in different clusters are well separated.
    

#### The K-Means Algorithm

K-Means is a partitional, squared-error clustering algorithm that measures proximity between points $p(p_1, p_2, \dots, p_n)$ and $q(q_1, q_2, \dots, q_n)$ using **Euclidean distance**:

$$d(p, q) = \sqrt{\sum_{j=1}^{n} (p_j - q_j)^2}$$

**Iterative Steps:**

1. Choose the desired number of clusters $K$.
    
2. Initialize $K$ points as the initial **centroids** ($c_1, c_2, \dots, c_K$).
    
3. **Assignment Step:** Assign each data point to the cluster whose centroid has the minimum Euclidean distance.
    
4. **Update Step:** Recompute each cluster's centroid as the coordinate-wise arithmetic mean of all points currently assigned to that cluster.
    
5. Repeat Steps 3 and 4 until no data point changes cluster membership (convergence).
    

> [!example] Worked Example 2: Tracing K-Means by Hand ($K = 2$) Given 4 two-dimensional points $A(1, 1)$, $B(2, 1)$, $C(4, 3)$, and $D(5, 4)$ with $K = 2$:
> 
> - **Initialization:** Set $c_1 = A(1, 1)$ (Cluster 1) and $c_2 = B(2, 1)$ (Cluster 2).
>     
> - **Iteration 1 (Assignment):**
>     
>     - $d(C, c_1) = \sqrt{(4-1)^2 + (3-1)^2} = 3.61 > d(C, c_2) = \sqrt{(4-2)^2 + (3-1)^2} = 2.83 \implies C \in \text{Cluster 2}$.
>         
>     - $d(D, c_1) = 5.00 > d(D, c_2) = 4.24 \implies D \in \text{Cluster 2}$.
>         
>     - Current clusters: $G_1 = \{A\}$, $G_2 = \{B, C, D\}$.
>         
> - **Iteration 2 (Update Centroids & Reassign):**
>     
>     - $c_1 = (1, 1)$, $\quad c_2 = \left(\frac{2+4+5}{3},\; \frac{1+3+4}{3}\right) = (3.67, 2.67)$.
>         
>     - Recomputing distances: $d(B, c_1) = 1.00 < d(B, c_2) = 2.36$, so $B$ switches to Cluster 1! Now $G_1 = \{A, B\}$ and $G_2 = \{C, D\}$.
>         
> - **Iteration 3 (Update Centroids & Convergence):**
>     
>     - $c_1 = \left(\frac{1+2}{2}, \frac{1+1}{2}\right) = (1.5, 1.0)$, $\quad c_2 = \left(\frac{4+5}{2}, \frac{3+4}{2}\right) = (4.5, 3.5)$.
>         
>     - Recomputing distances confirms $A, B \in G_1$ and $C, D \in G_2$. Membership is unchanged $\implies$ **Algorithm stops**.
>         

#### Practical Challenges & Feature Scaling

Because K-Means relies on Euclidean distance, attributes measured on large numeric scales (e.g., Weight in $\text{kg}$ from $0\text{–}100$ or Income from $1\text{–}1000$) will completely swamp attributes on small scales (e.g., Height in $\text{m}$ from $0\text{–}2$). Before running K-Means, always standardize or normalize features:

- **Z-Score Standardization (`StandardScaler`):** $z = \dfrac{x - \mu}{\sigma}$  
    
- **Min-Max Normalization:** $x_{\text{norm}} = \dfrac{x - \min(x)}{\max(x) - \min(x)}$  
    

```
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.DataFrame({
    'Item': ['A', 'B', 'C', 'D'],
    'x': [1, 2, 4, 5],
    'y': [1, 1, 3, 4]
})

# Standardize features so x and y contribute equally to Euclidean distance
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[['x', 'y']])

# Fit K-Means with K=2
kmeans = KMeans(n_clusters=2, max_iter=50, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_scaled)
print(df)
```

## 3. Supervised Classification: Decision Trees

In **supervised learning**, each training record includes both input features and a known class label. A **Decision Tree** classifies instances by starting at a **root node**, testing an attribute at each **internal node**, following the matching branch, and arriving at a **leaf node** that assigns the predicted class.

### 3.1. Top-Down Recursive Induction & Stopping Rules

Decision trees are constructed greedily from top to bottom:

1. Place all training tuples $D$ at the root node.
    
2. Select the "best" splitting attribute using a statistical impurity heuristic.
    
3. Partition $D$ along the branches of the chosen attribute and recurse on each subset.
    
4. **Stop partitioning** when: (a) all samples in a node belong to the same class, (b) no attributes remain (use majority voting), or (c) a partition has zero samples.
    

### 3.2. Attribute Selection Measures

|   |   |   |   |
|---|---|---|---|
|**Criterion (Algorithm)**|**Core Formula**|**Selection Rule**|**Bias / Limitation**|
|**Information Gain** (ID3)|$\text{Info}(D) = -\sum_{i=1}^{m} p_i \log_2(p_i)$  <br><br>  <br><br>$\text{Gain}(A) = \text{Info}(D) - \sum_{j=1}^{v} \dfrac{\lvert D_j \rvert}{\lvert D \rvert}\text{Info}(D_j)$|**Maximize** $\text{Gain}(A)$|Biased toward attributes with many distinct values (e.g., `Customer_ID`).|
|**Gain Ratio** (C4.5)|$\text{SplitInfo}_A(D) = -\sum_{j=1}^{v} \dfrac{\lvert D_j \rvert}{\lvert D \rvert}\log_2\!\left(\dfrac{\lvert D_j \rvert}{\lvert D \rvert}\right)$  <br><br>  <br><br>$\text{GainRatio}(A) = \dfrac{\text{Gain}(A)}{\text{SplitInfo}_A(D)}$|**Maximize** $\text{GainRatio}(A)$|Normalizes Information Gain, but may favor unbalanced splits where one partition is tiny.|
|**Gini Index** (CART)|$\text{Gini}(D) = 1 - \sum_{j=1}^{n} p_j^2$  <br><br>  <br><br>$\text{Gini}_A(D) = \dfrac{\lvert D_1 \rvert}{\lvert D \rvert}\text{Gini}(D_1) + \dfrac{\lvert D_2 \rvert}{\lvert D \rvert}\text{Gini}(D_2)$|**Minimize** $\text{Gini}_A(D)$ (maximize $\Delta \text{Gini}$)|Uses binary splits; biased toward multivalued attributes and struggles with many classes.|

_(For continuous attributes, sort values in ascending order and evaluate midpoints_ $(a_i + a_{i+1})/2$ _as candidate binary split thresholds_ $A \le \text{split}$ _vs._ $A > \text{split}$_.)_

> [!example] Worked Example 3: Selecting the Root Node (`buys_computer` Dataset) In a 14-row customer table ($9$ `yes`, $5$ `no`), the baseline dataset entropy is:  
> 
> $$\text{Info}(D) = -\frac{9}{14}\log_2\left(\frac{9}{14}\right) - \frac{5}{14}\log_2\left(\frac{5}{14}\right) = \mathbf{0.940}$$
> 
> Partitioning by `age` creates three branches: `<=30` ($2$ yes, $3$ no $\implies I = 0.971$), `31...40` ($4$ yes, $0$ no $\implies I = 0$), and `>40` ($3$ yes, $2$ no $\implies I = 0.971$):  
> 
> $$\text{Info}_{\text{age}}(D) = \frac{5}{14}(0.971) + \frac{4}{14}(0) + \frac{5}{14}(0.971) = 0.694 \implies \text{Gain}(\text{age}) = 0.940 - 0.694 = \mathbf{0.246}$$
> 
> Comparing against the other attributes—$\text{Gain}(\text{student}) = 0.151$, $\text{Gain}(\text{credit\_rating}) = 0.048$, and $\text{Gain}(\text{income}) = 0.029$—`age` has the highest Information Gain and becomes the root node.

#### Python Implementation (`scikit-learn`)

```
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

# Load and encode categorical attributes
computer = pd.read_csv("Buycomputer.csv")
encoder = LabelEncoder()
for col in computer.columns:
    computer[col] = encoder.fit_transform(computer[col])

X = computer.iloc[:, :4]   # age, income, student, credit_rating
y = computer.iloc[:, -1]   # buys_computer

# Train Decision Tree using Information Gain (criterion="entropy")
clf = DecisionTreeClassifier(criterion="entropy", random_state=42)
clf.fit(X, y)

# Predict class for a new encoded customer profile
prediction = clf.predict([[1, 0, 0, 1]])
print("Predicted class:", prediction)
```

## 4. Linear Regression Analysis

When our goal is to predict a **continuous numerical response variable** ($Y$) and quantify how explanatory variables ($X_1, \dots, X_k$) drive changes in $Y$, we use **Linear Regression**.

### 4.1. Simple Linear Regression & Ordinary Least Squares (OLS)

For a single predictor $X$, the population regression model is:

$$Y_i = \beta_0 + \beta_1 X_i + \varepsilon_i$$

where $\beta_0$ is the population $Y$-intercept, $\beta_1$ is the population slope, and $\varepsilon_i$ is random error. Using sample data, we estimate the sample regression line:

$$\hat{Y}_i = b_0 + b_1 X_i$$

**Ordinary Least Squares (OLS)** finds the parameter estimates $b_0$ and $b_1$ that minimize the **Error Sum of Squares (**$\text{SSE}$**)**—the sum of squared vertical residuals between observed $Y_i$ and predicted $\hat{Y}_i$:

$$\min_{b_0, b_1} \text{SSE} = \sum_{i=1}^{n} (Y_i - \hat{Y}_i)^2 = \sum_{i=1}^{n} (Y_i - b_0 - b_1 X_i)^2$$

Taking partial derivatives with respect to $b_0$ and $b_1$ and setting them to zero yields the **normal equations**:

$$\begin{cases} \sum_{i=1}^{n} Y_i = n b_0 + b_1 \sum_{i=1}^{n} X_i \\ \sum_{i=1}^{n} X_i Y_i = b_0 \sum_{i=1}^{n} X_i + b_1 \sum_{i=1}^{n} X_i^2 \end{cases}$$

### 4.2. Partitioning Variation & Goodness-of-Fit Metrics

Just like One-Way ANOVA in Chapter 5, regression decomposes total variation in $Y$ around its sample mean $\bar{Y}$ into explained and unexplained components:

$$\underbrace{\text{SST}}_{\sum (Y_i - \bar{Y})^2} = \underbrace{\text{SSR}}_{\sum (\hat{Y}_i - \bar{Y})^2} + \underbrace{\text{SSE}}_{\sum (Y_i - \hat{Y}_i)^2}$$

- **Coefficient of Determination (**$R^2$ **or** $r^2$**):** The proportion of total variation in $Y$ explained by the regression model ($0 \le R^2 \le 1$):  
    
    $$R^2 = \frac{\text{SSR}}{\text{SST}} = 1 - \frac{\text{SSE}}{\text{SST}}$$
- **Adjusted** $R^2$**:** Penalizes adding uninformative predictors in multiple regression:  
    
    $$R_{\text{adj}}^2 = 1 - \frac{(1 - R^2)(n - 1)}{n - k - 1}$$
- **Standard Error of Estimate (**$S_{YX}$**) & Root Mean Squared Error (**$\text{RMSE}$**):**  
    
    $$S_{YX} = \sqrt{\frac{\text{SSE}}{n - k - 1}}, \qquad \text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(Y_i - \hat{Y}_i)^2}$$

### 4.3. Statistical Inference About Regression Slopes

To verify that a linear relationship genuinely exists in the population rather than by sampling chance, we test:

$$H_0: \beta_1 = 0 \text{ (no linear dependency)} \qquad \text{vs.} \qquad H_1: \beta_1 \ne 0 \text{ (significant linear dependency)}$$

- **Slope** $t$**-Test:** $t = \dfrac{b_1}{S_{b_1}} \sim t_{n - k - 1}$  
    
- **Overall Model** $F$**-Test:** $F = \dfrac{\text{MSR}}{\text{MSE}} = \dfrac{\text{SSR}/k}{\text{SSE}/(n - k - 1)} \sim F_{k,\, n - k - 1}$  
    
- **Equivalence in Simple Regression (**$k=1$**):** $(t_{n-2})^2 = F_{1,\, n-2}$, and both tests produce the exact same $p$-value. Equivalently, if the $95\%$ confidence interval $b_1 \pm t_{n-2,\; \alpha/2}\, S_{b_1}$ does not contain $0$, we reject $H_0$.
    

> [!example] Worked Example 4: Produce Store Sales vs. Floor Size For $n = 7$ produce stores, OLS regression of Annual Sales ($Y$, in $\$1000$) on Store Size ($X$, in $\text{sq. ft.}$) yields:  
> 
> $$\hat{Y}_i = 1636.415 + 1.487 X_i$$
> 
> - **Slope Interpretation:** Each additional $1\text{ sq. ft.}$ of store space increases predicted annual sales by $\$1.487\text{k}$ ($\$1,487$).
>     
> - **Goodness of Fit:** $R^2 = 0.942$ ($94.2\%$ of sales variation is explained by floor area) and $S_{YX} = 611.75$.
>     
> - **Significance:** $t = 9.010$ and $F = 81.18$ ($p = 0.000281 < 0.05$), with a $95\%$ CI for $\beta_1$ of $[1.062,\; 1.911]$ (excluding $0$). We reject $H_0$ and conclude floor size significantly drives sales.
>     

### 4.4. Multiple Linear Regression & Multicollinearity

Multiple linear regression models $Y$ using $k \ge 2$ predictors:

$$Y = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \dots + \beta_k X_k + \varepsilon$$

Each partial slope $b_j$ measures the expected change in $Y$ for a one-unit increase in $X_j$ **while holding all other independent variables constant**.

#### Key Assumptions & Diagnosing Multicollinearity

1. **Normality & Independence of Errors:** Residuals $\varepsilon_i$ are normally distributed with constant variance (homoscedasticity).
    
2. **No Multicollinearity:** Independent variables should not be strongly correlated with one another. When two predictors exhibit high pairwise correlation ($\lvert r \rvert > 0.7$), it becomes impossible to isolate their individual effects—causing unstable coefficient signs and inflated $p$-values.
    

> [!example] Worked Example 5: Resolving Multicollinearity in Employee Salary Modeling Predicting employee salary (`mucluong`, in $\$1000$) from experience (`SNKN`), exam score (`baithi`), and degree (`bangcap`) across $n = 20$ employees initially gives $R^2 = 0.847$, but `bangcap` appears statistically insignificant ($p = 0.268$).
> 
> - **Diagnosis:** Checking `X.corr()` reveals a correlation of $r = 0.7717 > 0.7$ between `SNKN` and `bangcap` (multicollinearity!).
>     
> - **Remediation:** Dropping the redundant `bangcap` predictor yields a clean, parsimonious model:  
>     
>     $$\widehat{\text{Salary}} = 3.1739 + 1.4039 \cdot \text{SNKN} + 0.2509 \cdot \text{baithi}$$
>     
>     Now both predictors are highly significant (`SNKN`: $p < 0.001$; `baithi`: $p = 0.005$), the overall model $F$-statistic jumps from $29.48$ to $42.76$, and prediction error is $\text{RMSE} = 2.23$.
>     

```
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error

data = pd.read_csv("hoiqui.csv")
X = data[['SNKN', 'baithi', 'bangcap']]
y = data['mucluong']

# 1. Check correlation matrix for multicollinearity (|r| > 0.7)
print(X.corr())

# 2. Drop collinear variable 'bangcap' and fit OLS with intercept
X_clean = sm.add_constant(data[['SNKN', 'baithi']])
model = sm.OLS(y, X_clean).fit()
print(model.summary())

# 3. Evaluate RMSE and predict for a new employee (SNKN=7, baithi=85)
y_pred = model.predict(X_clean)
rmse = np.sqrt(mean_squared_error(y, y_pred))
print(f"RMSE: {rmse:.4f}")
print("Predicted Salary:", model.predict([1, 7, 85])[0])  # 34.3277
```

## 5. Binary Classification: Logistic Regression

When the target variable $Y$ is **discrete and binary** ($Y \in \{0, 1\}$, e.g., `Passed_exam`: Yes/No), standard linear regression is unsuitable because its predictions $\hat{Y} \in (-\infty, +\infty)$ can fall outside valid probability bounds $[0, 1]$.

### 5.1. The Sigmoid Function & Decision Threshold

**Logistic Regression** first computes a linear combination $z = b_0 + b_1 x_1 + \dots + b_n x_n$ and passes it through the **Sigmoid (logistic) function** $\phi(z)$ to squash any real number into a valid probability between $0$ and $1$:

$$P(Y = 1 \mid \mathbf{x}) = \phi(z) = \frac{1}{1 + e^{-z}} = \frac{1}{1 + \exp\big(-(b_0 + b_1 x_1 + \dots + b_n x_n)\big)}$$

To convert the predicted probability $\hat{p} = P(Y = 1 \mid \mathbf{x})$ into a discrete class label $\hat{y} \in \{0, 1\}$, we apply a **classification threshold** (typically $0.5$):

$$\hat{y} = \begin{cases} 1 \text{ (positive class)} & \text{if } \phi(z) \ge 0.5 \quad (\text{i.e., } z \ge 0) \\ 0 \text{ (negative class)} & \text{if } \phi(z) < 0.5 \quad (\text{i.e., } z < 0) \end{cases}$$

### 5.2. Log-Loss Objective Function

Unlike OLS linear regression (which minimizes squared residuals), Logistic Regression estimates coefficients $b_0, b_1, \dots, b_n$ by maximizing log-likelihood—equivalently, minimizing **Binary Cross-Entropy (Log-Loss)**:

$$\mathcal{L}(\mathbf{b}) = -\frac{1}{n} \sum_{i=1}^{n} \Big[ y_i \log(\hat{y}_i) + (1 - y_i)\log(1 - \hat{y}_i) \Big]$$

## 6. Putting It All Together

Below is the complete Python implementation fitting a binary Logistic Regression classifier, inspecting predicted probabilities via `predict_proba()`, extracting learned model parameters, and classifying unseen test points:

```
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

# 1. Training data: 1D feature reshaped to 2D column matrix (10, 1)
X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).reshape(-1, 1)
y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])

# 2. Fit Logistic Regression model
model = LogisticRegression()
model.fit(X, y)

# 3. Inspect learned parameters: P(y=1|x) = 1 / (1 + exp(-(b0 + b1*x)))
print("Slope (coef):", model.coef_)             # [[1.18107562]]
print("Intercept:   ", model.intercept_)        # [-5.30721006]

# 4. Evaluate training predictions and class-1 probabilities
results_df = pd.DataFrame({
    "X": X.flatten(),
    "y_pred": model.predict(X),
    "Prob(y=1)": model.predict_proba(X)[:, 1]
})
print(results_df.to_string(index=False))

# 5. Predict on new unseen observations: x = 2 and x = 13
X_new = np.array([[2], [13]])
print("New probabilities:", model.predict_proba(X_new)[:, 1])  # [0.04997, 0.99996]
print("New class labels: ", model.predict(X_new))            # [0, 1]
```

> [!note] Sources and scope
> 
> - **Primary sources:** _Lecture 6.1: Data Mining Models_ (`Lecture 6.1.pdf`) and _Lecture 6.2: Linear & Logistic Regression_ (`Lecture 6.2.pdf`), _Python for Data Analysis_ course.
>     
> - **Scope & limitations:** Lecture 6.1 introduces the broader data mining taxonomy (including Visualization, Deviation Detection, Hierarchical Clustering, and Alternative Partitioning methods) but focuses its mathematical algorithms and Python labs on Apriori Association Rules, K-Means Clustering, and Decision Trees. Lecture 6.2 covers Simple/Multiple OLS Linear Regression and Binary Logistic Regression; advanced regularization (Ridge/Lasso) and multiclass extensions are outside the scope of these slides.
>