> [!abstract] Chapter overview **Central question:** How do we use finite, noisy samples to rigorously test claims about population parameters and compare performance across two or more groups without being fooled by random sampling variation? **You should already know:** Descriptive statistics (sample/population mean, variance, standard deviation), normal distribution properties (Z-scores), and basic Pandas `DataFrame` / NumPy array operations from Chapter 4. **By the end, you can:**
> 
> - Apply the Central Limit Theorem (CLT) to select the appropriate one-sample test statistic ($Z$ vs. $t$) for population means and proportions.
>     
> - Formulate null ($H_0$) and alternative ($H_1$) hypotheses, define rejection regions for one-tailed and two-tailed tests, and make statistical decisions using both the **critical value** and $p$**-value** approaches (and verify them via confidence intervals).
>     
> - Conduct two-sample hypothesis tests for independent samples (Independent-Samples $Z$-test and Pooled-Variance $t$-test) and distinguish independent vs. paired designs.
>     
> - Execute One-Way Analysis of Variance (**ANOVA** $F$-test) to compare three or more population means, and pinpoint specific differing pairs using **Tukey's Honest Significant Difference (HSD)** post-hoc analysis in Python.
>     

## 1. The Big Picture

In Chapter 4, we cleaned **FreshMart's** transaction data and computed descriptive statistics—for instance, finding that a sample of 25 cereal boxes averaged $372.5\text{ g}$ against a package label of $368\text{ g}$, or that average customer spend varied slightly across branches `HN`, `DN`, and `HCM`. Descriptive statistics tell us what happened _in our sample_, but business decisions require inference about the _entire population_: Is the cereal filling machine genuinely overfilling boxes, or is $+4.5\text{ g}$ just random sampling noise? Are the differences across three store branches statistically real, or coincidental?

**Hypothesis testing** provides a formal, probability-based decision framework to separate true operational signals from random sampling noise.

```mermaid
flowchart TD
    Q[Research / Business Question] --> P{How many populations?}
    P -->|1 Population| O1{Parameter type?}
    O1 -->|True Mean μ| M1{Population σ known?}
    M1 -->|Yes: n ≥ 30 or Normal| Z1[One-Sample Z-Test]
    M1 -->|No: use sample s| T1[One-Sample t-Test]
    O1 -->|True Proportion π| PR1[One-Sample Proportion Z-Test<br/>np ≥ 5 and n 1-p ≥ 5]

    P -->|2 Populations| D2{Sampling design?}
    D2 -->|Independent Samples| I2{Variances σ₁², σ₂² known?}
    I2 -->|Yes| Z2[Independent Two-Sample Z-Test]
    I2 -->|No, assumed equal| T2[Pooled-Variance t-Test]
    D2 -->|Related / Matched Pairs| R2[Paired-Sample Z or t-Test]

    P -->|≥ 3 Populations| A3[One-Way ANOVA F-Test]
    A3 -->|Reject H₀: Not all μᵢ equal| PH[Post-Hoc Analysis<br/>Tukey's HSD]
```

The roadmap for this chapter builds from single-population foundations to multi-group comparisons:

1. **The Central Limit Theorem & Hypothesis Testing Mechanics:** Understanding how sample means distribute, formulating $H_0$ and $H_1$, setting significance level $\alpha$, and deciding via critical values, $p$-values, or confidence intervals.
    
2. **Two-Sample Tests for Numerical Data:** Comparing two independent populations using the Pooled-Variance $t$-test (unknown equal variances) and the Independent-Sample $Z$-test (known variances).
    
3. **One-Way Analysis of Variance (ANOVA):** Partitioning total data variability into _Among-Group_ ($\text{SSA}$) and _Within-Group_ ($\text{SSW}$) components to compute the $F$-statistic across $c \ge 3$ groups.
    
4. **Post-Hoc Analysis:** Identifying exactly which group pairs differ significantly after a statistically significant ANOVA result using Tukey's HSD.
    

## 2. Fundamentals of Hypothesis Testing: One-Sample Tests

### 2.1. The Central Limit Theorem (CLT)

In practice, we rarely observe an entire population of size $N$. Instead, we draw a random sample of size $n$ and compute the sample mean $\bar{X}$. If we repeatedly drew samples of size $n$ from the same population, each sample would yield a slightly different mean ($\bar{X}_1, \bar{X}_2, \dots, \bar{X}_k$). The probability distribution of all possible sample means is called the **sampling distribution of** $\bar{X}$.

The **Central Limit Theorem (CLT)** guarantees a remarkable property: **when the sample size** $n$ **is sufficiently large (conventionally** $n \ge 30$**), the sampling distribution of the sample mean** $\bar{X}$ **is approximately normal, regardless of whether the underlying population distribution is normal, skewed, or uniform.**

For a population with mean $\mu$ and standard deviation $\sigma$, the sampling distribution of $\bar{X}$ has:  

$$\mu_{\bar{X}} = \mu, \qquad \sigma_{\bar{X}} = \frac{\sigma}{\sqrt{n}}$$

where $\sigma_{\bar{X}}$ is known as the **standard error of the mean**.

### 2.2. Choosing the One-Sample Test Statistic

Depending on the variable type (numeric vs. categorical) and whether the population standard deviation $\sigma$ is known, we standardize the sample statistic onto a reference distribution:

|   |   |   |   |   |
|---|---|---|---|---|
|**Scenario**|**Parameter Tested**|**CLT / Normality Condition**|**Test Statistic Formula**|**Reference Distribution**|
|**1 Numerical Population (**$\sigma$ **known)**|True Mean $\mu$|Population normal or $n \ge 30$|$Z = \dfrac{\bar{X} - \mu}{\sigma / \sqrt{n}}$|Standard Normal $N(0, 1)$|
|**1 Numerical Population (**$\sigma$ **unknown)**|True Mean $\mu$|Population normal or $n \ge 30$|$t = \dfrac{\bar{X} - \mu}{s / \sqrt{n}}$|Student's $t$ with $\text{df} = n - 1$|
|**1 Categorical Population**|True Proportion $\pi$|$n p_s \ge 5$ and $n(1 - p_s) \ge 5$|$Z = \dfrac{p_s - \pi}{\sqrt{\dfrac{\pi(1 - \pi)}{n}}}$|Standard Normal $N(0, 1)$|

_(Note:_ $s$ _denotes the sample standard deviation and_ $p_s$ _denotes the sample proportion.)_

### 2.3. Hypotheses, Significance Level ($\alpha$), and Tail Directions

Every hypothesis test pits two competing statements against each other:

- **Null Hypothesis (**$H_0$**):** The status-quo claim or baseline assumption (always contains an equality sign: $=$, $\le$, or $\ge$).
    
- **Alternative Hypothesis (**$H_1$**):** The research claim we seek evidence to support (contains $<$, $>$, or $\ne$).
    

Before collecting data, we choose a **level of significance (**$\alpha$**)**—typically $\alpha = 0.05$—which defines the maximum acceptable probability of rejecting $H_0$ when $H_0$ is actually true. The value of $\alpha$ carves out the **rejection region** (shaded area of probability $\alpha$) separated from the **nonrejection region** ($1 - \alpha$) by **critical value(s)**:

```mermaid
flowchart LR
    subgraph Left["Left-Tailed Test"]
        L1["H₀: μ ≥ μ₀<br/>H₁: μ < μ₀<br/>Rejection area α in left tail"]
    end
    subgraph Right["Right-Tailed Test"]
        R1["H₀: μ ≤ μ₀<br/>H₁: μ > μ₀<br/>Rejection area α in right tail"]
    end
    subgraph Two["Two-Tailed Test"]
        T1["H₀: μ = μ₀<br/>H₁: μ ≠ μ₀<br/>Rejection area α/2 in each tail"]
    end
```

### 2.4. The 10-Step Workflow & Decision Approaches

A complete hypothesis test follows ten disciplined steps:

1. State the null hypothesis $H_0$.
    
2. State the alternative hypothesis $H_1$.
    
3. Choose the significance level $\alpha$.
    
4. Choose the sample size $n$.
    
5. Choose the appropriate test statistic ($Z$, $t$, or $F$).
    
6. Set up the critical value(s) defining the rejection region.
    
7. Collect the sample data and compute sample summaries.
    
8. Compute the test statistic and the corresponding $p$**-value**.
    
9. Make a statistical decision (Reject $H_0$ or Do Not Reject $H_0$).
    
10. Express the conclusion in plain business or scientific language.
    

Analysts make Step 9 using either of two equivalent decision rules:

- **Option 1 — Critical Value Approach:** Compare the computed test statistic against the critical boundary. If the test statistic falls inside the rejection region, **reject** $H_0$; otherwise, **do not reject** $H_0$.
    
- **Option 2 —** $p$**-Value Approach:** The $p$**-value** (observed level of significance) is the probability of obtaining a test statistic as extreme or more extreme than the observed sample statistic, assuming $H_0$ is true.
    
    - If $\text{p-value} < \alpha$ (or $\le \alpha$), **reject** $H_0$.
        
    - If $\text{p-value} > \alpha$, **do not reject** $H_0$.
        

> [!example] Worked Example 1: One-Tailed & Two-Tailed $Z$-Tests (Cereal-O's Box Weight) A manufacturer states that a box of _Cereal-O's_ contains $\mu = 368\text{ g}$ with known population standard deviation $\sigma = 15\text{ g}$ (normally distributed). A random sample of $n = 25$ boxes yields $\bar{X} = 372.5\text{ g}$. Test at $\alpha = 0.05$.
> 
> **Case A — One-Tailed Test (Does an average box contain** _**more than**_ $368\text{ g}$**?):**
> 
> - **Hypotheses:** $H_0: \mu \le 368$ vs. $H_1: \mu > 368$ (right-tailed test).
>     
> - **Critical Value:** From the standard normal table, $P(Z \le 1.645) = 0.95 \implies Z_{\text{crit}} = +1.645$.
>     
> - **Test Statistic:**  
>     
>     $$Z = \frac{\bar{X} - \mu}{\sigma / \sqrt{n}} = \frac{372.5 - 368}{15 / \sqrt{25}} = \frac{4.5}{3} = \mathbf{1.50}$$
> - **Decision (Critical Value):** Since $1.50 < 1.645$, the test statistic falls in the nonrejection region $\implies$ **Do not reject** $H_0$.
>     
> - **Decision (**$p$**-Value):** $p\text{-value} = P(Z \ge 1.50) = 1 - 0.9332 = \mathbf{0.0668}$. Since $0.0668 \ge \alpha = 0.05$, **do not reject** $H_0$.
>     
> - **Conclusion:** There is insufficient evidence at $\alpha = 0.05$ to conclude that the true mean weight exceeds $368\text{ g}$.
>     
> 
> **Case B — Two-Tailed Test (Does an average box differ from** $368\text{ g}$**?):**
> 
> - **Hypotheses:** $H_0: \mu = 368$ vs. $H_1: \mu \ne 368$.
>     
> - **Critical Values:** Splitting $\alpha = 0.05$ into $\alpha/2 = 0.025$ per tail gives $Z_{\text{crit}} = \pm 1.96$.
>     
> - **Decision & Confidence Interval Connection:** $Z = 1.50$ lies well inside $[-1.96, +1.96]$, so we **do not reject** $H_0$. Equivalently, the 95% confidence interval for $\mu$ is:  
>     
>     $$372.5 \pm (1.96)\frac{15}{\sqrt{25}} = 372.5 \pm 5.88 \implies [366.62,\; 378.38]$$
>     
>     Because the hypothesized value $\mu_0 = 368$ lies inside $[366.62, 378.38]$, we do not reject $H_0$.
>     

### 2.5. Python Implementation: One-Sample $Z$-Test

Below is the Python workflow testing whether female students' SAT verbal scores exceed $600$ ($\sigma = 100$, $\alpha = 0.05$, $n = 20$) using both the critical-value and $p$-value methods:

```
import math
import numpy as np
import scipy.stats as stats

sample_marks = [650, 730, 510, 670, 480, 800, 690, 530, 590, 620,
                710, 670, 640, 780, 650, 490, 800, 600, 510, 700]

sample_mean = np.mean(sample_marks)
sample_size = len(sample_marks)
population_mean = 600
population_std = 100
alpha = 0.05

# 1. Compute Z test statistic
z_score = (sample_mean - population_mean) / (population_std / math.sqrt(sample_size))
print("Z statistic:", z_score)            # 1.8335757415498277

# 2. Method 1: Critical Value Approach (Right-tailed)
critical_value = stats.norm.ppf(1 - alpha)
print("Critical value:", critical_value)  # 1.6448536269514722

if z_score <= critical_value:
    print("Do not reject H0")
else:
    print("Reject H0")                    # Triggered since 1.8336 > 1.6449

# 3. Method 2: P-Value Approach (Right-tailed)
p_value = 1 - stats.norm.cdf(z_score)
print("p-value:", p_value)                # 0.033358497950542465

if p_value < alpha:
    print("Reject Null Hypothesis")       # Triggered since 0.0334 < 0.05
else:
    print("Fail to Reject Null Hypothesis")
```

## 3. Two-Sample Tests with Numerical Data

When comparing two populations (Group 1 and Group 2) with means $\mu_1$ and $\mu_2$, we first check whether the samples are **independent** (drawn separately from unrelated sources) or **related/paired** (matched pairs or before-and-after measurements on the same subjects). For independent samples, the choice of test depends on whether population variances ($\sigma_1^2, \sigma_2^2$) are known or unknown.

### 3.1. Pooled-Variance $t$-Test (Independent Samples, Variances Unknown & Equal)

When $\sigma_1^2$ and $\sigma_2^2$ are unknown, we assume both populations are normally distributed (or sample sizes $n_1, n_2$ are large) and have **equal population variances** ($\sigma_1^2 = \sigma_2^2$).

- **Hypotheses:** $H_0: \mu_1 = \mu_2$ (or $\mu_1 - \mu_2 = 0$) vs. $H_1: \mu_1 \ne \mu_2$.
    
- **Step 1 — Pooled Sample Variance (**$S_p^2$**):** Combine both sample variances weighted by their degrees of freedom:  
    
    $$S_p^2 = \frac{(n_1 - 1)S_1^2 + (n_2 - 1)S_2^2}{(n_1 - 1) + (n_2 - 1)}$$
- **Step 2 —** $t$**-Test Statistic:**  
    
    $$t = \frac{(\bar{X}_1 - \bar{X}_2) - (\mu_1 - \mu_2)}{\sqrt{S_p^2\left(\dfrac{1}{n_1} + \dfrac{1}{n_2}\right)}} \sim t_{\text{df}}, \qquad \text{df} = n_1 + n_2 - 2$$

```
from scipy import stats

group1 = [89.19, 90.95, 90.46, 93.21, 97.19, 97.04, 91.07, 92.75]
group2 = [91.50, 94.18, 92.18, 95.39, 91.79, 89.07, 94.72, 89.21]

# Two-sided pooled-variance t-test (equal_var=True)
res = stats.ttest_ind(group1, group2, equal_var=True)
print(res)  # statistic=0.3536, pvalue=0.7289, df=14.0

# Critical t-value for two-tailed alpha = 0.05 (alpha/2 = 0.025, df = 14)
t_crit = stats.t.ppf(0.025, df=14)
print("Critical t:", t_crit)  # -2.1448
```

_Interpretation:_ Because $t = 0.3536$ falls well inside $[-2.1448, +2.1448]$ and $p = 0.7289 > 0.05$, we **do not reject** $H_0$—there is no statistically significant difference between the two group means.

### 3.2. Independent-Sample $Z$-Test (Independent Samples, Variances Known)

When samples are independently drawn from normal distributions and both population variances ($\sigma_1^2, \sigma_2^2$) are known, the test statistic is a ratio of the observed difference (**Signal**) to its standard error (**Noise**):

$$Z = \frac{(\bar{X}_1 - \bar{X}_2) - (\mu_1 - \mu_2)}{\sqrt{\dfrac{\sigma_1^2}{n_1} + \dfrac{\sigma_2^2}{n_2}}} \sim N(0, 1)$$

```
import math
from scipy import stats

def z_and_p(m1, m2, sigma1, sigma2, n1, n2):
    z = (m1 - m2) / math.sqrt((sigma1**2 / n1) + (sigma2**2 / n2))
    # One-tailed p-value
    p = stats.norm.cdf(z) if z < 0 else (1 - stats.norm.cdf(z))
    print(f"Z = {z:.4f}, one-tailed p = {p:.4f}")

z_and_p(121, 112, 8, 8, 10, 10)  # Z = 2.5156, one-tailed p = 0.0059
```

## 4. One-Way Analysis of Variance (ANOVA $F$-Test)

When comparing means across **three or more populations** ($c \ge 3$), running multiple pairwise $t$-tests inflates the overall false-positive error rate. **One-Way ANOVA** tests all $c$ means simultaneously in a single $F$-test.

### 4.1. Assumptions and Hypotheses

- **Assumptions:** (1) Samples are randomly and independently drawn; (2) all $c$ populations are normally distributed; (3) all $c$ populations share equal variances ($\sigma_1^2 = \sigma_2^2 = \dots = \sigma_c^2$).
    
- **Hypotheses:**  
    
    $$H_0: \mu_1 = \mu_2 = \dots = \mu_c \qquad \text{vs.} \qquad H_1: \text{Not all } \mu_j \text{ are equal}$$
    
    _(Watch out: Rejecting_ $H_0$ _means **at least one** population mean differs from the rest—it does **not** necessarily mean all means are different from each other.)_
    

### 4.2. Partitioning Total Variation

Let $X_{ij}$ be the $i$-th observation in group $j$ ($j = 1, \dots, c$), $n_j$ be the size of group $j$, $n = \sum_{j=1}^{c} n_j$ be the total sample size, $\bar{X}_j$ be the sample mean of group $j$, and $\overline{\overline{X}} = \frac{\sum_{j=1}^{c}\sum_{i=1}^{n_j} X_{ij}}{n}$ be the **overall (grand) mean**.

One-Way ANOVA splits total variation into two additive sources:

$$\underbrace{\text{SST}}_{\text{Total Variation}} = \underbrace{\text{SSA}}_{\text{Among-Group (Factor)}} + \underbrace{\text{SSW}}_{\text{Within-Group (Error)}}$$

1. **Sum of Squares Total (**$\text{SST}$**):** Squared deviations of all observations from the grand mean $\overline{\overline{X}}$:  
    
    $$\text{SST} = \sum_{j=1}^{c}\sum_{i=1}^{n_j} (X_{ij} - \overline{\overline{X}})^2$$
2. **Sum of Squares Among Groups (**$\text{SSA}$**):** Variation explained by differences between group means and the grand mean:  
    
    $$\text{SSA} = \sum_{j=1}^{c} n_j (\bar{X}_j - \overline{\overline{X}})^2, \qquad \text{MSA} = \frac{\text{SSA}}{c - 1}$$
3. **Sum of Squares Within Groups (**$\text{SSW}$**):** Random sampling variation within each group around its own group mean:  
    
    $$\text{SSW} = \sum_{j=1}^{c}\sum_{i=1}^{n_j} (X_{ij} - \bar{X}_j)^2, \qquad \text{MSW} = \frac{\text{SSW}}{n - c}$$

### 4.3. The ANOVA Summary Table and $F$-Statistic

Dividing the among-group variance estimate ($\text{MSA}$) by the within-group variance estimate ($\text{MSW}$) yields the **ANOVA** $F$**-statistic**:

|   |   |   |   |   |
|---|---|---|---|---|
|**Source of Variation**|**Degrees of Freedom (df\text{df}df)**|**Sum of Squares (SS\text{SS}SS)**|**Mean Squares (MS\text{MS}MS)**|**FFF-Statistic**|
|**Among (Factor)**|$\text{df}_1 = c - 1$|$\text{SSA}$|$\text{MSA} = \dfrac{\text{SSA}}{c - 1}$|$F = \dfrac{\text{MSA}}{\text{MSW}}$|
|**Within (Error)**|$\text{df}_2 = n - c$|$\text{SSW}$|$\text{MSW} = \dfrac{\text{SSW}}{n - c}$|—|
|**Total**|$n - 1$|$\text{SST} = \text{SSA} + \text{SSW}$|—|—|

- **Properties of** $F$**:** Because variances are non-negative, $F \ge 0$ always. If $H_0$ is true, $\text{MSA} \approx \text{MSW}$ so $F \approx 1$. If $H_0$ is false, between-group differences inflate $\text{MSA}$, pushing $F$ far above $1$ into the right-tail rejection region ($F > F_{\text{crit}}$).
    

> [!example] Worked Example 2: Comparing Three Production Machines Five output measurements ($n_j = 5$) are recorded from each of $c = 3$ machines ($n = 15$ total) at $\alpha = 0.05$:
> 
> - **Machine 1:** `[25.40, 26.31, 24.10, 23.74, 25.10]` $\implies \bar{X}_1 = 24.93$  
>     
> - **Machine 2:** `[23.40, 21.80, 23.50, 22.75, 21.60]` $\implies \bar{X}_2 = 22.61$  
>     
> - **Machine 3:** `[20.00, 22.20, 19.75, 20.60, 20.40]` $\implies \bar{X}_3 = 20.59$  
>     
> - **Grand Mean:** $\overline{\overline{X}} = 22.71$  
>     
> 
> **Calculations:**
> 
> - $\text{SSA} = 5\big[(24.93 - 22.71)^2 + (22.61 - 22.71)^2 + (20.59 - 22.71)^2\big] = \mathbf{47.1640}$  
>     
> - $\text{SSW} = 4.2592 + 3.1120 + 3.6820 = \mathbf{11.0532}$  
>     
> - $\text{MSA} = \frac{47.1640}{3 - 1} = \mathbf{23.5820}, \qquad \text{MSW} = \frac{11.0532}{15 - 3} = \mathbf{0.9211}$  
>     
> - $F = \frac{23.5820}{0.9211} = \mathbf{25.60}$  
>     
> 
> **Decision:** With $\text{df}_1 = 2$, $\text{df}_2 = 12$, and $\alpha = 0.05$, the critical value is $F_{\text{crit}} = 3.89$. Since $F = 25.60 > 3.89$ ($p = 4.68 \times 10^{-5} < 0.05$), we **reject** $H_0$ and conclude that the three machines do not have identical mean outputs.

## 5. Post-Hoc Analysis

An ANOVA $F$-test only tells us that _at least one_ group differs; it does not tell us _which_ specific pairs differ ($\mu_1 \ne \mu_2$, $\mu_1 \ne \mu_3$, or $\mu_2 \ne \mu_3$). To answer that question while controlling the family-wise Type I error rate ($\text{FWER}$), we run **post-hoc analysis**—common methods include Fisher's LSD, Bonferroni's method, Duncan's multiple range test, Scheffé's test, Dunnett's test, and **Tukey's Honest Significant Difference (HSD)**.

### Tukey's Honest Significant Difference (HSD)

Tukey's HSD compares every pair of group means $(\bar{X}_j, \bar{X}_k)$ using the Studentized range statistic $Q$:

$$Q = \frac{\vert{}\bar{X}_j - \bar{X}_k\vert{}}{\sqrt{\text{MSW} / \bar{n}}}$$

where $\bar{n}$ is the average number of observations per group. If $Q$ exceeds the theoretical Studentized critical value (or equivalently, if the adjusted $p$-value `p-adj` $< \alpha$), the difference between group $j$ and group $k$ is statistically significant.

## 6. Putting It All Together

Let us run the complete multi-group workflow in Python on the three-machine dataset—starting with `scipy.stats.f_oneway` to test overall equality of means, followed immediately by `statsmodels` Tukey HSD post-hoc comparisons to pinpoint which machines differ:

```
import pandas as pd
import scipy.stats as stats
import statsmodels.stats.multicomp as mc

# 1. Sample measurements across three groups
group_A = [25.40, 26.31, 24.10, 23.74, 25.10]
group_B = [23.40, 21.80, 23.50, 22.75, 21.60]
group_C = [20.00, 22.20, 19.75, 20.60, 20.40]

# 2. Step 1: One-Way ANOVA F-test
fvalue, pvalue = stats.f_oneway(group_A, group_B, group_C)
print(f"F-statistic: {fvalue:.4f}")   # 25.6020
print(f"p-value:     {pvalue:.4e}")   # 4.6840e-05

# 3. Step 2: Tukey's HSD Post-Hoc Analysis (triggered because p-value < 0.05)
df = pd.DataFrame({
    'group': ['A'] * 5 + ['B'] * 5 + ['C'] * 5,
    'score': group_A + group_B + group_C
})

posthoc = mc.MultiComparison(df['score'], df['group'])
result = posthoc.tukeyhsd(alpha=0.05)
print(result)
```

**Expected Output:**

```
F-statistic: 25.6020
p-value:     4.6840e-05

Multiple Comparison of Means - Tukey HSD, FWER=0.05
===================================================
group1 group2 meandiff p-adj   lower   upper  reject
---------------------------------------------------
     A      B    -2.32 0.0064 -3.9394 -0.7006   True
     A      C    -4.34    0.0 -5.9594 -2.7206   True
     B      C    -2.02 0.0154 -3.6394 -0.4006   True
---------------------------------------------------
```

**Business Takeaway:** All three pairwise comparisons show `reject = True` (`p-adj` $< 0.05$) and confidence intervals that exclude $0$. Every machine performs significantly differently from the others, with Machine A producing the highest output ($24.93$), followed by Machine B ($22.61$), and Machine C ($20.59$).

> [!note] Sources and scope
> 
> - **Primary source:** _Lecture 5: Tests of Hypothesis_ (`Lecture 5-Tests of Hypothesis-new version - SV.pdf`, Python for Data Analysis course).
>     
> - **Scope & limitations:** While the taxonomy overview on Slide 28 lists paired-sample $Z$-tests and $t$-tests for related samples, the source lecture deck focuses its mathematical derivations and Python code on one-sample tests ($Z$, $t$, proportion), independent two-sample tests (Pooled-Variance $t$-test and Independent $Z$-test), One-Way ANOVA, and Tukey's HSD post-hoc analysis.
>