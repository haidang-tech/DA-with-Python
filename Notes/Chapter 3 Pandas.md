> [!abstract] Chapter overview **Central question:** How does Pandas bridge the gap between fast numerical arrays and real-world, labeled, heterogeneous business tables? **You should already know:** NumPy's `ndarray` architecture, zero-based indexing, slicing, and basic Python dictionaries and lists. **By the end, you can:**
> 
> - Explain why Pandas is needed alongside NumPy and distinguish between `Series`, `DataFrame`, and `Panel` data structures.
>     
> - Construct, inspect, index, slice, update, and transform 1D labeled `Series` objects.
>     
> - Create, manipulate, filter, sort, rank, and concatenate 2D heterogeneous `DataFrame` tables using label-based (`.loc`) and position-based (`.iloc`) indexing.
>     
> - Compute descriptive statistics, cumulative metrics, and logical checks (`any`, `all`) across rows and columns, including an end-to-end ABC inventory classification pipeline.
>     

## 1. The Big Picture

In Chapter 2, we built a high-speed numerical engine for **FreshMart** using NumPy arrays. However, raw `ndarray` objects come with two major friction points when handling everyday business spreadsheets: every element in a standard array must share a single homogeneous data type, and rows and columns are referenced only by integer positions (`arr[0, 2]`) rather than meaningful labels (`sales_df.loc['Store_A', 'Revenue']`).

**Pandas** solves both limitations. Built directly on top of NumPy arrays for high execution speed, Pandas provides labeled, flexible data structures designed for tabular data manipulation, descriptive statistics, data integration, and time-series analysis. Throughout this chapter, we will manage **FreshMart's** product catalog, employee roster, and inventory valuation tables—culminating in an **ABC Inventory Analysis** pipeline.

```mermaid
flowchart LR
    A[NumPy Limitation<br/>Unlabeled & Homogeneous] --> B[Pandas Architecture<br/>Labeled & Heterogeneous]
    B --> C[1D Series<br/>Labeled Vector + Index]
    C --> D[2D DataFrame<br/>Tabular Container of Series]
    D --> E[Analytical Operations<br/>Filtering, Ranking & ABC Analysis]

    style A fill:#ffebee,stroke:#c62828,stroke-width:1px
    style E fill:#e8f5e9,stroke:#2e7d32,stroke-width:1px
```

The roadmap for this chapter follows a dependency-driven progression:

1. **Pandas Architecture:** Understanding the hierarchy of `Series`, `DataFrame`, and `Panel` structures.
    
2. **The 1D `Series`:** Mastering labeled 1D vectors, index alignment, element mutation, `map()` transformations, and summary statistics.
    
3. **The 2D `DataFrame`:** Constructing multi-column tables, navigating the critical difference between `.loc` and `.iloc`, filtering rows, applying functions, and combining tables with `concat()`.
    
4. **Statistical Profiling & ABC Inventory Classification:** Running table-wide descriptive statistics (`describe()`, `rank()`, `cumsum()`, `any()`, `all()`) and applying them to classify FreshMart's inventory into A, B, and C tiers.
    

## 2. Pandas Architecture and Core Data Structures

### 2.1. Why Pandas Exists and How Its Structures Nest

While NumPy excels at pure matrix math, business datasets mix strings (product names, store IDs), integers (stock counts), floats (unit prices), and timestamps in the same table. **Pandas** (installed via `pip install pandas` and imported by convention as `import pandas as pd`) wraps NumPy arrays inside intelligent axis labels called an **`Index`**.

Pandas defines three primary data structures arranged in a dimensional hierarchy, where each higher-dimensional structure acts as a container for the one below it:

|   |   |   |   |
|---|---|---|---|
|**Data Structure**|**Dimension**|**Structure & Mutability**|**Key Characteristics**|
|**`Series`**|1D|Labeled 1D array; size-immutable (adding/dropping returns a new object).|Holds elements of any data type; axis labels are collectively called the **`Index`**.|
|**`DataFrame`**|2D|Labeled 2D table; size-mutable (columns/rows can be inserted or deleted).|A container of `Series` objects sharing a common row `Index`; columns can hold heterogeneous types.|
|**`Panel`**|3D|Labeled 3D array; size-mutable.|A container of `DataFrame` objects (historically used for 3D data; largely superseded by MultiIndex DataFrames in modern Pandas).|

```mermaid
flowchart TD
    subgraph DataFrame ["DataFrame (2D Labeled Table)"]
        direction LR
        Idx["Row Index<br/>(Row-1, Row-2, ..., Row-n)"]
        S1["Series: Column-1"]
        S2["Series: Column-2"]
        Sn["Series: Column-n"]
    end
```

Because a `DataFrame` is fundamentally a collection of aligned `Series` columns, mastering `Series` first makes `DataFrame` operations intuitive.

## 3. Working with 1D Labeled Data: `Series`

### 3.1. Constructing a `Series`

A **`Series`** is a one-dimensional labeled array capable of holding integers, strings, floats, or Python objects. Its constructor signature is:

`pd.Series(data, index=None, dtype=None, copy=False)`

- **`data`**: Input values from a NumPy `ndarray`, Python `list`, `dict`, or scalar constant.
    
- **`index`**: Sequence of unique axis labels matching the length of `data`. If omitted, Pandas generates a default integer index `0, 1, ..., n-1` (equivalent to `np.arange(n)`).
    
- **`dtype`**: Optional explicit data type.
    
- **`copy`**: Whether to copy input data (`False` by default).
    

Look at how Pandas handles different input types—especially dictionaries (where keys automatically become index labels) and scalars (where an explicit `index` is required to broadcast the single value):

```
import numpy as np
import pandas as pd

# 1. Empty Series
s_empty = pd.Series(dtype=float)

# 2. From ndarray with automatic RangeIndex (0, 1, 2)
data_arr = np.array(['a', 'b', 'c'])
se_auto = pd.Series(data_arr)

# 3. From ndarray with custom index labels
se_custom = pd.Series(np.array(['a', 'b', 'c', 'd']), index=[100, 101, 102, 103])

# 4. From Python dictionary (keys -> index, values -> data)
price_dict = {'a': 0, 'b': 1., 'c': 2.}
se_dict = pd.Series(price_dict, dtype=int)

# 5. From a scalar constant (index must be provided to repeat the value)
se_scalar = pd.Series(15, index=[0, 1, 2, 3])
print(se_scalar)
# 0    15
# 1    15
# 2    15
# 3    15
# dtype: int64
```

### 3.2. Inspecting, Accessing, and Mutating a `Series`

Before transforming a `Series`, you can inspect its structure and metadata using core attributes and preview methods:

- **`axes`**: Returns a list containing the row `Index` labels.
    
- **`dtype` / `ndim` / `size` / `empty`**: Reports the underlying data type, dimensionality (`1`), element count, and whether the `Series` is empty (`True`/`False`).
    
- **`values`**: Extracts the underlying NumPy `ndarray`.
    
- **`head(n)` / `tail(n)`**: Returns the first $n$ or last $n$ rows (defaults to $5$).
    

Because a `Series` behaves like both a NumPy array and a fixed-size dictionary, you can retrieve elements by **label**, **integer position**, **slice**, or a **list of labels**:

```
import pandas as pd

s = pd.Series([1, 2, 3, 4, 5], index=['a', 'b', 'c', 'd', 'e'])

print(s['a'])          # Label lookup -> 1
print(s.iloc[0])       # Positional lookup -> 1
print(s[:3])           # Positional slice -> a:1, b:2, c:3
print(s[-3:])          # Last 3 elements -> c:3, d:4, e:5
print(s[['a', 'c']])   # Multiple labels -> a:1, c:3

# Updating and inserting via label assignment
s['e'] = 100           # Updates existing label 'e'
s['f'] = 10            # Appends new label 'f' with value 10

# Dropping elements by label or index position (returns a new Series)
s_no_a = s.drop(['a'])
s_dropped_pos = s.drop(s.index[[0, 2, 4]])
```

> [!warning] Positional Indexing Deprecation on String-Indexed Series In older Pandas versions, writing `s[0]` on a `Series` with string labels (`['a', 'b', ...]`) fell back to positional lookup. Modern Pandas deprecates ambiguous `s[0]` integer indexing when labels are non-integers—always use `s.iloc[0]` for positional access and `s['a']` or `s.loc['a']` for label access.

### 3.3. Element-Wise Mapping and Statistical Summaries

To apply a custom transformation to every item in a `Series` without writing a loop, use **`.map(func)`** with a `lambda` expression. For statistical profiling, Pandas provides built-in aggregation methods that automatically ignore missing (`NaN`) values, alongside **`.describe()`** for an instant multi-metric summary:

|   |   |   |   |
|---|---|---|---|
|**Method**|**Description**|**Method**|**Description**|
|`count()`|Number of non-null observations|`min()` / `max()`|Minimum / maximum value|
|`sum()`|Sum of values|`abs()`|Absolute value of each element|
|`mean()`|Arithmetic mean|`prod()`|Product of all values|
|`median()`|Middle value (50th percentile)|`cumsum()`|Cumulative running sum|
|`mode()`|Most frequently occurring value(s)|`cumprod()`|Cumulative running product|
|`std()`|Sample standard deviation|`describe()`|Count, mean, std, min, quartiles (25%, 50%, 75%), max|

```
import pandas as pd

s = pd.Series([1, 2, 3, 4, 5], index=['a', 'b', 'c', 'd', 'e'])
squared = s.map(lambda x: x * x)  # a:1, b:4, c:9, d:16, e:25

ratings = pd.Series([4, 5, 6, 4, 7, 8, 9, 10, 4, 5, 6, 5, 7, 5, 5, 8, 9, 10, 5, 4, 5, 5])
print("Mean:", ratings.mean())      # 6.1818...
print("Median:", ratings.median())  # 5.0
print("Mode:\n", ratings.mode())    # 0    5 (returned as a Series because ties are possible)
print(ratings.describe())
```

While a `Series` handles single-variable metrics, real business entities—like FreshMart's employees or products—have multiple attributes per record. That brings us to the **`DataFrame`**.

## 4. Working with 2D Tabular Data: `DataFrame`

### 4.1. Constructing a `DataFrame`

A **`DataFrame`** is a two-dimensional, size-mutable table with labeled rows (`index`) and labeled columns (`columns`), where each column can store a different data type. Its constructor signature is:

`pd.DataFrame(data, index=None, columns=None, dtype=None, copy=False)`

You can construct a `DataFrame` from several common Python structures:

1. **Nested lists:** Each inner list represents a row; pass `columns=[...]` to name the fields.
    
2. **Dictionary of lists or `ndarray`s:** Each key becomes a column header, and each list/array supplies the column values (all lists must have equal length).
    
3. **List of dictionaries:** Each dictionary represents one row; missing keys in any row are automatically filled with `NaN`.
    
4. **Dictionary of `Series`:** Pandas aligns all `Series` by their row `Index` labels, inserting `NaN` wherever an index label is missing in one of the `Series`.
    

```
import pandas as pd

# 1. From nested list
rows = [['Bibi', 7], ['Xuxu', 5], ['Kent', 10]]
df_list = pd.DataFrame(rows, columns=['Name', 'Age'])

# 2. From dictionary of lists with custom row index
students = {'Name': ['Tom', 'Jack', 'Steve', 'Ricky'], 'Age': [19, 22, 21, 23]}
df_dict = pd.DataFrame(students, index=['stu1', 'stu2', 'stu3', 'stu4'])

# 3. From list of dictionaries
records = [{'i': 10, 'j': 20, 'k': 30}, {'i': 8, 'j': 40, 'k': 60}]
df_records = pd.DataFrame(records, index=[100, 101])

# 4. From dictionary of Series (automatic index alignment)
aligned_data = {
    'ab': pd.Series([1, 2, 3], index=['a', 'b', 'c']),
    'mn': pd.Series([56, 78, 13, 13], index=['a', 'b', 'c', 'd'])
}
df_series = pd.DataFrame(aligned_data)
print(df_series)
#     ab  mn
# a  1.0  56
# b  2.0  78
# c  3.0  13
# d  NaN  13
```

### 4.2. Column Operations and Index Management

Once a `DataFrame` is loaded, inspect its structure using **`df.columns`** (lists column labels) and **`df.info()`** (prints row count, column names, non-null counts, `dtype`s, and memory usage).

- **Selecting a column (`df['col']`):** Returns that column as a 1D `Series`.
    
- **Adding a column (`df['new_col'] = ...`):** Assigns a new `Series` or array aligned to the `DataFrame`'s index.
    
- **Deleting columns or rows:**
    
    - `del df['col']`: Deletes a column in place.
        
    - `df.pop('col')`: Removes a column in place and returns it.
        
    - `df.drop(labels, axis=0)`: Returns a new `DataFrame` with specified row labels dropped (`axis=0`, default) or column labels dropped (`axis=1`).
        
- **Setting a column as the row index (`df.set_index('col')`):** Promotes an existing column (such as `'country'` or `'Product_ID'`) to become the row `Index` for fast label lookups.
    

```
import pandas as pd

df = pd.DataFrame({
    'one': pd.Series([1, 2, 3], index=['a', 'b', 'c']),
    'two': pd.Series([1, 2, 3, 4], index=['a', 'b', 'c', 'd'])
})

# Add a new column
df['three'] = pd.Series([10, 20, 30, 40], index=['a', 'b', 'c', 'd'])

# Delete columns
del df['three']           # In-place deletion
popped_col = df.pop('one') # Removes 'one' and stores it in popped_col

# Drop rows by label (returns a copy unless inplace=True)
df_remaining = df.drop(['a', 'b'])
```

### 4.3. Label vs. Position Selection: `.loc` and `.iloc`

Selecting specific cells, rows, or slices in a 2D `DataFrame` is the most frequent operation in data analysis—and the most common source of bugs when row labels are integers. Pandas separates selection into two explicit indexers:

|   |   |   |   |
|---|---|---|---|
|**Indexer**|**Lookup Mechanism**|**Syntax**|**Slicing Endpoint Behavior**|
|**`.loc[row_label, col_label]`**|**Label-based** (matches explicit row/column names)|`df.loc['USA', 'GDP']`|**Inclusive** of both start and stop labels (`'a':'c'` includes `'c'`).|
|**`.iloc[row_pos, col_pos]`**|**Integer position-based** (`0` to `length - 1`)|`df.iloc[0, 2]`|**Exclusive** of stop position (`0:2` returns indices `0` and `1`).|

Look at how `.loc` and `.iloc` access and update cells across labeled and default-indexed tables:

```
import pandas as pd

df = pd.DataFrame(
    {'Name': ['Tom', 'Jack', 'Steve', 'Ricky'], 'Age': [19, 22, 21, 23]},
    index=['stu1', 'stu2', 'stu3', 'stu4']
)

# Label-based selection and update (.loc)
print(df.loc['stu2'])              # Entire row for 'stu2'
df.loc['stu2', 'Age'] = 23         # Update cell at row 'stu2', column 'Age'

# Position-based selection (.iloc)
print(df.iloc[1])                  # 2nd row (index 1 -> 'stu2')
print(df.iloc[0:2, 0:1])           # First 2 rows, first column ('Name')
```

### 4.4. Conditional Filtering, Transformations, and Concatenation

To query subsets of rows, apply row/column-wise functions, and combine multiple tables:

1. **Boolean Filtering (`df.loc[condition]`):** Pass a boolean `Series` inside `.loc[...]` to extract matching rows cleanly without risking chained-indexing warnings.
    
2. **Functional Transformations (`.apply()` vs. `.map()`):**
    
    - `df.apply(func)` applies a function along an axis of the `DataFrame` (or column-by-column).
        
    - `df['col'].apply(func)` or `df['col'].map(func)` transforms every element in a single column. (Note: In modern Pandas $\ge 2.1$, `df.map(func)` replaces the deprecated `df.applymap(func)` for element-wise operations across the entire `DataFrame`).
        
3. **Concatenating Tables (`pd.concat([df1, df2])`):** Stacks `DataFrame`s vertically (`axis=0`, default) or horizontally (`axis=1`). Pass **`ignore_index=True`** when stacking tables vertically to reset the row index to `0, 1, ..., n-1` instead of duplicating original row labels.
    

```
import pandas as pd

staff = pd.DataFrame({
    'Name': ['An', 'Hoa', 'Trung', 'Huy'],
    'Age': [24, 28, 29, 35]
}, index=[1, 2, 3, 4])

# 1. Conditional filtering: employees under age 30
under_30 = staff.loc[staff['Age'] < 30]

# 2. Apply lambda to transform values
nums = pd.DataFrame({'A': [3, 2, 5], 'B': [5, 4, 8], 'C': [7, 6, 9]})
nums_plus_10 = nums.apply(lambda x: x + 10)
nums['A'] = nums['A'].apply(lambda x: x - 2)

# 3. Concatenating two tables vertically and resetting index
df1 = pd.DataFrame({'a': [1, 2], 'b': [5, 6]})
df2 = pd.DataFrame({'a': [1, 2], 'b': [5, 6]})
combined = pd.concat([df1, df2], ignore_index=True)
```

### 4.5. Sorting, Ranking, and Boolean Checks

When preparing executive reports for FreshMart, raw rows must be ordered or checked for data quality:

- **Sorting:**
    
    - `df.sort_index(ascending=True)`: Orders rows by their `Index` labels.
        
    - `df.sort_values(by='Age', ascending=True)`: Orders rows by the values in one or more columns.
        
- **Ranking (`df['col'].rank(ascending=True)`):** Assigns numerical ranks (`1.0` to `n.0`) to entries; ties receive the average of their ranks by default.
    
- **Logical Checks (`any()` and `all()`):**
    
    - `df.any(axis=0)`: Returns `True` for each column that contains _at least one_ truthy (non-zero / `True`) value.
        
    - `df.all(axis=0)` / `df.all(axis=1)`: Returns `True` only if _every_ element in that column (`axis=0`) or row (`axis=1`) is truthy.
        

```
import pandas as pd

df = pd.DataFrame(
    {'Name': ['Tom', 'Jack', 'Steve', 'Ricky'], 'Age': [19, 22, 21, 23]},
    index=['stu1', 'stu2', 'stu3', 'stu4']
)

print(df.sort_values(by='Age'))
df['Age_Rank'] = df['Age'].rank(ascending=False)  # Oldest gets rank 1.0

flags = pd.DataFrame({'col1': [True, True], 'col2': [True, False]})
print(flags.all())         # col1: True, col2: False
print(flags.all(axis=1))   # row 0: True, row 1: False
```

## 5. Statistical Profiling and ABC Inventory Analysis

### 5.1. Table-Wide Statistics and `describe(include='all')`

All statistical methods from `Series` (`sum()`, `mean()`, `median()`, `mode()`, `std()`, `min()`, `max()`, `cumsum()`) work across `DataFrame` columns (`axis=0` by default) or rows (`axis=1`).

By default, **`df.describe()`** summarizes only numeric columns. Passing **`df.describe(include='all')`** expands the summary to include categorical/string columns, reporting `count`, `unique` (distinct values), `top` (most frequent value), and `freq` (frequency of the top value) alongside numeric quartiles.

### 5.2. Applied Case: ABC Inventory Classification

In retail inventory management, treating all 10,000 SKUs equally wastes management time. **ABC Analysis** (based on the Pareto principle) segments inventory into three tiers by cumulative consumption value:

|   |   |   |   |   |
|---|---|---|---|---|
|**Inventory Tier**|**Typical Share of Items**|**Typical Share of Value**|**Management Control**|**Review Frequency**|
|**Category A**|~20% of items|~80% of total value|Strict, top-level control|Very frequent review|
|**Category B**|~30% of items|~15% of total value|Moderate, middle-level control|Moderate review|
|**Category C**|~50% of items|~5% of total value|Low, routine control|Routine / infrequent review|

Using Pandas, we compute an ABC classification in four vectorized steps: sort items by revenue descending, compute the running cumulative sum with `.cumsum()`, divide by total revenue to get cumulative value percentage, and label each row using `.apply()`.

## 6. Putting It All Together

Let us execute an end-to-end **ABC Inventory Classification** on a sample of **FreshMart's** product catalog using the Pandas tools covered in this chapter:

```
import pandas as pd

# 1. Construct FreshMart's product consumption DataFrame
inventory = pd.DataFrame({
    'SKU': ['SKU-101', 'SKU-102', 'SKU-103', 'SKU-104', 'SKU-105', 'SKU-106'],
    'Item': ['Olive Oil', 'Organic Honey', 'Jasmine Rice', 'Sea Salt', 'Toothpicks', 'Paper Napkins'],
    'Annual_Value': [42000, 38000, 11000, 5000, 2500, 1500]
})

# 2. Sort products from highest to lowest Annual_Value and reset index
inventory = inventory.sort_values(by='Annual_Value', ascending=False).reset_index(drop=True)

# 3. Compute cumulative consumption value and cumulative percentage
total_value = inventory['Annual_Value'].sum()
inventory['Cum_Value'] = inventory['Annual_Value'].cumsum()
inventory['Cum_Pct'] = (inventory['Cum_Value'] / total_value) * 100

# 4. Classify into A (<= 80%), B (<= 95%), and C (> 95%)
def classify_abc(pct):
    if pct <= 80.0:
        return 'A'
    elif pct <= 95.0:
        return 'B'
    else:
        return 'C'

inventory['Category'] = inventory['Cum_Pct'].apply(classify_abc)
print(inventory)
```

**Expected Output:**

|   |   |   |   |   |   |   |
|---|---|---|---|---|---|---|
||**SKU**|**Item**|**Annual_Value**|**Cum_Value**|**Cum_Pct**|**Category**|
|**0**|SKU-101|Olive Oil|42000|42000|42.0|**A**|
|**1**|SKU-102|Organic Honey|38000|80000|80.0|**A**|
|**2**|SKU-103|Jasmine Rice|11000|91000|91.0|**B**|
|**3**|SKU-104|Sea Salt|5000|96000|96.0|**C**|
|**4**|SKU-105|Toothpicks|2500|98500|98.5|**C**|
|**5**|SKU-106|Paper Napkins|1500|100000|100.0|**C**|

With `Olive Oil` and `Organic Honey` identified as Category A items generating 80% of consumption value, FreshMart's managers can prioritize strict stock monitoring on those two SKUs while automating routine reorders for Category C items.

> [!note] Sources and scope
> 
> - **Primary source:** _Lecture 3.1: Overview of Pandas_ (`Lecture 3 - SV-2026.pdf`, Python for Data Analysis course).
>     
> - **Additional sources:** Official Pandas Documentation on Indexing (`loc` vs. `iloc`) and Data Structures ([https://pandas.pydata.org/docs/user_guide/dsintro.html](https://pandas.pydata.org/docs/user_guide/dsintro.html "null")).
>     
> - **Limitations:** The source slides referenced an in-class ABC Analysis practical exercise without providing the exact raw dataset; the 6-item FreshMart table in Section 6 is a _hypothetical_ illustrative dataset constructed to demonstrate the exact ABC inventory methodology shown on Slide 54.
>