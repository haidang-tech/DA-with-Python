> [!abstract] Chapter overview **Central question:** How does NumPy overcome the memory and speed limitations of native Python lists to enable fast, vectorized numerical analysis on large datasets? **You should already know:** Basic Python syntax (lists, tuples, loops, indexing) and elementary linear algebra (vectors, matrices, linear equations). **By the end, you can:**
> 
> - Explain why NumPy's `ndarray` outperforms standard Python lists in memory layout and execution speed.
>     
> - Construct, inspect, index, slice, and reshape 1D, 2D, and 3D arrays.
>     
> - Apply broadcasting rules and universal functions (`ufuncs`) to eliminate explicit Python `for` loops.
>     
> - Perform statistical aggregations, conditional filtering (`np.where`, `np.extract`), set operations, and custom `dtype` structuring.
>     
> - Solve systems of linear equations using matrix algebra (`np.dot`, `np.linalg.pinv`, `np.transpose`).
>     

## 1. The Big Picture

Suppose you are analyzing daily sales data for **FreshMart**, a retail chain tracking 10,000 products across 50 stores over 365 days—over 182 million price and quantity records. If you store these numbers in standard Python lists and compute daily revenue using nested `for` loops, your script will run slowly and consume massive amounts of RAM. Every integer in a Python list is a full Python object carrying type metadata, reference counts, and pointers scattered across memory.

**NumPy (Numerical Python)** solves this bottleneck by storing homogeneous numerical data in contiguous blocks of memory and executing operations in compiled C code. Throughout this chapter, we will build **FreshMart's** numerical engine—moving from basic 1D product vectors to multi-store 3D tensors, risk simulations, and matrix-based pricing solvers.

```mermaid
flowchart LR
    A[Memory Bottleneck<br/>Python Lists] --> B[ndarray Architecture<br/>Contiguous C-Types]
    B --> C[1D & N-D Manipulation<br/>Indexing, Slicing, Reshaping]
    C --> D[Vectorized Operations<br/>Broadcasting & Aggregations]
    D --> E[Linear Algebra & Simulation<br/>Monte Carlo & Matrix Solvers]

    style A fill:#ffebee,stroke:#c62828,stroke-width:1px
    style E fill:#e8f5e9,stroke:#2e7d32,stroke-width:1px
```

The roadmap for this chapter follows a dependency-driven progression:

1. **The `ndarray` Architecture:** Understanding why NumPy arrays are fast and how axes, shapes, and data types (`dtype`) organize memory.
    
2. **Array Creation & Structural Manipulation:** Building arrays from scratch or distributions, and navigating or reshaping them across multiple dimensions.
    
3. **Vectorized Computation & Broadcasting:** Performing element-wise arithmetic across mismatched array shapes without writing loops.
    
4. **Statistical Analysis, Filtering & Set Operations:** Summarizing datasets, querying conditions, handling structured records, and comparing datasets.
    
5. **Matrix Algebra & Linear Systems:** Applying matrix multiplication, transposition, and pseudo-inverses to solve business equations.
    

## 2. The `ndarray` Architecture

### 2.1. Why Python Lists Fail at Scale

A standard Python `list` is an array of pointers. Each pointer references a separate `PyObject` in memory that wraps the raw value alongside object overhead (`__getattr__`, `__setattr__`, `__str__`, reference count, and type info). When Python iterates over a list to add numbers, it must dereference pointers and type-check every element at runtime.

**NumPy** replaces this scattered pointer structure with the **`ndarray` (N-dimensional array)**—a fixed-type, multidimensional container where every item occupies the exact same byte size in a single contiguous memory block. Because all elements share one uniform data type (**`dtype`**), NumPy delegates math operations directly to compiled C routines without per-element type checking.

```mermaid
flowchart TD
    subgraph Python_List ["Python List (Scattered Pointers + Object Overhead)"]
        P0[Pointer 0] --> O0["PyObject: value=4 + metadata"]
        P1[Pointer 1] --> O1["PyObject: value=4 + metadata"]
        P2[Pointer 2] --> O2["PyObject: value=4 + metadata"]
    end

    subgraph NumPy_Array ["NumPy ndarray (Contiguous C Memory Block)"]
        M["[ 4 | 4 | 4 ]  (Uniform dtype: int32)"]
    end
```

To install and import NumPy using the standard community alias `np`:

```
# Terminal installation: pip install numpy
import numpy as np

# Converting a Python list of FreshMart item prices into an ndarray
price_list = [1, 2, 3]
arr = np.array(price_list)

print(np.sum(arr))  # Output: 6 (computed via compiled C loop)
```

> [!warning] Homogeneity Constraint Unlike Python lists, which can freely mix strings, floats, and integers, a standard `ndarray` requires all elements to share the same `dtype`. If you pass mixed types like `[1, 2.5, 3]`, NumPy automatically upcasts all elements to the most general type (`float64`).

### 2.2. Dimensions, Axes, and Shape

As data grows from a single product list to multi-store, multi-day tables, we organize `ndarray` objects along **axes** (the dimensions of the array). Every `ndarray` exposes core metadata attributes:

- **`ndim`**: The number of axes (dimensions).
    
- **`shape`**: A tuple of integers indicating the length along each axis.
    
- **`size`**: The total number of elements (the product of the `shape` tuple).
    
- **`dtype`**: The data type object describing the size and interpretation of each element (e.g., `int32`, `float64`).
    

Look at how array geometry scales from 1D to 3D:

|   |   |   |   |
|---|---|---|---|
|**Dimensionality**|**Conceptual Structure**|**Axis Mapping**|**Example shape**|
|**1D Array**|A single row/vector of values|`axis 0` runs across elements|`(6,)` — 6 elements|
|**2D Array**|A matrix (table of rows and columns)|`axis 0` = rows (down), `axis 1` = columns (across)|`(2, 3)` — 2 rows, 3 columns|
|**3D Array**|A stack of matrices (tensor)|`axis 0` = depth/sheets, `axis 1` = rows, `axis 2` = columns|`(4, 3, 2)` — 4 sheets of $3 \times 2$ tables|

```
import numpy as np

array_1 = np.array([1, 2, 3])
print("Shape:", array_1.shape)   # (3,)
print("Dimensions:", array_1.ndim) # 1
print("Type:", type(array_1))    # <class 'numpy.ndarray'>
print("Dtype:", array_1.dtype)   # int32 (or int64 depending on OS)
print("Size:", array_1.size)     # 3

# Explicitly specifying dtype during creation
array_2 = np.array([1, 2, 3], dtype=float)
print("Explicit dtype:", array_2.dtype)  # float64
```

Now that we understand how an `ndarray` structures memory, we need systematic ways to populate arrays—both from existing data and from scratch.

## 3. Array Creation and Structural Manipulation

### 3.1. Deterministic Array Constructors

In data workflows, you rarely type array elements manually. Depending on whether you are converting existing Python sequences, pre-allocating memory buffers, or generating numerical grids, NumPy provides dedicated constructors:

1. **From Python sequences (`np.array` vs. `np.asarray`):** Both convert lists or tuples into arrays. `np.array(obj)` copies the data by default, whereas `np.asarray(obj)` avoids copying if the input is already a compatible `ndarray`.
    
2. **Constant placeholders (`np.zeros`, `np.ones`):** Pre-allocate arrays filled with `0` or `1` when initializing counters or weights. Note that the default `dtype` is `float64` unless overridden.
    
3. **Step-based ranges (`np.arange`):** Generates evenly spaced values within `[start, stop)` using a fixed `step` size, analogous to Python's built-in `range()`.
    
4. **Count-based intervals (`np.linspace`):** Generates a specific number (`num`) of evenly spaced points between `start` and `stop`. By default, `endpoint=True` includes the `stop` value; setting `endpoint=False` excludes it.
    

```
import numpy as np

# 1. From tuple using asarray
t = (1, 2, 3)
a = np.asarray(t)  # array([1, 2, 3])

# 2. Zeros and Ones (1D and 2D)
arr_0 = np.zeros(5, dtype=int)     # array([0, 0, 0, 0, 0])
arr_1 = np.ones((2, 3))            # 2x3 float64 array of 1.0s

# 3. arange(start, stop, step)
step_arr = np.arange(10, 20, 2)    # array([10, 12, 14, 16, 18])

# 4. linspace(start, stop, num, endpoint)
lin_inc = np.linspace(10, 20, 5)                  # array([10., 12.5, 15., 17.5, 20.])
lin_exc = np.linspace(10, 20, 5, endpoint=False)  # array([10., 12., 14., 16., 18.])
```

### 3.2. Random Generation and Monte Carlo Risk Simulation

Deterministic ranges cannot model real-world uncertainty, such as fluctuating customer demand at FreshMart. NumPy's `np.random` module generates pseudo-random samples from probability distributions. Setting **`np.random.seed(1)`** fixes the internal random state so experiments remain reproducible.

- **`np.random.rand(d0, d1, ...)`**: Samples from a uniform distribution over $[0, 1)$.
    
- **`np.random.randint(low, high, size)`**: Samples discrete integers from `[low, high)`.
    
- **`np.random.normal(loc, scale, size)`**: Samples from a Gaussian (normal) distribution with mean $\mu$ (`loc`) and standard deviation $\sigma$ (`scale`).
    

```
import numpy as np

np.random.seed(1)

# Uniform [0, 1) matrix of shape (3, 2)
u = np.random.rand(3, 2)

# Discrete integers in [1, 5) of shape (2, 3)
ints = np.random.randint(low=1, high=5, size=(2, 3))

# 1,000 samples from Normal(mean=6, std=0.2)
norm_samples = np.random.normal(6, 0.2, 1000)
```

> [!example] Application: Monte Carlo Risk Analysis **Risk** is the likelihood of an undesirable outcome combined with its severity. **Monte Carlo simulation** evaluates how uncertain inputs impact business outputs by running thousands of simulated trials:
> 
> 1. **Develop a model** (e.g., $\text{Profit} = (\text{Price} - \text{Cost}) \times \text{Demand} - \text{Fixed Cost}$).
>     
> 2. **Assign probability distributions** to uncertain inputs (e.g., modeling daily Demand with `np.random.normal`).
>     
> 3. **Identify output variables** to evaluate (e.g., net profit).
>     
> 4. **Choose the number of trials** (e.g., $N = 10,000$ replications).
>     
> 5. **Generate the output table** across all trials using vectorized NumPy arrays.
>     
> 6. **Compute summary statistics** (mean, percentiles, confidence intervals, and histograms) to quantify downside risk.
>     

### 3.3. Indexing, Slicing, and Mutating Arrays

Once an array exists, you access or modify subsets using **zero-based indexing** (`0` to `length - 1`) and negative indexing (`-1` refers to the last element).

For 1D arrays, slicing follows the syntax `arr[start:stop:step]` (or uses a `slice(start, stop, step)` object). For multidimensional arrays, separate each axis with a comma: `arr[row_slice, col_slice]`.

```
import numpy as np

# 1D Indexing, Slicing, and Updating
arr_1d = np.array([88, 19, 46, 74, 94])
arr_1d[1] = 250               # Update index 1 -> [88, 250, 46, 74, 94]
print(arr_1d[-1])             # Last element -> 94

s = slice(1, 5, 2)            # Indices 1 and 3
print(arr_1d[s])              # [250, 74]

# 2D Slicing on a 6x6 grid
grid = np.arange(36).reshape(6, 6)
print(grid[0, 3:5])           # Row 0, cols 3..4 -> [3, 4]
print(grid[:, 2])             # All rows, col 2 -> [2, 8, 14, 20, 26, 32]
print(grid[2::2, ::2])        # Every 2nd row from 2, every 2nd col

# 3D Indexing: [sheet, row, col]
tensor_3d = np.arange(24).reshape(2, 3, 4)
print(tensor_3d[1, :, 2])     # Sheet 1, all rows, col 2 -> [14, 18, 22]
print(tensor_3d[1, 1, ...])   # Ellipsis (...) selects all remaining axes -> [16, 17, 18, 19]
```

> [!warning] Structural Mutation vs. Views Functions like `np.append(arr, values)`, `np.insert(arr, index, values)`, and `np.delete(arr, index)` do **not** modify a NumPy array in place because `ndarray` memory blocks have fixed sizes. Instead, they allocate and return a brand-new array, which makes repeated appending inside loops slow ($O(n^2)$ copying). Pre-allocate with `np.zeros` whenever possible.

### 3.4. Reshaping Dimensions

You can reorganize the same underlying data into a different dimensional layout without copying values, provided the total `size` remains constant:

- **`arr.shape = (new_rows, new_cols)`**: Mutates the array's shape metadata in place.
    
- **`arr.reshape(d0, d1, ...)`**: Returns a reshaped view of the array.
    

```
import numpy as np

a = np.arange(6)            # Shape: (6,)
b = a.reshape(2, 3)         # Shape: (2, 3) -> [[0, 1, 2], [3, 4, 5]]
b.shape = (3, 2)            # In-place change -> [[0, 1], [2, 3], [4, 5]]
```

## 4. Vectorized Arithmetic and Broadcasting

### 4.1. Universal Functions (`ufuncs`)

Writing a Python `for` loop to discount every price in a 10,000-element array defeats the purpose of NumPy. Instead, NumPy provides **universal functions (`ufuncs`)**—vectorized wrappers that execute element-wise operations in compiled C. Standard Python arithmetic operators automatically map to these `ufuncs`:

|   |   |   |   |
|---|---|---|---|
|**Operator**|**Equivalent ufunc**|**Operation**|**Example (x = np.array([0, 1, 2, 3]))**|
|`+`|`np.add`|Element-wise addition|`x + 5` $\rightarrow$ `[5, 6, 7, 8]`|
|`-`|`np.subtract`|Element-wise subtraction|`x - 5` $\rightarrow$ `[-5, -4, -3, -2]`|
|`-x`|`np.negative`|Unary negation|`-x` $\rightarrow$ `[0, -1, -2, -3]`|
|`*`|`np.multiply`|Element-wise multiplication|`x * 2` $\rightarrow$ `[0, 2, 4, 6]`|
|`/`|`np.divide`|True division|`x / 2` $\rightarrow$ `[0., 0.5, 1., 1.5]`|
|`//`|`np.floor_divide`|Floor (integer) division|`x // 2` $\rightarrow$ `[0, 0, 1, 1]`|
|`**`|`np.power`|Exponentiation|`x ** 2` $\rightarrow$ `[0, 1, 4, 9]`|
|`%`|`np.mod`|Modulus / remainder|`x % 2` $\rightarrow$ `[0, 1, 0, 1]`|

### 4.2. Broadcasting Rules

What happens when you add a 1D vector of store taxes `(4,)` to a 2D matrix of product prices `(3, 4)`? Without broadcasting, you would have to manually tile the vector into a `(3, 4)` matrix, wasting memory.

**Broadcasting** is NumPy's mechanism for performing arithmetic on arrays of different shapes by virtually stretching dimensions of size `1` without making physical memory copies. NumPy checks compatibility using a strict two-step rule:

1. **Pad dimensions on the left:** If the two arrays differ in `ndim`, prepend `1`s to the `shape` of the smaller-dimensional array until both shapes have the same length.
    
2. **Compare right-to-left:** Inspect each pair of dimensions from the trailing (rightmost) axis to the leading axis. Two dimensions are compatible if and only if:
    
    - They are **equal**, OR
        
    - One of them is **`1`**.
        

If any axis pair violates both conditions, NumPy raises a `ValueError: operands could not be broadcast together`.

```mermaid
flowchart LR
    A["Array A: (3, 4)<br/>Array B: (4,)"] --> B["Step 1: Pad B on left<br/>A: (3, 4)<br/>B: (1, 4)"]
    B --> C["Step 2: Check right-to-left<br/>Axis 1: 4 == 4 (OK)<br/>Axis 0: 3 vs 1 (OK, stretch 1->3)"]
    C --> D["Result Shape: (3, 4)"]
```

Let us test this rule on three shape combinations:

- **Case 1: Matrix `(2, 3)` + Vector `(2,)`** $\rightarrow$ **Incompatible.** Padding `(2,)` gives `(1, 2)`. Comparing the rightmost axis compares `3` vs. `2`—neither equal nor `1`.
    
- **Case 2: Matrix `(3, 2)` + Vector `(3,)`** $\rightarrow$ **Incompatible.** Padding `(3,)` gives `(1, 3)`. Rightmost axis compares `2` vs. `3`—fails. (To add a column vector to `(3, 2)`, reshape the vector to `(3, 1)` first).
    
- **Case 3: Matrix `(2, 3)` + 3D Tensor `(4, 2, 5)`** $\rightarrow$ **Incompatible.** Padding `(2, 3)` gives `(1, 2, 3)`. Rightmost axis compares `3` vs. `5`—fails.
    

```
import numpy as np

# Compatible example: (3, 4) + (4,) -> (3, 4)
prices = np.array([[1, 2, 3, 4],
                   [1, 1, 1, 1],
                   [2, 2, 2, 2]])
surcharge = np.array([2, 4, 6, 8])

print(prices + surcharge)
# [[ 3  6  9 12]
#  [ 3  5  7  9]
#  [ 4  6  8 10]]

# Column + Row broadcasting: (3, 1) + (3,) -> (3, 3)
col_vec = np.arange(3).reshape((3, 1))
row_vec = np.arange(3)
print(col_vec + row_vec)
# [[0 1 2]
#  [1 2 3]
#  [2 3 4]]
```

## 5. Statistical Analysis, Filtering, and Set Operations

### 5.1. Axis-Aware Aggregations and `NaN`-Safe Functions

Once FreshMart's sales matrix is computed, managers need summary metrics across stores or across days. NumPy's aggregation functions collapse an array along a specified **`axis`**:

- `axis=None` (default): Aggregates across every element in the entire array.
    
- `axis=0`: Collapses _down_ the rows, returning one summary value per column.
    
- `axis=1`: Collapses _across_ the columns, returning one summary value per row.
    

Real-world datasets frequently contain missing values represented as **`NaN` (Not a Number)**. Standard aggregations propagate `NaN` (returning `nan` if even one element is missing), whereas **`NaN`-safe variants** ignore missing entries.

|   |   |   |
|---|---|---|
|**Standard Function**|**NaN-Safe Variant**|**Description**|
|`np.sum`|`np.nansum`|Sum of elements|
|`np.prod`|`np.nanprod`|Product of elements|
|`np.mean`|`np.nanmean`|Arithmetic mean|
|`np.median`|`np.nanmedian`|Median (middle value of sorted elements)|
|`np.std`|`np.nanstd`|Standard deviation|
|`np.var`|`np.nanvar`|Variance|
|`np.min` / `np.amin`|`np.nanmin`|Minimum value|
|`np.max` / `np.amax`|`np.nanmax`|Maximum value|
|`np.argmin`|`np.nanargmin`|Index of minimum value|
|`np.argmax`|`np.nanargmax`|Index of maximum value|
|`np.percentile`|`np.nanpercentile`|Rank-based percentile statistics|
|`np.any` / `np.all`|_N/A_|Evaluates if any / all elements are `True`|

```
import numpy as np

sales = np.array([[3, 4, 5],
                  [4, 8, 9],
                  [4, 9, 7]])

print("Column sums (axis=0):", np.sum(sales, axis=0))  # [11, 21, 21]
print("Row std dev (axis=1):", np.std(sales, axis=1))  # [0.816..., 2.160..., 2.054...]
print("Overall median:", np.median(sales))             # 5.0
```

### 5.2. Correlation Coefficient

To test whether FreshMart's advertising spend ($x$) moves together with sales volume ($y$), we compute the **Pearson correlation coefficient (**$r$**)**:

$$r = \frac{\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{n}(x_i - \bar{x})^2 \sum_{i=1}^{n}(y_i - \bar{y})^2}}$$

where:

- $x_i, y_i$ are individual paired observations,
    
- $\bar{x}, \bar{y}$ are the sample means of $x$ and $y$, and
    
- $r \in [-1, 1]$ measures linear strength: $+1$ indicates complete positive correlation, $+0.8$ strong positive, $+0.6$ moderate positive, $0$ no linear correlation, $-0.6$ moderate negative, $-0.8$ strong negative, and $-1$ complete negative correlation.
    

`np.corrcoef(x, y)` returns a symmetric correlation matrix where the diagonal entries are `1.0` (self-correlation) and the off-diagonal entries give $r$:

```
import numpy as np

x = np.array([-2, -1, 0, 1, 2])
y = np.array([4, 1, 3, 2, 0])

rho = np.corrcoef(x, y)
print(rho)
# [[ 1.  -0.7]
#  [-0.7  1. ]]  -> Moderate-to-strong negative correlation (r = -0.7)
```

### 5.3. Sorting, Conditional Selection, and Set Logic

To filter outliers, rank top-performing stores, or compare product catalogs across branches, NumPy provides vectorized query tools:

1. **Sorting (`np.sort`):** Uses quicksort by default to sort in ascending order along the specified axis (last axis by default). To sort in descending order, negate the array before and after sorting: `-np.sort(-arr)`.
    
2. **Boolean Masking (`arr[condition]`):** Evaluates a comparison across all elements to produce a boolean mask, then extracts matching values.
    
3. **`np.where(condition, [x, y])`:**
    
    - With **one argument**, returns a tuple of index arrays where `condition` is `True`.
        
    - With **three arguments**, acts as a vectorized `if-else`: returns elements from `x` where `True`, and from `y` where `False`.
        
4. **`np.extract(condition, arr)`:** Directly returns a 1D array of elements satisfying `condition`.
    
5. **1D Set Operations:**
    
    - `np.intersect1d(ar1, ar2)`: Finds sorted common elements present in both arrays ($A \cap B$).
        
    - `np.setdiff1d(ar1, ar2)`: Finds sorted elements in `ar1` that are absent from `ar2` ($A - B$).
        

```
import numpy as np

scores = np.array([3, 1, 2, 4, 7, 3, 8, 9, 5, 6])

# Sorting ascending and descending
print("Ascending:", np.sort(scores))
print("Descending:", -np.sort(-scores))

# np.where as index finder vs. vectorized if-else
idx = np.where(scores >= 8)               # (array([6, 7]),)
scaled = np.where(scores < 5, scores, 10 * scores)

# np.extract for even numbers
evens = np.extract(np.mod(scores, 2) == 0, scores)  # [2, 4, 8, 6]

# Set operations comparing Store A and Store B product IDs
store_a = np.array([0, 10, 20, 40, 60, 80])
store_b = np.array([10, 30, 40, 50, 70])

print("Common IDs:", np.intersect1d(store_a, store_b))   # [10, 40]
print("Only in Store A:", np.setdiff1d(store_a, store_b)) # [0, 20, 60, 80]
```

### 5.4. Structured Arrays and Custom `dtype` Objects

Standard `ndarray` objects hold a single homogeneous primitive type. However, business records—such as an employee roster containing a name (string), age (integer), and weight (float)—combine multiple field types.

NumPy supports heterogeneous table-like structures through custom **`dtype`** definitions: `np.dtype(object, align=False, copy=False)`. Setting `align=True` pads fields to match C struct memory alignment for faster access. Each field is defined as a tuple `('field_name', 'type_code')` (e.g., `'S10'` for a 10-byte string, `'i4'` for 32-bit integer, `'f8'` for 64-bit float).

```
import numpy as np

# Define a structured schema for employee records
emp_dtype = np.dtype([('name', 'S10'), ('age', 'i4'), ('weight', 'f8')])

employees = np.array([('Brad', 33, 135.0),
                      ('Jane', 25, 105.0)], dtype=emp_dtype)

print(employees['name'])  # [b'Brad' b'Jane']
print(employees['age'])   # [33 25]
```

## 6. Matrix Algebra and Solving Linear Systems

### 6.1. Matrix Operations: Element-wise vs. Dot Product

When moving from tabular statistics to predictive modeling and optimization, matrices represent linear transformations. A common mistake in NumPy is confusing **element-wise multiplication (`*`)** with **true matrix multiplication (`@` or `np.dot`)**:

- **Addition (`A + B`) and Subtraction (`A - B`):** Require identical shapes and operate element-by-element.
    
- **Matrix Multiplication (`A @ B` or `np.dot(A, B)`):** Multiplies an $(m \times n)$ matrix $A$ by an $(n \times p)$ matrix $B$ to produce an $(m \times p)$ matrix, where entry $(i, j)$ is the dot product of row $i$ of $A$ and column $j$ of $B$.
    
- **Transpose (**$A^T$ **via `np.transpose(A)` or `A.T`):** Swaps rows and columns so an $(m \times n)$ matrix becomes $(n \times m)$.
    
- **Identity Matrix (**$I$ **via `np.eye(n)`):** An $(n \times n)$ square matrix with `1`s on the main diagonal and `0`s elsewhere, satisfying $AI = IA = A$.
    
- **Inverse / Pseudo-Inverse (**$A^{-1}$ **via `np.linalg.pinv(A)`):** Computes the Moore-Penrose pseudo-inverse of $A$, satisfying $A A^{-1} = I$ for invertible square matrices while remaining numerically stable even for singular or rectangular matrices.
    

```
import numpy as np

A = np.array([[1, 2, 3],
              [4, 5, 6]])       # Shape (2, 3)
B = np.array([[7, 8],
              [9, 10],
              [11, 12]])        # Shape (3, 2)

# Matrix multiplication (2x3) @ (3x2) -> (2x2)
# Entry [1, 1] = 4*8 + 5*10 + 6*12 = 154
prod = A @ B                    # Equivalent to np.dot(A, B)
print("Matrix product:\n", prod)

# Transpose (2x3) -> (3x2)
print("Transpose:\n", np.transpose(A))

# Identity and Pseudo-Inverse
I3 = np.eye(3)
sq = np.array([[2, 3], [4, 5]])
sq_inv = np.linalg.pinv(sq)
print("Pseudo-inverse:\n", sq_inv)
```

### 6.2. Solving Systems of Linear Equations

Many business allocation and pricing problems reduce to a system of linear equations. Suppose FreshMart needs to determine the unit base costs $(x, y, z)$ of three bundled gift baskets given total costs across three supplier invoices:

$$\begin{cases} 2x - y - z = 4 \\ 3x + 4y - 2z = 11 \\ 3x - 2y + 4z = 11 \end{cases}$$

We rewrite this system in matrix form $AX = B$:

$$A = \begin{pmatrix} 2 & -1 & -1 \\ 3 & 4 & -2 \\ 3 & -2 & 4 \end{pmatrix}, \quad X = \begin{pmatrix} x \\ y \\ z \end{pmatrix}, \quad B = \begin{pmatrix} 4 \\ 11 \\ 11 \end{pmatrix}$$

Multiplying both sides on the left by $A^{-1}$ isolates the unknown vector $X = A^{-1}B$:

```
import numpy as np

A = np.array([[2, -1, -1],
              [3,  4, -2],
              [3, -2,  4]])
B = np.array([4, 11, 11])

# Solve X = A^(-1) * B
X = np.dot(np.linalg.pinv(A), B)
print("Solution [x, y, z]:", X)  # [3. 1. 1.]
```

## 7. Putting It All Together

To see how these NumPy building blocks operate as a unified analytical pipeline, let us run an end-to-end simulation for **FreshMart** across 3 stores and 4 products:

1. **Data Initialization & Broadcasting:** We store base product prices in a 2D array `(3, 4)` and apply a store-wide promotional discount vector `(4,)` using broadcasting.
    
2. **Uncertainty Modeling (Monte Carlo):** We simulate 1,000 days of uncertain customer demand using `np.random.normal` and compute daily store revenue via matrix multiplication (`@`).
    
3. **Statistical Filtering & Risk Summary:** We aggregate mean revenue across stores (`axis=1`) and use `np.where` to flag days where revenue falls below a critical threshold.
    

```
import numpy as np

np.random.seed(1)

# 1. Base prices (3 stores x 4 products) and product-level discount (4,)
base_prices = np.array([[10.0, 20.0, 15.0, 30.0],
                        [10.5, 19.5, 15.0, 29.0],
                        [ 9.8, 20.2, 14.8, 31.0]])
discounts = np.array([1.0, 2.0, 0.5, 3.0])

# Broadcasting subtracts discounts (4,) from every store row (3, 4)
net_prices = base_prices - discounts

# 2. Simulate 1,000 days of demand for 4 products (4 products x 1,000 trials)
# Mean daily units: [100, 60, 80, 40], std dev: 10
simulated_demand = np.random.normal(loc=[[100], [60], [80], [40]], scale=10, size=(4, 1000))

# Matrix multiplication: (3 stores x 4 products) @ (4 products x 1000 days) -> (3 x 1000)
daily_revenue = net_prices @ simulated_demand

# 3. Aggregate across trials (axis=1) and evaluate risk (< $3,500 threshold)
mean_store_rev = np.mean(daily_revenue, axis=1)
low_rev_days = np.where(daily_revenue[0] < 3500)[0]

print("Mean daily revenue per store:", np.round(mean_store_rev, 2))
print("Store 0 high-risk days count (out of 1,000):", len(low_rev_days))
```

In the next chapter, we will see where raw NumPy arrays reach their limit—specifically when handling labeled columns, mixed string/numeric tables, date-time indexing, and SQL-style group-by operations—which leads directly to **Pandas**.

> [!note] Sources and scope
> 
> - **Primary source:** _Lecture 2: NumPy_ (`Lecture 2 - Numpy - SV-2026.pdf`, Python for Data Analysis course).
>     
> - **Additional sources:** Official NumPy Documentation on Broadcasting and Array Creation ([https://numpy.org/doc/stable/user/basics.broadcasting.html](https://numpy.org/doc/stable/user/basics.broadcasting.html "null")).
>     
> - **Limitations:** The source slides included a 30-minute in-class Jupyter exercise prompt (`numpy-ex2-2D.ipynb`) without problem statements; accordingly, no external exercise prompts were fabricated. For exact square non-singular linear systems, `np.linalg.solve(A, B)` is faster and more accurate in production than `np.linalg.pinv(A) @ B`, though `pinv` is preserved here to match the lecture's implementation.
>