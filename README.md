# SymNMF Clustering

A clustering implementation based on Symmetric Non-negative Matrix Factorization (SymNMF), written in C with a Python interface and compared against K-Means.

## 🚀 Features

* **Similarity Matrix:** The `sym` goal computes the similarity between every two points, $`A_{ij} = e^{-\lVert x_i - x_j \rVert^2 / 2}`$, with zeros on the diagonal.
* **Diagonal Degree Matrix:** The `ddg` goal computes a diagonal matrix `D` holding the sum of each row of `A`.
* **Normalized Similarity Matrix:** The `norm` goal computes $`W = D^{-1/2} A D^{-1/2}`$.
* **SymNMF Factorization:** The `symnmf` goal finds a non-negative matrix `H` (n × k) such that $`H H^T`$ approximates `W`. Each point belongs to the cluster with the largest value in its row of `H`.
* **Comparison with K-Means:** `analysis.py` clusters the same data with both methods and reports their silhouette scores and the agreement between them (ARI).

## ⏱️ Time Complexities

| Operation | Time Complexity | Description |
| :--- | :--- | :--- |
| `sym` | O(n²d) | Distance between every two points. |
| `ddg` | O(n²d) | Builds `A`, then sums its rows. |
| `norm` | O(n²d + n³) | Dominated by dense matrix multiplication. |
| `symnmf` (one iteration) | O(n²k) | One update of `H`, up to 300 iterations. |
| K-Means (one iteration) | O(nkd) | Assigns points and updates centroids, up to 300 iterations. |

*n = number of points, d = dimension, k = number of clusters (k < n).*

## 📁 Project Structure

| File | Purpose |
| :--- | :--- |
| `symnmf.c`, `symnmf.h` | The algorithm and the C command-line program. |
| `symnmfmodule.c` | Python C API wrapper around the C functions. |
| `symnmf.py` | Python command-line interface. |
| `kmeans.py` | K-Means, used for comparison. |
| `analysis.py` | Compares SymNMF with K-Means. |
| `setup.py`, `Makefile` | Build the Python extension and the C program. |

## ⚙️ Build & Usage

Requires GCC, Python 3.9 or later, NumPy, scikit-learn and setuptools. The input is a text file with one point per line and comma-separated coordinates.

```bash
# Build the C program and the Python extension
make
python3 setup.py build_ext --inplace

# Python interface: goal is symnmf, sym, ddg or norm
python3 symnmf.py 3 symnmf points.txt

# C interface: goal is sym, ddg or norm
./symnmf norm points.txt

# Compare SymNMF with K-Means
python3 analysis.py 3 points.txt
```

## 🛠️ Implementation Details

* **Languages:** C (ANSI C90) and Python 3
* **Python C API:** `symnmfmodule.c` converts Python lists to C matrices and back, so Python can call the C functions directly.
* **Convergence:** The update of `H` stops after 300 iterations, or when the squared Frobenius norm of the change drops below `1e-4`.
* **Memory Management:** Matrices are allocated dynamically and freed explicitly in C.

## 👥 Author

* Roy Dolev
