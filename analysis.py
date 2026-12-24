import sys
import numpy as np
from sklearn.metrics import silhouette_score, adjusted_rand_score
import symnmfmodule
import kmeans


def parse_args():
    """
    parse command line arguments for the analysis program
    Input: None (read from sys.argv)
    Output: k (int), file_name (string)
    """
    # check num of arguments
    if len(sys.argv) != 3:
        print("An Error Has Occurred")
        sys.exit(1)

    # k must be a natural number, zeros after the point are allowed
    int_part, dot, frac = sys.argv[1].removeprefix('+').partition('.')
    if not int_part.isdecimal() or frac.strip('0') != "":
        print("Incorrect number of clusters!")
        sys.exit(1)
    k = int(int_part)

    return k, sys.argv[2]


def read_data(file_name):
    """
    Read data points from text file
    Input: file_name (string)
    Output: mat X (list of lists of floats)
    """
    try:
        # Read the file and convert it to a list of lists of floats
        with open(file_name, 'r') as f:
            mat = [[float(val) for val in line.strip().split(',')] for line in f if line.strip()]
            if not mat:
                raise ValueError()
            return mat
    except Exception:
        print("An Error Has Occurred")
        sys.exit(1)


def run_symnmf(mat, k):
    """
    Run SymNMF and cluster each point by the max value of its row (1.5)
    Input: mat(list of lists of floats), k(num of clusters)
    Output: labels (list of ints)
    """
    np.random.seed(1234)
    # Calculate normalized similarity matrix W (C module)
    W = symnmfmodule.norm(mat)

    # Initialize H (1.4.1): values in [0, 2 * sqrt(m / k)], m is the average of W
    m = np.mean(np.array(W))
    H = np.random.uniform(0.0, 2 * np.sqrt(m / k), (len(mat), k)).tolist()

    # Optimize H with the C module, then pick the max of each row
    H = symnmfmodule.symnmf(W, H)
    return np.argmax(np.array(H), axis=1).tolist()


def main():
    """
    Main function to analyze and compare symnmf and k-means algorithms
    Input: None
    Output: None (print the silhouette score for both algorithms and the ARI score)
    """
    k, file_name = parse_args()
    mat = read_data(file_name)
    n = len(mat)

    if k >= n or k <= 1:
        print("Incorrect number of clusters!")
        sys.exit(1)

    try:
        # SymNMF Execution
        symnmf_labels = run_symnmf(mat, k)
        # Calculate with KMeans using external kmeans.py module
        kmeans_labels = kmeans.fit(mat, k, iters=300, eps=1e-4)

        # Metrics Calculation using sklearn
        nmf_score = silhouette_score(mat, symnmf_labels)
        kmeans_score = silhouette_score(mat, kmeans_labels)
        ari = adjusted_rand_score(symnmf_labels, kmeans_labels)
    except Exception:
        print("An Error Has Occurred")
        sys.exit(1)

    # Output formatted to 4 decimal places
    print(f"nmf: {nmf_score:.4f}")
    print(f"kmeans: {kmeans_score:.4f}")
    print(f"ari: {ari:.4f}")


if __name__ == "__main__":
    main()
