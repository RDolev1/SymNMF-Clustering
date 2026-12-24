import sys
import numpy as np
import symnmfmodule


def print_matrix(matrix):
    """
    Print matrix (4 decimal places)
    Input: matrix- list of list of floats
    Output: None
    """
    for row in matrix:
        print(",".join(f"{val:.4f}" for val in row))


def parse_args():
    """
    Parse command line arguments
    Input: None
    Output: k (int), goal (string), file_name (string)
    """
    # Length of user CMD input
    if len(sys.argv) != 4:
        print("An Error Has Occurred")
        sys.exit(1)

    # k must be a natural number, zeros after the point are allowed
    int_part, dot, frac = sys.argv[1].removeprefix('+').partition('.')
    if not int_part.isdecimal() or frac.strip('0') != "":
        print("Incorrect number of clusters!")
        sys.exit(1)
    k = int(int_part)

    goal = sys.argv[2]
    valid_goals = ["symnmf", "sym", "ddg", "norm"]
    if goal not in valid_goals:
        print("An Error Has Occurred")
        sys.exit(1)

    return k, goal, sys.argv[3]


def read_data(file_name):
    """
    Read datapoints from text file
    Input: file_name (string)
    Output: mat (list of lists of floats)
    """
    try:
        with open(file_name, 'r') as f:
            mat = [[float(val) for val in line.strip().split(',')] for line in f if line.strip()]
            if not mat:
                raise ValueError()
            return mat
    except Exception:
        print("An Error Has Occurred")
        sys.exit(1)


def compute_h(mat, k):
    """
    Run the full SymNMF algorithm on the data points
    Input: mat (list of lists of floats), k (num of clusters)
    Output: final_H (list of lists of floats, n x k)
    """
    np.random.seed(1234)
    n = len(mat)

    # Calculate normalized similarity matrix W (from C module)
    W = symnmfmodule.norm(mat)

    # Initialize H (1.4.1): values in [0, 2 * sqrt(m / k)], m is the average of W
    m = np.mean(np.array(W))
    high_bound = 2 * np.sqrt(m / k)
    H = np.random.uniform(0.0, high_bound, (n, k)).tolist()

    # Optimize H with the C module
    return symnmfmodule.symnmf(W, H)


def main():
    """
    Main function, executes symnmf goals
    Input: None
    Output: None (prints result or errors)
    """
    k, goal, file_name = parse_args()
    mat = read_data(file_name)
    n = len(mat)

    if k >= n or k <= 1:
        print("Incorrect number of clusters!")
        sys.exit(1)

    # Choosing wanted C function
    try:
        if goal == "sym":
            result = symnmfmodule.sym(mat)
        elif goal == "ddg":
            result = symnmfmodule.ddg(mat)
        elif goal == "norm":
            result = symnmfmodule.norm(mat)
        else:
            result = compute_h(mat, k)
    except Exception:
        print("An Error Has Occurred")
        sys.exit(1)

    print_matrix(result)


if __name__ == "__main__":
    main()
