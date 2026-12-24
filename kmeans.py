def euclidean_distance(p, q):
    """
    Calculate the Euclidean distance between two points
    Input: p, q- datapoints to compare (lists of floats)
    Outputs: distance between p and q (float)
    """
    total = 0.0
    for x in range(len(p)):
        total += (p[x]-q[x])**2
    return total**0.5


def fit(datapoints, k, iters=300, eps=1e-4):
    """
    Kmeans clustering (HW1), the initial centroids are the first k points
    Input: datapoints (lists of lists), k- num of clusters, iters- max iterations, eps- epsilon
    Output: assignments- final cluster index for each point (list of ints)
    """
    N = len(datapoints)
    dim = len(datapoints[0])
    centroids = [point.copy() for point in datapoints[:k]]
    old_centroids = [point.copy() for point in datapoints[:k]]
    assignments = [-1] * N
    iteration = 0

    while iteration < iters:    # Main while loop - stops by number of iterations or epsilon
        for j in range(N):
            min_index = 0
            index_val = euclidean_distance(centroids[0], datapoints[j])
            for i in range(1, k):
                curr_val = euclidean_distance(centroids[i], datapoints[j])
                if curr_val < index_val:
                    index_val = curr_val
                    min_index = i
            assignments[j] = min_index  # Store the cluster index for the current point

        for idx in range(k):
            curr_cent = [0.0] * dim
            size = 0
            for i in range(N):
                if assignments[i] == idx:
                    size += 1
                    for j in range(dim):
                        curr_cent[j] += datapoints[i][j]
            if size > 0:    # empty cluster keeps its previous centroid (HW1 forum)
                centroids[idx] = [x / size for x in curr_cent]

        deltas = [euclidean_distance(centroids[i], old_centroids[i]) for i in range(k)]

        if all(delta < eps for delta in deltas):
            break

        old_centroids = [c[:] for c in centroids]
        iteration += 1

    return assignments
