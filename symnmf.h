#ifndef SYMNMF_H_
#define SYMNMF_H_

/*  Calculate the similarity matrix (1.1)
    Input: points (2d array), n (num of rows), d (num of columns)
    Output: similarity matrix A
*/
double** sym(double** points, int n, int d);

/*  Calculate the Diagonal Degree Matrix (1.2)
    Input: points (2d array), n (num of rows), d (num of columns)
    Output: diagonal degree matrix D
*/
double** ddg(double** points, int n, int d);

/*  Calculate the normalized similarity matrix (1.3)
    Input: points (2d array), n (num of rows), d (num of columns)
    Output: normalized similarity matrix W
*/
double** norm(double** points, int n, int d);

/*  Algorithm to optimize matrix H (1.4)
    Input:  W (normalized similarity matrix), H (initial matrix),
            n (num of rows), k (num of clusters)
    Output: optimized matrix H
*/
double** symnmf(double** W, double** H, int n, int k);

/*  Function to free allocated matrices
    Input: matrix (2d array), n (num of rows)
    Output: None
*/
void free_matrix(double** matrix, int n);

/*  Function to allocate memory for a matrix
    Input: rows (int), cols (int)
    Output: pointer to allocated 2d array
*/
double** allocate_matrix(int rows, int cols);

#endif
