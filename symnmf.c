#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "symnmf.h"
#define MAX_ITER 300     /* maximum number of H update iterations */
#define EPSILON 1e-4     /* convergence threshold for the squared F. norm of H(t+1) - H(t) */
#define BETA 0.5         /* beta of the H update rule (1.4.2) */
#define DENOM_EPS 1e-12  /* small value added to the denominator to avoid division by zero */


/*  Calculate distance between two points
    Input: p1,p2 (double arrays), d (dimension)
    Output: sum (squared distance)
*/
double squared_distance(double* p1, double* p2, int d) {
    double sum = 0.0;
    int i;
    double diff;

    for (i = 0; i < d; i++) {
        diff = p1[i] - p2[i];
        sum += diff * diff;
    }
    return sum; /*distance ^2*/
}


/*  Allocate memory for a matrix
    Input: r(num of rows), c(num of columns)
    Output: mat (pointer to the allocated matrix)
*/
double** allocate_matrix(int r, int c) {
    double** mat;
    int i, j;

    /* Allocate array of row pointers */
    mat = (double**)malloc(r * sizeof(double*));
    if (mat == NULL) {
        printf("An Error Has Occurred\n");
        exit(1);
    }

    /* Allocate memory for each row (columns) */
    for (i = 0; i < r; i++) {
        mat[i] = (double*)malloc(c * sizeof(double));
        if (mat[i] == NULL) {
            printf("An Error Has Occurred\n");
            /* Free previously allocated rows before exiting */
            for (j = 0; j < i; j++) {
                free(mat[j]);
            }
            free(mat);
            exit(1);
        }
    }

    return mat;
}


/*  Free allocated memory for a matrix
    Input: mat (matrix pointer), n (num of rows to free)
    Output: None
*/
void free_matrix(double** mat, int n) {
    int i;
    /* free each row */
    if (mat != NULL) {
        for (i = 0; i < n; i++) {
            free(mat[i]);
        }
        free(mat); /* free main pointer array */
    }
}


/*  Create the similarity matrix A (1.1)
    Input: points (2d array), n (num of points), d (dimension)
    Output: A (similarity matrix)
*/
double** sym(double** points, int n, int d) {
    double** A;
    int i, j;
    double dist;

    /* Allocate memory for n x n similarity matrix A */
    A = allocate_matrix(n, n);

    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            if (i == j) {
                A[i][j] = 0.0;
            } else {
                dist = squared_distance(points[i], points[j], d);
                A[i][j] = exp(-dist / 2.0);
            }
        }
    }
    return A;
}


/*  Create the Diagonal Degree Matrix D (1.2)
    Input: points (2d array of data), n (num of points), d (dimension)
    Output: D (degree matrix)
*/
double** ddg(double** points, int n, int d) {
    double** A;
    double** D;
    int i, j;
    double r_sum;

    A = sym(points, n, d);  /* Compute the similarity matrix A */

    D = allocate_matrix(n, n);  /* Allocate memory for n x n diagonal matrix D */

    for (i = 0; i < n; i++) {
        /* Calculate d_i, the sum of row i in A */
        r_sum = 0.0;
        for (j = 0; j < n; j++) {
            r_sum += A[i][j];
        }

        /* Input values into matrix D: r_sum on the diagonal, else 0 */
        for (j = 0; j < n; j++) {
            if (i == j) {
                D[i][j] = r_sum;
            } else {
                D[i][j] = 0.0;
            }
        }
    }

    free_matrix(A, n);  /* Free matrix A, created by 'sym' */
    return D;
}


/*  Multiply two matrices, with dimension check
    Input: M1, M2, and their dimensions (rows and columns of each one)
    Output: res (new matrix res = M1 * M2)
 */
double** multiply_matrices(double** M1, double** M2, int r1, int c1, int r2, int c2) {
    double** res;
    int i, j, k;
    double sum;

    /* Check if matrix dimensions allowed for multiplication */
    if (c1 != r2) {
        printf("An Error Has Occurred\n");
        exit(1);
    }

    res = allocate_matrix(r1, c2);

    for (i = 0; i < r1; i++) {
        for (j = 0; j < c2; j++) {
            sum = 0.0;
            for (k = 0; k < c1; k++) {
                sum += M1[i][k] * M2[k][j];
            }
            res[i][j] = sum;
        }
    }
    return res;
}


/*  Calculate normalized similarity matrix W (1.3)
    Input: points (2d array of data), n (num of points), d (dimension)
    Output: W (normalized similarity matrix)
*/
double** norm(double** points, int n, int d) {
    double **A, **D, **D_inv_sqrt, **temp, **W;
    int i, j;

    A = sym(points, n, d);
    D = ddg(points, n, d);
    D_inv_sqrt = allocate_matrix(n, n);

    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            if (i == j) {
                if (D[i][i] > 0.0) {
                    D_inv_sqrt[i][j] = 1.0 / sqrt(D[i][i]);
                } else {
                    D_inv_sqrt[i][j] = 0.0;
                }
            } else {
                D_inv_sqrt[i][j] = 0.0;
            }
        }
    }

    temp = multiply_matrices(D_inv_sqrt, A, n, n, n, n);    /* temp = D^{-1/2} * A  */
    W = multiply_matrices(temp, D_inv_sqrt, n, n, n, n);    /* W = temp * D^{-1/2} */

    /* Free intermediate resources */
    free_matrix(A, n);
    free_matrix(D, n);
    free_matrix(D_inv_sqrt, n);
    free_matrix(temp, n);

    return W;
}


/*  Create the transpose of a matrix
    Input: mat (matrix to transpose), r(num of rows), c(num of columns)
    Output: transposed matrix
*/
double** transpose_matrix(double** mat, int r, int c) {
    double** transposed = allocate_matrix(c, r);
    int i, j;
    for (i = 0; i < r; i++) {
        for (j = 0; j < c; j++) {
            transposed[j][i] = mat[i][j];
        }
    }
    return transposed;
}


/*  Calculate squared Frobenius norm between two matrices
    Input: M1, M2 (matrices to compare), r(num of rows), c(num of columns)
    Output: squared norm
*/
double squared_frobenius_norm(double** M1, double** M2, int r, int c) {
    double sum = 0.0;
    int i, j;
    double diff;
    for (i = 0; i < r; i++) {
        for (j = 0; j < c; j++) {
            diff = M1[i][j] - M2[i][j];
            sum += diff * diff;
        }
    }
    return sum;
}


/*  Single SymNMF iteration
    Input:  W (normalized matrix), H (current H), H_next (matrix to store result),
            n (num of points), k (num of clusters)
    Output: updates H_next
*/
void update_H_step(double** W, double** H, double** H_next, int n, int k) {
    int i, j;
    double **WH, **H_t, **Ht_H, **H_Ht_H;

    WH = multiply_matrices(W, H, n, n, n, k);
    H_t = transpose_matrix(H, n, k);
    Ht_H = multiply_matrices(H_t, H, k, n, n, k);
    H_Ht_H = multiply_matrices(H, Ht_H, n, k, k, k);

    for (i = 0; i < n; i++) {
        for (j = 0; j < k; j++) {
            /* Adding epsilon to the denominator, preventing division by zero, (1.4.2) */
            H_next[i][j] = H[i][j] * (1.0 - BETA + BETA * (WH[i][j] / (H_Ht_H[i][j] + DENOM_EPS)));
        }
    }

    free_matrix(WH, n);
    free_matrix(H_t, k);
    free_matrix(Ht_H, k);
    free_matrix(H_Ht_H, n);
}


/*  main SymNMF optimization (1.4)
    Input: W (normalized matrix), H (initial random H), n (num of points), k (num of clusters)
    Output: matrix H (final optimized H)
*/
double** symnmf(double** W, double** H, int n, int k) {
    int iter, i, j;
    double norm_val;
    double** H_next;

    H_next = allocate_matrix(n, k);

    for (iter = 0; iter < MAX_ITER; iter++) {
        update_H_step(W, H, H_next, n, k);
        norm_val = squared_frobenius_norm(H_next, H, n, k);

        /* Copy H_next to H for the next iteration */
        for (i = 0; i < n; i++) {
            for (j = 0; j < k; j++) {
                H[i][j] = H_next[i][j];
            }
        }

        /* Check for convergence */
        if (norm_val < EPSILON) {
            break;
        }
    }

    free_matrix(H_next, n);
    return H;
}


/*  Print matrix formatted to 4 decimal places
    Input: mat(matrix to print), r(num of rows), c(num of columns)
    Output: None
*/
void print_matrix(double** mat, int r, int c) {
    int i, j;

    for (i = 0; i < r; i++) {
        for (j = 0; j < c; j++) {
            printf("%.4f", mat[i][j]);
            if (j < c - 1) {
                printf(",");
            }
        }
        printf("\n");
    }
}


/*  Count the columns of the first line (number of commas + 1)
    Input: file (open input file)
    Output: number of columns
*/
int count_columns(FILE *file) {
    int ch, cols = 1;

    while ((ch = fgetc(file)) != '\n' && ch != EOF) {
        if (ch == ',') {
            cols++;
        }
    }
    return cols;
}


/*  Count the lines that contain data, ignoring blank lines
    Input: file (open input file)
    Output: number of rows
*/
int count_rows(FILE *file) {
    int ch, rows = 0, has_data = 0;

    while ((ch = fgetc(file)) != EOF) {
        if (ch == '\n') {
            rows += has_data;
            has_data = 0;
        } else if (ch != '\r') {
            has_data = 1;
        }
    }
    return rows + has_data;
}


/*  Read the values of the file into an allocated matrix
    Input: file (open input file), points (matrix), rows, cols
    Output: 1 on success, 0 if the file content is not valid
*/
int read_values(FILE *file, double **points, int rows, int cols) {
    int i, j;

    for (i = 0; i < rows; i++) {
        for (j = 0; j < cols; j++) {
            if (fscanf(file, "%lf", &points[i][j]) != 1) {
                return 0;
            }
            if (j < cols - 1 && fgetc(file) != ',') {
                return 0;
            }
        }
    }
    return 1;
}


/*  Load points from a text file into a matrix
    Input: filename (path to file), n_out (pointers for rows count), d_out (pointer for columns count)
    output: points (points matrix)
*/
double** load_data(const char *filename, int *n_out, int *d_out) {
    FILE *file;
    double **points;
    int rows, cols;

    file = fopen(filename, "r");
    if (file == NULL) {
        printf("An Error Has Occurred\n");
        exit(1);
    }

    cols = count_columns(file);
    rewind(file);
    rows = count_rows(file);
    if (rows == 0) {
        fclose(file);
        printf("An Error Has Occurred\n");
        exit(1);
    }

    points = allocate_matrix(rows, cols);
    rewind(file);
    if (!read_values(file, points, rows, cols)) {
        fclose(file);
        free_matrix(points, rows);
        printf("An Error Has Occurred\n");
        exit(1);
    }

    fclose(file);
    *n_out = rows;
    *d_out = cols;
    return points;
}


/*  Main function
    Input: argc, argv
    Output: status code (0-success, 1- error)
*/
int main(int argc, char *argv[]) {
    char *goal;
    char *filename;
    int n, d;
    double **points;
    double **result_matrix;

    /* Check for correct number of arguments */
    if (argc != 3) {
        printf("An Error Has Occurred\n");
        return 1;
    }

    goal = argv[1];
    filename = argv[2];

    /* Load points from the file. N and d are passed by reference */
    points = load_data(filename, &n, &d);

    /* Choosing a goal */
    if (strcmp(goal, "sym") == 0) {
        result_matrix = sym(points, n, d);
    }
    else if (strcmp(goal, "ddg") == 0) {
        result_matrix = ddg(points, n, d);
    }
    else if (strcmp(goal, "norm") == 0) {
        result_matrix = norm(points, n, d);
    }
    else {
        printf("An Error Has Occurred\n");
        free_matrix(points, n);
        return 1;
    }

    print_matrix(result_matrix, n, n);
    free_matrix(result_matrix, n);
    free_matrix(points, n);

    return 0;
}
