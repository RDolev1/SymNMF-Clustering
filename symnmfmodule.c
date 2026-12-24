#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "symnmf.h"


/*  Convert C matrix to Python list of lists
    Input: mat (2d double array), r (num of rows), c (num of columns)
    Output: py_mat (python list of lists representing the matrix)
*/
static PyObject* convert_c_to_python(double** mat, int r, int c) {
    int i, j;
    PyObject* py_mat, *py_row, *py_val;

    /* Create the main Python list (rows) */
    py_mat = PyList_New(r);
    if (py_mat == NULL) {
        return NULL;
    }

    for (i = 0; i < r; i++) {
        /* Create a new Python list for the current row */
        py_row = PyList_New(c);
        if (py_row == NULL) {
            Py_DECREF(py_mat); /* Free previously allocated list */
            return NULL;
        }

        for (j = 0; j < c; j++) {
            /* Convert C double to Python Float */
            py_val = PyFloat_FromDouble(mat[i][j]);
            if (py_val == NULL) {
                Py_DECREF(py_row); /* Free previously allocated list */
                Py_DECREF(py_mat); /* Free previously allocated list */
                return NULL;
            }
            PyList_SetItem(py_row, j, py_val);    /* Insert value into the row  */
        }

        PyList_SetItem(py_mat, i, py_row);   /* Insert row into the matrix */
    }
    return py_mat;
}


/*  Convert Python list of lists to C matrix
    Input: py_list (Python object), r_out (pointer to rows), c_out (pointer to columns)
    Output: mat (allocated double array, C matrix)
*/
static double** convert_python_to_c(PyObject *py_list, int *r_out, int *c_out) {
    int rows, cols, i, j;
    double **mat;
    PyObject *py_row, *py_item;

    /* Get the number of rows from the main list */
    rows = PyList_Size(py_list);

    /* Get the number of columns from the first row */
    py_row = PyList_GetItem(py_list, 0);
    cols = PyList_Size(py_row);

    /* Allocate memory using the function from symnmf.c */
    mat = allocate_matrix(rows, cols);

    /* Extract values from the Python list into the C matrix */
    for (i = 0; i < rows; i++) {
        py_row = PyList_GetItem(py_list, i);
        for (j = 0; j < cols; j++) {
            py_item = PyList_GetItem(py_row, j);
            mat[i][j] = PyFloat_AsDouble(py_item); /* Convert Python Float to C double */
        }
    }

    *r_out = rows;
    *c_out = cols;
    return mat;
}


/*  Run a goal that gets the data points and returns an n x n matrix
    Input: args (Python arguments containing the data points), goal (C function to run)
    Output: py_res (Python list of lists containing the result matrix)
*/
static PyObject* run_goal(PyObject *args, double** (*goal)(double**, int, int)) {
    PyObject *py_points, *py_res;
    double **points, **res_mat;
    int n, d;

    /* Parse the incoming Python arguments */
    if (!PyArg_ParseTuple(args, "O", &py_points)) {
        return NULL; /* Parsing failed */
    }

    /* Convert Python list to C matrix */
    points = convert_python_to_c(py_points, &n, &d);
    if (points == NULL) {
        return NULL;
    }

    /* C function calculates result matrix and convert to a Python list */
    res_mat = goal(points, n, d);
    py_res = convert_c_to_python(res_mat, n, n);

    /* Free C memory */
    free_matrix(points, n);
    free_matrix(res_mat, n);

    return py_res;
}


/*  Wrapper function for sym
    Input: self, args (Python arguments containing the data points)
    Output: py_res (Python list of lists containing the result matrix)
*/
static PyObject* symnmf_sym(PyObject *self, PyObject *args) {
    return run_goal(args, sym);
}


/*  Wrapper function for ddg
    Input: self, args (Python arguments containing the data points)
    Output: py_res (Python list of lists containing the result matrix)
*/
static PyObject* symnmf_ddg(PyObject *self, PyObject *args) {
    return run_goal(args, ddg);
}


/*  Wrapper function for norm
    Input: self, args (Python arguments containing the data points)
    Output: py_res (python list of lists containing the result matrix)
 */
static PyObject* symnmf_norm(PyObject *self, PyObject *args) {
    return run_goal(args, norm);
}


/*  Wrapper function for symnmf
    Input: self, args (Python arguments containing W and initial H matrices)
    Output: py_res (Python list of lists containing the final optimized H matrix)
*/
static PyObject* symnmf_symnmf(PyObject *self, PyObject *args) {
    PyObject *py_W, *py_H, *py_res;
    double **W, **H, **res_mat;
    int n, k, temp_cols, temp_n;

    /* Parse the incoming Python arguments. "OO" for Two Objects */
    if (!PyArg_ParseTuple(args, "OO", &py_W, &py_H)) {
        return NULL;
    }

    /* Convert Python list W to C matrix */
    W = convert_python_to_c(py_W, &n, &temp_cols);
    if (W == NULL) {
        return NULL;
    }

    /* Convert Python list H to C matrix */
    H = convert_python_to_c(py_H, &temp_n, &k);
    if (H == NULL) {
        free_matrix(W, n); /* Free W if H fails */
        return NULL;
    }

    /* W must be square and H must have a row for each point */
    if (n != temp_cols || n != temp_n) {
        free_matrix(W, n);
        free_matrix(H, temp_n);
        PyErr_SetString(PyExc_ValueError, "An Error Has Occurred");
        return NULL;
    }

    /* C function to optimize H */
    res_mat = symnmf(W, H, n, k);

    /* Convert the result, optimized H matrix, to a Python list */
    py_res = convert_c_to_python(res_mat, n, k);

    free_matrix(W, n);
    /* symnmf function returns pointer to H, result_matrix and H point to the same memory.
        Freeing result_matrix frees H. */
    free_matrix(res_mat, n);

    return py_res;
}


/* Method def array for Python */
static PyMethodDef symnmfMethods[] = {
    {"sym", (PyCFunction)symnmf_sym, METH_VARARGS,
    PyDoc_STR("sym(X): X - list of N data points (lists of floats).\n"
              "Returns the N x N similarity matrix A (list of lists)")},
    {"ddg", (PyCFunction)symnmf_ddg, METH_VARARGS,
    PyDoc_STR("ddg(X): X - list of N data points (lists of floats).\n"
              "Returns the N x N diagonal degree matrix D (list of lists)")},
    {"norm", (PyCFunction)symnmf_norm, METH_VARARGS,
    PyDoc_STR("norm(X): X - list of N data points (lists of floats).\n"
              "Returns the N x N normalized similarity matrix W (list of lists)")},
    {"symnmf", (PyCFunction)symnmf_symnmf, METH_VARARGS,
    PyDoc_STR("symnmf(W, H): W - N x N normalized similarity matrix,\n"
              "H - initial N x k matrix (lists of floats).\n"
              "Returns the optimized N x k matrix H (list of lists)")},
    {NULL, NULL, 0, NULL} /* Sentinel */
};


/* Module def */
static struct PyModuleDef symnmfmodule = {
    PyModuleDef_HEAD_INIT,
    "symnmfmodule", /* name of module */
    NULL,
    -1,
    symnmfMethods
};


/* Module initialization function */
PyMODINIT_FUNC PyInit_symnmfmodule(void) {
    PyObject *m;
    m = PyModule_Create(&symnmfmodule);
    if (!m) {
        return NULL;
    }
    return m;
}
