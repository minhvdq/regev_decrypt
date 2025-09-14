import os
import numpy as np

def read_row(line):
    row = []
    strs = line.split(' ')

    for s in strs:
        s = s.strip()
        if(s == ''): 
            continue
        row.append(int(s))
    # print(len(col))
    return row

def extract_paras_from_file(file_path):
    try:
        with open(file_path, 'r') as file: 
            file.readline()
            line = file.readline()
            A = []
            while line != '':
                line.strip()
                if(line[-1] == '\n'):
                    line = line[:-1]
                if not line.startswith('[') or not line.endswith(']'):
                    break

                row = read_row(line[1: -1])
                A .append(row)
                line = file.readline()
            A = np.array(A)

            line = file.readline()
            B = []
            while line != '':
                line.strip()
                if(line[-1] == '\n'):
                    line = line[:-1]
                if not line.startswith('[') or not line.endswith(']'):
                    break
                B.append(int(line[1: -1].strip()))
                line = file.readline()
            B = np.array(B)

            c_0 = []
            c_1 = []
            index = 0
            while line != '':
                line = line.strip()
                if line.endswith('\n'):
                    line = line[:-1]
                line = line.strip()
                if not line.startswith('[') or not line.endswith(']'):
                    line = file.readline()
                    continue
                if line == '':
                    break
                if index % 2 == 0:
                    row = read_row(line[1: -1])
                    c_0.append(row)
                else:
                    num = int(line[1: -1].strip())
                    c_1.append(num)
                index += 1
                line = file.readline()
            c_0 = np.array(c_0)
            c_1 = np.array(c_1)

            return A, B, c_0, c_1
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
    except Exception as e:
        print(f"An error occurred: {e}")

def _modinv(a, q):
    """Modular inverse of a (mod q); raises if not invertible."""
    a = int(a % q)
    if a == 0:
        raise np.linalg.LinAlgError("Zero has no modular inverse mod q.")
    # Python's pow supports modular inverse when the exponent is -1
    return pow(a, -1, q)

def gaussian_elimination(A, B, q=3329):
    """
    Solve Ax = B over Z_q using Gaussian elimination (row operations mod q).
    Returns x (n,) with entries in [0, q-1].
    Raises LinAlgError if the system is singular (no unique solution) mod q.
    """
    A = np.array(A, dtype=np.int64, copy=True)
    B = np.array(B, dtype=np.int64, copy=True).reshape(-1)

    # Basic checks
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square matrix.")
    if B.ndim != 1 or B.shape[0] != A.shape[0]:
        raise ValueError("B must be a 1D vector with length equal to A's dimension.")

    n = A.shape[0]
    A %= q
    B %= q

    # Forward elimination with modular pivoting (find any nonzero pivot mod q)
    for i in range(n):
        # Find a pivot row r with A[r, i] != 0 (mod q)
        r = None
        for k in range(i, n):
            if A[k, i] % q != 0:
                r = k
                break
        if r is None:
            raise np.linalg.LinAlgError("Matrix is singular (no nonzero pivot) mod q.")

        # Swap rows if needed
        if r != i:
            A[[i, r]] = A[[r, i]]
            B[[i, r]] = B[[r, i]]

        # Normalize pivot row so that A[i, i] == 1 (mod q)
        inv_pivot = _modinv(A[i, i], q)
        A[i, i:] = (A[i, i:] * inv_pivot) % q
        B[i]     = (B[i] * inv_pivot) % q

        # Eliminate entries below pivot
        for j in range(i + 1, n):
            factor = A[j, i] % q
            if factor != 0:
                A[j, i:] = (A[j, i:] - factor * A[i, i:]) % q
                B[j]     = (B[j] - factor * B[i]) % q

    x = np.zeros(n, dtype=np.int64)
    for i in range(n - 1, -1, -1):
        # sum_{k=i+1}^{n-1} A[i,k]*x[k] (mod q)
        s = int((A[i, i+1:] * x[i+1:]).sum() % q)
        denom = A[i, i] % q  # should be 1, but invert in case of numeric drift
        if denom == 0:
            raise np.linalg.LinAlgError("Singular matrix during back substitution mod q.")
        inv_denom = _modinv(denom, q)
        x[i] = ((B[i] - s) * inv_denom) % q

    return x  # entries in [0, q-1]

def dot_product(x_1, x_2, q=3329):
    if(x_1.shape[0] != x_2.shape[0]):
        print("Invalid x_1, x_2")
        return
    return (x_1 * x_2).sum() % q

def matrix_mult(A, B):
    """
    Performs standard matrix multiplication of two matrices, A and B.

    Parameters:
    A (numpy.ndarray): The first matrix.
    B (numpy.ndarray): The second matrix.

    Returns:
    numpy.ndarray: The resulting product matrix.
    """
    # Check if the matrices can be multiplied. The number of columns in A
    # must be equal to the number of rows in B.
    if A.shape[1] != B.shape[0]:
        print("Error: Incompatible matrix dimensions for multiplication.")
        print(f"Matrix A has {A.shape[1]} columns, but B has {B.shape[0]} rows.")
        return None

    # Use the NumPy '@' operator for matrix multiplication, which is
    # a clean and efficient way to perform the operation.
    return A @ B

def matrix_mult_mod(A, B, q):
    """
    Performs matrix multiplication and applies a modulus 'q' to the result.
    This is often used in cryptographic or specific mathematical applications.

    Parameters:
    A (numpy.ndarray): The first matrix.
    B (numpy.ndarray): The second matrix.
    q (int): The modulus value.

    Returns:
    numpy.ndarray: The resulting matrix with each element modulo q.
    """
    # First, perform the standard matrix multiplication.
    result = matrix_mult(A, B)

    # If the multiplication was successful, apply the modulus to each element.
    if result is not None:
        return np.mod(result, q)
    else:
        return None


def main():
    A, B, c_0, c_1 = extract_paras_from_file("./CT.txt")
    s = gaussian_elimination(A, B)
    # print(s)
    
    q = 3329
    thesh = q // 4
    result = []

    for i in range(len(c_0)):
        val = c_1[i] - dot_product(c_0[i], s)
        if(abs(val) <= thesh):
            result.append(0)
        else:
            result.append(1)
    print(result)
main()
