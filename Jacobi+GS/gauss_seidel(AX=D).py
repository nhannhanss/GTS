"""
Chuong trinh giai he AX = b bang phuong phap Gauss-Seidel.

Format file input:
  Dong 1      : n eps
  Dong 2..n+1 : n so cua tung hang ma tran A
  Dong n+2    : n so cua vector b
  Dong n+3    : n so cua vector X0, neu thieu thi dung vector 0
"""

import sys
from pathlib import Path

import numpy as np


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


def read_input(filepath: str):
    filepath = Path(filepath)
    if not filepath.is_absolute() and not filepath.exists():
        filepath = Path(__file__).resolve().parent / filepath

    with open(filepath, encoding="utf-8") as f:
        tokens = f.read().split()

    idx = 0
    n = int(tokens[idx])
    idx += 1
    eps = float(tokens[idx])
    idx += 1

    A = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            A[i, j] = float(tokens[idx])
            idx += 1

    b = np.array([float(tokens[idx + j]) for j in range(n)])
    idx += n

    if idx + n <= len(tokens):
        X0 = np.array([float(tokens[idx + j]) for j in range(n)])
    else:
        X0 = np.zeros(n)

    return n, eps, A, b, X0


def print_matrix(name: str, M: np.ndarray):
    print(f"\n  {name}:")
    for row in M:
        print("    [" + "  ".join(f"{v:9.5f}" for v in row) + "]")


def print_vector(name: str, v: np.ndarray):
    print(f"\n  {name}: [{',  '.join(f'{x:9.5f}' for x in v)}]")


def format_vector(v: np.ndarray):
    return "[" + ",  ".join(f"{x:9.5f}" for x in v) + "]"


def diagonal_dominance_type(A: np.ndarray):
    """Return 1 for row dominance, 2 for column dominance, 0 otherwise."""
    diag_abs = np.abs(np.diag(A))
    row_off_diag = np.sum(np.abs(A), axis=1) - diag_abs
    col_off_diag = np.sum(np.abs(A), axis=0) - diag_abs

    if np.all(diag_abs > row_off_diag):
        return 1
    if np.all(diag_abs > col_off_diag):
        return 2
    return 0


def gauss_seidel_matrices(A: np.ndarray, b: np.ndarray):
    """Convert AX = b to X = CX + d as in the document."""
    diag = np.diag(A)
    if np.any(np.isclose(diag, 0.0)):
        raise ValueError("Phan tu tren duong cheo chinh bang 0, khong the bien doi X = CX + d.")

    C = -A / diag[:, None]
    np.fill_diagonal(C, 0.0)
    d = b / diag
    return C, d


def seidel_factor(C: np.ndarray):
    """y = max_i q_i / (1 - p_i), with p_i lower and q_i upper sums."""
    abs_C = np.abs(C)
    p_values = np.array([np.sum(abs_C[i, :i]) for i in range(C.shape[0])])
    q_values = np.array([np.sum(abs_C[i, i:]) for i in range(C.shape[0])])
    denominators = 1.0 - p_values

    if np.any(denominators <= 0):
        return np.inf, p_values, q_values

    y = np.max(q_values / denominators)
    return y, p_values, q_values


def norm_order_from_dominance(dominance_type: int):
    # In the document: p = 1 means infinity norm, p = 2 means 1-norm.
    return np.inf if dominance_type == 1 else 1


def convergence_info(C: np.ndarray, dominance_type: int):
    y, p_values, q_values = seidel_factor(C)

    print("\n  Phan tich hoi tu theo cong thuc trong tai lieu:")
    if dominance_type == 1:
        print("    Ma tran cheo troi hang -> dung chuan vo cung.")
    elif dominance_type == 2:
        print("    Ma tran cheo troi cot -> dung chuan 1.")
    else:
        print("    Ma tran khong cheo troi hang/cot theo dieu kien cua tai lieu.")

    for i, (p_i, q_i) in enumerate(zip(p_values, q_values), start=1):
        print(f"    i={i}: p_i = {p_i:.6f}, q_i = {q_i:.6f}")
    print(f"    y = max(q_i / (1 - p_i)) = {y:.6f}")

    return y


def run_gauss_seidel(C: np.ndarray, d: np.ndarray, X0: np.ndarray, eps: float,
                     dominance_type: int, y: float, kmax: int = 10000):
    X = X0.copy()
    n = len(X0)
    norm_ord = norm_order_from_dominance(dominance_type)
    norm_name = "||dx||_inf" if norm_ord == np.inf else "||dx||_1"
    eps2 = eps / 2.0

    if dominance_type == 0:
        print("\n  Khong lap: ma tran khong thoa dieu kien cheo troi trong tai lieu.")
        return X, 0
    if y >= 1:
        print("\n  Khong lap: y >= 1 nen khong thoa dieu kien hoi tu trong tai lieu.")
        return X, 0

    print(f"\n  Bat dau lap Gauss-Seidel tu X0 = {np.round(X0, 4)}")
    print(f"    y = {y:.6f}, eps2 = eps/2 = {eps2:.6e}")

    for k in range(1, kmax + 1):
        X_new = X.copy()
        for i in range(n):
            sum_new = sum(C[i, j] * X_new[j] for j in range(i))
            sum_old = sum(C[i, j] * X[j] for j in range(i, n))
            X_new[i] = sum_new + sum_old + d[i]

        delta = np.linalg.norm(X_new - X, ord=norm_ord)
        err_bound = y / (1 - y) * delta

        print(
            f"    k={k:4d}  X = {format_vector(X_new)}  "
            f"{norm_name} = {delta:.3e},  danh gia sai so = {err_bound:.3e}"
        )

        if err_bound <= eps2:
            print(f"    -> Hoi tu sau {k} buoc, danh gia sai so = {err_bound:.2e}")
            return X_new, k

        X = X_new

    print(f"  Chua hoi tu sau {kmax} buoc!")
    return X, kmax


def main():
    filepath = sys.argv[1] if len(sys.argv) > 1 else "Equation1.inp"

    print(f"\n{'═' * 52}")
    print(f"  GAUSS-SEIDEL - đọc dữ liệu từ: {filepath}")
    print(f"{'═' * 52}")

    n, eps, A, b, X0 = read_input(filepath)
    print(f"\n  n = {n},  ε = {eps}")
    print_matrix("Ma trận A", A)
    print_vector("Vector b", b)
    print_vector("Vector X0", X0)

    dominance_type = diagonal_dominance_type(A)
    C, d = gauss_seidel_matrices(A, b)
    print_matrix("C", C)
    print_vector("d", d)

    y = convergence_info(C, dominance_type)
    X, _ = run_gauss_seidel(C, d, X0, eps, dominance_type, y)
    print_vector("Nghiệm Gauss-Seidel", X)

    X_exact = np.linalg.solve(A, b)
    print_vector("Nghiệm chính xác (numpy)", X_exact)
    print(f"{'═' * 52}\n")


if __name__ == "__main__":
    main()
