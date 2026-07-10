"""
Chuong trinh giai he dang chuan x = Bx + d bang phuong phap Gauss-Seidel.
||x* - x^(k)|| <= y / (1 - y) * ||x^(k) - x^(k-1)||_inf
Format file input:
  Dong 1      : n eps
  Dong 2..n+1 : n so cua tung hang ma tran B
  Dong n+2    : n so cua vector d
  Dong n+3    : n so cua vector X0, neu thieu thi dung vector 0

Vi du chay:
  python "gauss_seidel(x=Bx+d).py" input_chuan.inp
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

    B = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            B[i, j] = float(tokens[idx])
            idx += 1

    d = np.array([float(tokens[idx + j]) for j in range(n)])
    idx += n

    if idx + n <= len(tokens):
        X0 = np.array([float(tokens[idx + j]) for j in range(n)])
    else:
        X0 = np.zeros(n)

    return n, eps, B, d, X0


def print_matrix(name: str, M: np.ndarray):
    print(f"\n  {name}:")
    for row in M:
        print("    [" + "  ".join(f"{v:9.8f}" for v in row) + "]")


def print_vector(name: str, v: np.ndarray):
    print(f"\n  {name}: [{',  '.join(f'{x:9.8f}' for x in v)}]")


def format_vector(v: np.ndarray):
    return "[" + ",  ".join(f"{x:9.8f}" for x in v) + "]"


def split_iteration_matrix(B: np.ndarray):
    L = np.tril(B, k=-1)
    U = B - L
    return L, U


def gauss_seidel_iteration_matrix(B: np.ndarray):
    L, U = split_iteration_matrix(B)
    I = np.eye(B.shape[0])
    return np.linalg.solve(I - L, U)


def seidel_factor(B: np.ndarray):
    abs_B = np.abs(B)
    p_values = np.array([np.sum(abs_B[i, :i]) for i in range(B.shape[0])])
    q_values = np.array([np.sum(abs_B[i, i:]) for i in range(B.shape[0])])
    denominators = 1.0 - p_values

    if np.any(denominators <= 0):
        return np.inf, p_values, q_values

    y = np.max(q_values / denominators)
    return y, p_values, q_values


def convergence_info(B: np.ndarray):
    T = gauss_seidel_iteration_matrix(B)
    rho_T = np.max(np.abs(np.linalg.eigvals(T)))
    y, p_values, q_values = seidel_factor(B)

    print("\n  Phan tich hoi tu Gauss-Seidel cho x = Bx + d:")
    for i, (p_i, q_i) in enumerate(zip(p_values, q_values), start=1):
        print(f"    i={i}: p_i = {p_i:.8f}, q_i = {q_i:.8f}")
    print(f"    y      = max(q_i / (1 - p_i)) = {y:.8f}")
    print(f"    rho(T) = {rho_T:.8f}   {'< 1 -> hoi tu' if rho_T < 1 else '>= 1'}")

    return y, rho_T


def run_gauss_seidel(B: np.ndarray, d: np.ndarray, X0: np.ndarray, eps: float,
                     kmax: int = 10000):
    X = X0.copy()
    n = len(X0)
    y, rho_T = convergence_info(B)

    if rho_T >= 1:
        print("\n  rho(T) >= 1 nen bo qua lap Gauss-Seidel.")
        return X, 0

    if y < 1:
        print(f"\n  Dung danh gia sai so voi y = {y:.8f}")
    else:
        print("\n  Khong co y < 1, dung dieu kien dung thuc te ||dx||_inf <= eps.")

    print(f"\n  Bat dau lap Gauss-Seidel tu X0 = {np.round(X0, 4)}")

    for k in range(1, kmax + 1):
        X_new = X.copy()
        for i in range(n):
            sum_new = sum(B[i, j] * X_new[j] for j in range(i))
            sum_old = sum(B[i, j] * X[j] for j in range(i, n))
            X_new[i] = sum_new + sum_old + d[i]

        delta = np.linalg.norm(X_new - X, ord=np.inf)

        if y < 1:
            err_bound = y / (1 - y) * delta
            print(
                f"    k={k:4d}  X = {format_vector(X_new)}  "
                f"||dx||_inf = {delta:.3e},  danh gia sai so = {err_bound:.3e}"
            )
            if err_bound <= eps:
                print(f"    -> Hoi tu sau {k} buoc, danh gia sai so = {err_bound:.2e}")
                return X_new, k
        else:
            print(
                f"    k={k:4d}  X = {format_vector(X_new)}  "
                f"||dx||_inf = {delta:.3e}"
            )
            if delta <= eps:
                print(f"    -> Dung sau {k} buoc vi ||dx||_inf <= eps")
                return X_new, k

        X = X_new

    print(f"  Chua hoi tu sau {kmax} buoc!")
    return X, kmax


def print_exact_solution(B: np.ndarray, d: np.ndarray):
    I = np.eye(B.shape[0])
    try:
        X_exact = np.linalg.solve(I - B, d)
    except np.linalg.LinAlgError:
        print("\n  Khong tinh duoc nghiem chinh xac vi I - B suy bien.")
        return

    print_vector("Nghiem chinh xac numpy cua (I - B)x = d", X_exact)


def main():
    filepath = sys.argv[1] if len(sys.argv) > 1 else "Equation1.inp"

    print(f"\n{'=' * 52}")
    print(f"  GAUSS-SEIDEL CHUAN x = Bx + d - doc du lieu tu: {filepath}")
    print(f"{'=' * 52}")

    n, eps, B, d, X0 = read_input(filepath)
    print(f"\n  n = {n},  eps = {eps}")
    print_matrix("Ma tran B", B)
    print_vector("Vector d", d)
    print_vector("Vector X0", X0)

    X, _ = run_gauss_seidel(B, d, X0, eps)
    print_vector("Nghiem Gauss-Seidel", X)
    print_exact_solution(B, d)
    print(f"{'=' * 52}\n")


if __name__ == "__main__":
    main()
