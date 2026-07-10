"""
Chuong trinh giai he dang chuan x = Bx + d bang phuong phap Jacobi.

Format file input:
  Dong 1      : n eps
  Dong 2..n+1 : n so cua tung hang ma tran B
  Dong n+2    : n so cua vector d
  Dong n+3    : n so cua vector X0, neu thieu thi dung vector 0

Vi du chay:
  python "jacobi(x=Bx+d).py" input_chuan.inp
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


def convergence_info(B: np.ndarray):
    norm1 = np.linalg.norm(B, 1)
    norm_inf = np.linalg.norm(B, np.inf)
    rho = np.max(np.abs(np.linalg.eigvals(B)))

    print("\n  Phan tich hoi tu Jacobi cho x = Bx + d:")
    print(f"    ||B||_1   = {norm1:.8f}   {'< 1 -> hoi tu' if norm1 < 1 else '>= 1'}")
    print(f"    ||B||_inf = {norm_inf:.8f}   {'< 1 -> hoi tu' if norm_inf < 1 else '>= 1'}")
    print(f"    rho(B)    = {rho:.8f}   {'< 1 -> hoi tu' if rho < 1 else '>= 1'}")

    return norm1, norm_inf, rho


def run_jacobi(B: np.ndarray, d: np.ndarray, X0: np.ndarray, eps: float,
               kmax: int = 10000):
    X = X0.copy()
    norm1, norm_inf, rho = convergence_info(B)
    q = min(norm1, norm_inf)

    if rho >= 1:
        print("\n  rho(B) >= 1 nen bo qua lap Jacobi.")
        return X, 0

    if q < 1:
        print(f"\n  Dung danh gia sai so voi q = {q:.8f}")
    else:
        print("\n  Khong co ||B|| < 1, dung dieu kien dung thuc te ||dx|| <= eps.")

    print(f"\n  Bat dau lap Jacobi tu X0 = {np.round(X0, 4)}")

    for k in range(1, kmax + 1):
        X_new = B @ X + d
        delta = np.linalg.norm(X_new - X, ord=np.inf)

        if q < 1:
            err_bound = q / (1 - q) * delta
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
    filepath = sys.argv[1] if len(sys.argv) > 1 else "Equation_standard.inp"

    print(f"\n{'=' * 52}")
    print(f"  JACOBI CHUAN x = Bx + d - doc du lieu tu: {filepath}")
    print(f"{'=' * 52}")

    n, eps, B, d, X0 = read_input(filepath)
    print(f"\n  n = {n},  eps = {eps}")
    print_matrix("Ma tran B", B)
    print_vector("Vector d", d)
    print_vector("Vector X0", X0)

    X, _ = run_jacobi(B, d, X0, eps)
    print_vector("Nghiem Jacobi", X)
    print_exact_solution(B, d)
    print(f"{'=' * 52}\n")


if __name__ == "__main__":
    main()
