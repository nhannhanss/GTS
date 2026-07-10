"""
Chuong trinh giai he AX = b bang phuong phap Jacobi.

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
        print("    [" + "  ".join(f"{v:9.8f}" for v in row) + "]")


def print_vector(name: str, v: np.ndarray):
    print(f"\n  {name}: [{',  '.join(f'{x:9.8f}' for x in v)}]")


def format_vector(v: np.ndarray):
    return "[" + ",  ".join(f"{x:9.8f}" for x in v) + "]"


def jacobi_matrices(A: np.ndarray, b: np.ndarray):
    D = np.diag(np.diag(A))
    R = A - D
    Dinv = np.diag(1.0 / np.diag(A))

    B = -Dinv @ R
    d = Dinv @ b
    return B, d


def convergence_info(B: np.ndarray):
    norm1 = np.linalg.norm(B, 1)
    norm_inf = np.linalg.norm(B, np.inf)
    rho = np.max(np.abs(np.linalg.eigvals(B)))

    print("\n  Phân tích hội tụ Jacobi:")
    print(f"    ‖B‖₁   = {norm1:.8f}   {'< 1 → hội tụ ✓' if norm1 < 1 else '≥ 1'}")
    print(f"    ‖B‖∞   = {norm_inf:.8f}   {'< 1 → hội tụ ✓' if norm_inf < 1 else '≥ 1'}")
    print(f"    ρ(B)   = {rho:.8f}   {'< 1 → hội tụ ✓' if rho < 1 else '≥ 1'}")
    return norm1, rho


def run_jacobi(A: np.ndarray, B: np.ndarray, d: np.ndarray, X0: np.ndarray,
               eps: float, kmax: int = 10000):
    X = X0.copy()
    q = min(np.linalg.norm(B, 1), np.linalg.norm(B, np.inf))
    diag_abs = np.abs(np.diag(A))
    lam = np.max(diag_abs) / np.min(diag_abs)

    if q >= 1:
        print("\n  Không áp dụng được điều kiện dừng .")
        return X, 0

    print(f"\n  Bắt đầu lặp Jacobi từ X0 = {np.round(X0, 4)}")
    print(f"    λ = {lam:.8f},  q  = {q:.8f}")

    for k in range(1, kmax + 1):
        X_new = B @ X + d
        delta = np.linalg.norm(X_new - X, ord=np.inf)
        err_bound = lam * q / (1 - q) * delta

        print(
            f"    Nghiem lan lap {k:4d}: X = {format_vector(X_new)}  "
            f"‖Δx‖₁ = {delta:.3e},  đánh giá sai số = {err_bound:.7e}"
        )

        if err_bound <= eps:
            print(f"    → Hội tụ sau {k} bước, đánh giá sai số = {err_bound:.2e}")
            return X_new, k

        X = X_new

    print(f"  Chưa hội tụ sau {kmax} bước!")
    return X, kmax


def main():
    filepath = sys.argv[1] if len(sys.argv) > 1 else "Equation1.inp"

    print(f"\n{'═' * 52}")
    print(f"  JACOBI - đọc dữ liệu từ: {filepath}")
    print(f"{'═' * 52}")

    n, eps, A, b, X0 = read_input(filepath)
    print(f"\n  n = {n},  ε = {eps}")
    print_matrix("Ma trận A", A)
    print_vector("Vector b", b)
    print_vector("Vector X0", X0)

    B, d = jacobi_matrices(A, b)
    print_matrix("B_Jacobi", B)
    print_vector("d_Jacobi", d)

    _, rho = convergence_info(B)
    if rho < 1:
        X, _ = run_jacobi(A, B, d, X0, eps)
        print_vector("Nghiệm Jacobi", X)
    else:
        print("\n  ρ(B) ≥ 1 → bỏ qua lặp.")

    X_exact = np.linalg.solve(A, b)
    print_vector("Nghiệm chính xác (numpy)", X_exact)
    print(f"{'═' * 52}\n")


if __name__ == "__main__":
    main()
