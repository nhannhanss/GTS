"""
Giai he AX = B bang phuong phap lap Gauss-Seidel.

Thuat toan theo tai lieu:
  - Neu A cheo troi hang:
      s = 0
      q = max_i sum_{j>i}|a_ij| / (|a_ii| - sum_{j<i}|a_ij|)
      dung chuan vo cung.
  - Neu A cheo troi cot:
      s = max_j sum_{i>j}|a_ij| / |a_jj|
      q = max_j sum_{i<j}|a_ij| / (|a_jj| - sum_{i>j}|a_ij|)
      dung chuan 1.
  - Dieu kien dung:
      q / ((1 - s)(1 - q)) * ||X^(k) - X^(k-1)|| < eps

Format file input:
  Cach 1, cho AX = B voi B co m cot:
    Dong 1        : n m eps
    Dong 2..n+1   : n so cua tung hang ma tran A
    Dong tiep theo: n dong, moi dong m so cua ma tran B
    Phan con lai  : X0 kich thuoc n x m, neu thieu thi dung ma tran 0

  Cach 2, tuong thich file cu AX = b:
    Dong 1      : n eps
    Dong 2..n+1 : n so cua tung hang ma tran A
    Dong n+2    : n so cua vector b
"""

import sys
from pathlib import Path

import numpy as np


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


def tokens_without_comments(filepath: Path):
    first_line_tokens = None
    tokens = []

    with open(filepath, encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue

            parts = line.split()
            if first_line_tokens is None:
                first_line_tokens = parts
            else:
                tokens.extend(parts)

    if first_line_tokens is None:
        raise ValueError("File input rong.")

    return first_line_tokens, tokens


def read_input(filepath: str):
    filepath = Path(filepath)
    if not filepath.is_absolute() and not filepath.exists():
        filepath = Path(__file__).resolve().parent / filepath

    header, tokens = tokens_without_comments(filepath)

    if len(header) == 2:
        n = int(header[0])
        m = 1
        eps = float(header[1])
    elif len(header) == 3:
        n = int(header[0])
        m = int(header[1])
        eps = float(header[2])
    else:
        raise ValueError("Dong dau phai co dang: n eps hoac n m eps.")

    needed = n * n + n * m
    if len(tokens) < needed:
        raise ValueError(
            f"Thieu du lieu: can toi thieu {needed} so sau dong dau, "
            f"nhung chi co {len(tokens)} so."
        )

    values = [float(token) for token in tokens]
    idx = 0

    A = np.array(values[idx:idx + n * n], dtype=float).reshape(n, n)
    idx += n * n

    rhs = np.array(values[idx:idx + n * m], dtype=float).reshape(n, m)
    idx += n * m

    if len(values) - idx >= n * m:
        X0 = np.array(values[idx:idx + n * m], dtype=float).reshape(n, m)
    else:
        X0 = np.zeros((n, m))

    return n, m, eps, A, rhs, X0


def print_matrix(name: str, matrix: np.ndarray):
    print(f"\n  {name}:")
    for row in matrix:
        print("    [" + "  ".join(f"{value:11.8f}" for value in row) + "]")


def format_matrix(matrix: np.ndarray):
    rows = [
        "[" + ", ".join(f"{value:.8f}" for value in row) + "]"
        for row in matrix
    ]
    return "[" + "; ".join(rows) + "]"


def is_row_dominant(A: np.ndarray):
    diag_abs = np.abs(np.diag(A))
    off_diag = np.sum(np.abs(A), axis=1) - diag_abs
    return np.all(diag_abs > off_diag)


def is_col_dominant(A: np.ndarray):
    diag_abs = np.abs(np.diag(A))
    off_diag = np.sum(np.abs(A), axis=0) - diag_abs
    return np.all(diag_abs > off_diag)


def row_constants(A: np.ndarray):
    n = A.shape[0]
    abs_A = np.abs(A)
    diag_abs = np.abs(np.diag(A))
    lower = np.array([np.sum(abs_A[i, :i]) for i in range(n)])
    upper = np.array([np.sum(abs_A[i, i + 1:]) for i in range(n)])
    denominator = diag_abs - lower

    q_values = np.full(n, np.inf)
    valid = denominator > 0
    q_values[valid] = upper[valid] / denominator[valid]

    return {
        "kind": "hang",
        "norm_ord": np.inf,
        "s": 0.0,
        "q": float(np.max(q_values)),
        "lower": lower,
        "upper": upper,
        "denominator": denominator,
        "q_values": q_values,
    }


def col_constants(A: np.ndarray):
    n = A.shape[0]
    abs_A = np.abs(A)
    diag_abs = np.abs(np.diag(A))
    below = np.array([np.sum(abs_A[j + 1:, j]) for j in range(n)])
    above = np.array([np.sum(abs_A[:j, j]) for j in range(n)])
    denominator = diag_abs - below

    s_values = np.full(n, np.inf)
    valid_diag = diag_abs > 0
    s_values[valid_diag] = below[valid_diag] / diag_abs[valid_diag]

    q_values = np.full(n, np.inf)
    valid_denominator = denominator > 0
    q_values[valid_denominator] = above[valid_denominator] / denominator[valid_denominator]

    return {
        "kind": "cot",
        "norm_ord": 1,
        "s": float(np.max(s_values)),
        "q": float(np.max(q_values)),
        "lower": below,
        "upper": above,
        "denominator": denominator,
        "s_values": s_values,
        "q_values": q_values,
    }


def choose_convergence_info(A: np.ndarray):
    if np.any(np.isclose(np.diag(A), 0.0)):
        raise ValueError("Co phan tu a_ii bang 0, khong the lap Gauss-Seidel.")

    if is_row_dominant(A):
        info = row_constants(A)
        info["dominant"] = True
        info["message"] = "A cheo troi hang -> s = 0, dung chuan vo cung."
        return info

    if is_col_dominant(A):
        info = col_constants(A)
        info["dominant"] = True
        info["message"] = "A cheo troi cot -> dung chuan 1."
        return info

    info = row_constants(A)
    info["dominant"] = False
    info["message"] = "A khong cheo troi hang/cot, phuong phap co the khong hoi tu."
    return info


def print_convergence_info(info: dict):
    print("\n  Phan tich hoi tu theo cong thuc trong tai lieu:")
    print(f"    {info['message']}")

    if info["kind"] == "hang":
        for i, (lower, upper, q_i) in enumerate(
            zip(info["lower"], info["upper"], info["q_values"]),
            start=1,
        ):
            print(
                f"    i={i}: sum_j<i = {lower:.8f}, "
                f"sum_j>i = {upper:.8f}, q_i = {q_i:.8f}"
            )
    else:
        for j, (below, above, s_j, q_j) in enumerate(
            zip(info["lower"], info["upper"], info["s_values"], info["q_values"]),
            start=1,
        ):
            print(
                f"    j={j}: sum_i>j = {below:.8f}, "
                f"sum_i<j = {above:.8f}, s_j = {s_j:.8f}, q_j = {q_j:.8f}"
            )

    print(f"    s = {info['s']:.8f}")
    print(f"    q = {info['q']:.8f}")

    if info["dominant"]:
        factor = info["q"] / ((1 - info["s"]) * (1 - info["q"]))
        print(f"    he so danh gia sai so = q / ((1-s)(1-q)) = {factor:.8f}")


def gauss_seidel_step(A: np.ndarray, rhs: np.ndarray, X_old: np.ndarray):
    n, m = rhs.shape
    X_new = X_old.copy()

    for i in range(n):
        for col in range(m):
            sum_new = np.dot(A[i, :i], X_new[:i, col])
            sum_old = np.dot(A[i, i + 1:], X_old[i + 1:, col])
            X_new[i, col] = (rhs[i, col] - sum_new - sum_old) / A[i, i]

    return X_new


def run_gauss_seidel(
    A: np.ndarray,
    rhs: np.ndarray,
    X0: np.ndarray,
    eps: float,
    kmax: int = 10000,
):
    info = choose_convergence_info(A)
    print_convergence_info(info)

    X = X0.copy()
    if not info["dominant"]:
        print("\n  Khong lap: khong co danh gia sai so theo cong thuc trong tai lieu.")
        return X, 0

    norm_ord = info["norm_ord"]
    norm_name = "||dX||_inf" if norm_ord == np.inf else "||dX||_1"

    if not (info["s"] < 1 and info["q"] < 1):
        print("\n  Khong lap: can s < 1 va q < 1 de dung danh gia sai so.")
        return X, 0

    factor = info["q"] / ((1 - info["s"]) * (1 - info["q"]))
    print(f"\n  Bat dau lap voi dieu kien dung: {factor:.8f} * {norm_name} <= eps")

    for k in range(1, kmax + 1):
        X_new = gauss_seidel_step(A, rhs, X)
        delta = np.linalg.norm(X_new - X, ord=norm_ord)

        err_bound = factor * delta
        print(
            f"    k={k:4d}  X = {format_matrix(X_new)}  "
            f"{norm_name} = {delta:.3e}, danh gia sai so = {err_bound:.3e}"
        )
        if err_bound <= eps:
            print(f"    -> Hoi tu sau {k} buoc, danh gia sai so = {err_bound:.2e}")
            return X_new, k

        X = X_new

    print(f"  Chua hoi tu sau {kmax} buoc.")
    return X, kmax


def print_exact_solution(A: np.ndarray, rhs: np.ndarray):
    try:
        exact = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        print("\n  Khong tinh duoc nghiem chinh xac vi A suy bien.")
        return

    print_matrix("Nghiem chinh xac numpy", exact)


def main():
    filepath = sys.argv[1] if len(sys.argv) > 1 else "Equation1.inp"

    print(f"\n{'=' * 64}")
    print(f"  GAUSS-SEIDEL AX = B - doc du lieu tu: {filepath}")
    print(f"{'=' * 64}")

    n, m, eps, A, rhs, X0 = read_input(filepath)
    print(f"\n  n = {n}, m = {m}, eps = {eps}")
    print_matrix("Ma tran A", A)
    print_matrix("Ma tran B ve phai", rhs)
    print_matrix("Ma tran X0", X0)

    X, _ = run_gauss_seidel(A, rhs, X0, eps)
    print_matrix("Nghiem gan dung Gauss-Seidel", X)
    print_exact_solution(A, rhs)
    print(f"{'=' * 64}\n")


if __name__ == "__main__":
    main()
