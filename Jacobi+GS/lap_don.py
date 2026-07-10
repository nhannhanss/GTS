"""
Giai phuong trinh ma tran bang phuong phap lap don.

Dang 1 - lap don chuan:
  X = C X + D

  Dong 1        : n m eps [auto|inf|1]
  Dong 2..n+1   : n so cua tung hang ma tran C
  Dong tiep theo: n dong, moi dong m so cua ma tran D
  Phan con lai  : X0 kich thuoc n x m, neu thieu thi dung ma tran 0

  Neu m = 1 co the viet dong 1 la: n eps [auto|inf|1]

Dang 2 - bien doi Jacobi tu AX = B theo tai lieu:
  Dong 1        : jacobi n m eps [auto|row|col]
  Dong 2..n+1   : n so cua tung hang ma tran A
  Dong tiep theo: n dong, moi dong m so cua ma tran B
  Phan con lai  : X0 kich thuoc n x m, neu thieu thi dung ma tran 0

Vi du:
  python lap_don.py lap_don.inp
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


@dataclass
class InputData:
    mode: str
    n: int
    m: int
    eps: float
    left: np.ndarray
    right: np.ndarray
    x0: np.ndarray
    choice: str


@dataclass
class IterationData:
    C: np.ndarray
    D: np.ndarray | None
    q: float
    norm_ord: int | float
    norm_name: str
    lambda_factor: float
    description: str
    sort_factor: float = 0.0


def is_number(token: str) -> bool:
    try:
        float(token)
    except ValueError:
        return False
    return True


def is_int_token(token: str) -> bool:
    try:
        value = float(token)
    except ValueError:
        return False
    return value.is_integer()


def tokens_without_comments(filepath: Path):
    header = None
    tokens = []

    with open(filepath, encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue

            parts = line.split()
            if header is None:
                header = parts
            else:
                tokens.extend(parts)

    if header is None:
        raise ValueError("File input rong.")
    return header, tokens


def parse_header(header: list[str]):
    mode = "standard"
    parts = header[:]

    if not is_number(parts[0]):
        mode_token = parts.pop(0).lower()
        if mode_token in {"standard", "simple", "lap_don", "lapdon", "chuan"}:
            mode = "standard"
        elif mode_token in {"jacobi", "axb", "ax=b"}:
            mode = "jacobi"
        else:
            raise ValueError("Mode phai la standard/lap_don hoac jacobi.")

    if len(parts) < 2:
        raise ValueError("Dong dau phai co dang n eps, n m eps, hoac jacobi n m eps.")

    n = int(parts[0])
    rest = parts[1:]

    if len(rest) >= 2 and is_int_token(rest[0]) and is_number(rest[1]):
        m = int(rest[0])
        eps = float(rest[1])
        option_tokens = rest[2:]
    else:
        m = 1
        eps = float(rest[0])
        option_tokens = rest[1:]

    choice = option_tokens[0].lower() if option_tokens else "auto"
    if n <= 0 or m <= 0:
        raise ValueError("n va m phai la so nguyen duong.")
    if eps <= 0:
        raise ValueError("eps phai duong.")

    return mode, n, m, eps, choice


def read_input(filepath: str) -> InputData:
    path = Path(filepath)
    if not path.is_absolute() and not path.exists():
        path = Path(__file__).resolve().parent / path

    header, tokens = tokens_without_comments(path)
    mode, n, m, eps, choice = parse_header(header)

    needed = n * n + n * m
    if len(tokens) < needed:
        raise ValueError(
            f"Thieu du lieu: can toi thieu {needed} so sau dong dau, "
            f"nhung chi co {len(tokens)} so."
        )

    values = [float(token) for token in tokens]
    idx = 0

    left = np.array(values[idx:idx + n * n], dtype=float).reshape(n, n)
    idx += n * n

    right = np.array(values[idx:idx + n * m], dtype=float).reshape(n, m)
    idx += n * m

    if len(values) - idx >= n * m:
        x0 = np.array(values[idx:idx + n * m], dtype=float).reshape(n, m)
    else:
        x0 = np.zeros((n, m))

    return InputData(mode, n, m, eps, left, right, x0, choice)


def print_matrix(name: str, matrix: np.ndarray):
    print(f"\n  {name}:")
    for row in matrix:
        print("    [" + "  ".join(f"{value:12.8f}" for value in row) + "]")


def format_matrix(matrix: np.ndarray):
    rows = [
        "[" + ", ".join(f"{value:.8f}" for value in row) + "]"
        for row in matrix
    ]
    return "[" + "; ".join(rows) + "]"


def matrix_norm(matrix: np.ndarray, norm_ord: int | float) -> float:
    return float(np.linalg.norm(matrix, ord=norm_ord))


def norm_info_from_choice(C: np.ndarray, choice: str):
    norm_inf = matrix_norm(C, np.inf)
    norm_one = matrix_norm(C, 1)
    rho = float(np.max(np.abs(np.linalg.eigvals(C))))

    print("\n  Phan tich hoi tu lap don cho X = C X + D:")
    print(f"    ||C||_inf = {norm_inf:.12g}")
    print(f"    ||C||_1   = {norm_one:.12g}")
    print(f"    rho(C)    = {rho:.12g}")

    if choice in {"inf", "infty", "infinity", "vo_cung"}:
        return np.inf, "||.||_inf", norm_inf
    if choice in {"1", "one"}:
        return 1, "||.||_1", norm_one
    if choice != "auto":
        raise ValueError("Lua chon norm cho lap don chuan phai la auto, inf, hoac 1.")

    candidates = [(np.inf, "||.||_inf", norm_inf), (1, "||.||_1", norm_one)]
    valid = [item for item in candidates if item[2] < 1]
    if valid:
        return min(valid, key=lambda item: item[2])
    return min(candidates, key=lambda item: item[2])


def build_standard_iteration(data: InputData) -> IterationData:
    norm_ord, norm_name, q = norm_info_from_choice(data.left, data.choice)
    return IterationData(
        C=data.left,
        D=data.right,
        q=q,
        norm_ord=norm_ord,
        norm_name=norm_name,
        lambda_factor=1.0,
        description="Lap don chuan: X(k+1) = C X(k) + D",
    )


def dominance_status(A: np.ndarray):
    diag_abs = np.abs(np.diag(A))
    row_off = np.sum(np.abs(A), axis=1) - diag_abs
    col_off = np.sum(np.abs(A), axis=0) - diag_abs
    row_dom = bool(np.all(diag_abs > row_off))
    col_dom = bool(np.all(diag_abs > col_off))
    return diag_abs, row_off, col_off, row_dom, col_dom


def print_dominance(A: np.ndarray):
    diag_abs, row_off, col_off, row_dom, col_dom = dominance_status(A)

    print("\n  Kiem tra cheo troi cua A:")
    for i in range(A.shape[0]):
        print(
            f"    i={i + 1}: |a_ii|={diag_abs[i]:.12g}, "
            f"tong hang ngoai cheo={row_off[i]:.12g}, "
            f"tong cot ngoai cheo={col_off[i]:.12g}"
        )
    print(f"    Cheo troi hang: {'co' if row_dom else 'khong'}")
    print(f"    Cheo troi cot : {'co' if col_dom else 'khong'}")


def jacobi_candidates(A: np.ndarray):
    n = A.shape[0]
    diag = np.diag(A)
    if np.any(np.isclose(diag, 0.0)):
        raise ValueError("Co phan tu a_ii bang 0, khong the bien doi Jacobi.")

    diag_abs, row_off, col_off, row_dom, col_dom = dominance_status(A)
    T = np.diag(1.0 / diag)
    C_iter = np.eye(n) - T @ A
    C_col = np.eye(n) - A @ T
    lambda_col = float(np.max(diag_abs) / np.min(diag_abs))

    items = []
    if row_dom:
        q_row = matrix_norm(C_iter, np.inf)
        factor_row = q_row / (1.0 - q_row)
        items.append(
            IterationData(
                C=C_iter,
                D=None,
                q=q_row,
                norm_ord=np.inf,
                norm_name="||.||_inf",
                lambda_factor=1.0,
                description=(
                    "Jacobi tu AX=B, A cheo troi hang: "
                    "C = I - T A, D = T B, q = ||C||_inf"
                ),
                sort_factor=factor_row,
            )
        )

    if col_dom:
        q_col = matrix_norm(C_col, 1)
        factor_col = lambda_col * q_col / (1.0 - q_col)
        items.append(
            IterationData(
                C=C_iter,
                D=None,
                q=q_col,
                norm_ord=1,
                norm_name="||.||_1",
                lambda_factor=lambda_col,
                description=(
                    "Jacobi tu AX=B, A cheo troi cot: "
                    "dat X = T Y, q = ||I - A T||_1, "
                    "danh gia sai so nhan lambda"
                ),
                sort_factor=factor_col,
            )
        )

    return items, T, C_iter, C_col


def choose_jacobi_candidate(candidates: list[IterationData], choice: str):
    if not candidates:
        raise ValueError("A khong cheo troi hang/cot nen khong ap dung duoc cong thuc trong tai lieu.")

    choice = choice.lower()
    if choice in {"row", "hang", "inf", "infty", "vo_cung"}:
        filtered = [item for item in candidates if item.norm_ord == np.inf]
        if not filtered:
            raise ValueError("A khong cheo troi hang, khong chon duoc row.")
        return filtered[0]

    if choice in {"col", "cot", "1", "one"}:
        filtered = [item for item in candidates if item.norm_ord == 1]
        if not filtered:
            raise ValueError("A khong cheo troi cot, khong chon duoc col.")
        return filtered[0]

    if choice != "auto":
        raise ValueError("Lua chon cho Jacobi phai la auto, row, hoac col.")

    valid = [item for item in candidates if item.q < 1]
    if valid:
        return min(valid, key=lambda item: item.sort_factor)
    return min(candidates, key=lambda item: item.q)


def build_jacobi_iteration(data: InputData) -> IterationData:
    A = data.left
    rhs = data.right
    print_dominance(A)

    candidates, T, C_iter, C_col = jacobi_candidates(A)
    iteration = choose_jacobi_candidate(candidates, data.choice)
    iteration.D = T @ rhs

    print_matrix("T = diag(1/a_ii)", T)
    print_matrix("C lap tren X = I - T A", C_iter)
    if any(item.norm_ord == 1 for item in candidates):
        print_matrix("C phu cho cheo troi cot = I - A T", C_col)

    print("\n  Chon cong thuc hoi tu:")
    print(f"    {iteration.description}")
    print(f"    q = {iteration.q:.12g}")
    print(f"    lambda = {iteration.lambda_factor:.12g}")
    print(f"    norm dung de do sai so tren X: {iteration.norm_name}")
    return iteration


def run_iteration(
    iteration: IterationData,
    X0: np.ndarray,
    eps: float,
    kmax: int = 10000,
):
    X_old = X0.copy()
    q = iteration.q
    lda = iteration.lambda_factor

    if q >= 1:
        print("\n  Khong lap: can q < 1 de dung dinh ly hoi tu trong tai lieu.")
        return X_old, 0

    print("\n  Bat dau lap:")
    print(f"    Cong thuc: X(k+1) = C X(k) + D")
    print(f"    Dieu kien dung hau nghiem: lambda*q/(1-q)*||Xk-X(k-1)|| <= eps")
    print(f"    lambda*q/(1-q) = {lda * q / (1.0 - q):.12g}")
    print_matrix("X0", X_old)

    first_delta = None
    for k in range(1, kmax + 1):
        X_new = iteration.C @ X_old + iteration.D
        delta = matrix_norm(X_new - X_old, iteration.norm_ord)

        if first_delta is None:
            first_delta = delta

        posterior = lda * q * delta / (1.0 - q)
        prior = lda * (q ** k) * first_delta / (1.0 - q)

        print(
            f"    k={k:4d}  X = {format_matrix(X_new)}  "
            f"||dX|| = {delta:.3e}, "
            f"sai so hau nghiem <= {posterior:.3e}, "
            f"sai so tien nghiem <= {prior:.3e}"
        )

        if posterior <= eps:
            print(f"    -> Hoi tu sau {k} buoc, sai so hau nghiem <= {posterior:.3e}")
            return X_new, k

        X_old = X_new

    print(f"  Chua hoi tu sau {kmax} buoc.")
    return X_old, kmax


def print_exact_solution_standard(C: np.ndarray, D: np.ndarray):
    I = np.eye(C.shape[0])
    try:
        exact = np.linalg.solve(I - C, D)
    except np.linalg.LinAlgError:
        print("\n  Khong tinh duoc nghiem chinh xac vi I - C suy bien.")
        return
    print_matrix("Nghiem chinh xac numpy cua (I-C)X=D", exact)


def print_exact_solution_jacobi(A: np.ndarray, rhs: np.ndarray):
    try:
        exact = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        print("\n  Khong tinh duoc nghiem chinh xac vi A suy bien.")
        return
    print_matrix("Nghiem chinh xac numpy cua AX=B", exact)


def main():
    filepath = sys.argv[1] if len(sys.argv) > 1 else "lap_don.inp"

    print(f"\n{'=' * 72}")
    print(f"  PHUONG PHAP LAP DON - doc du lieu tu: {filepath}")
    print(f"{'=' * 72}")

    data = read_input(filepath)
    print(f"\n  mode = {data.mode}, n = {data.n}, m = {data.m}, eps = {data.eps}")

    if data.mode == "standard":
        print_matrix("Ma tran C", data.left)
        print_matrix("Ma tran D", data.right)
        iteration = build_standard_iteration(data)
    else:
        print_matrix("Ma tran A", data.left)
        print_matrix("Ma tran B ve phai", data.right)
        iteration = build_jacobi_iteration(data)

    print_matrix("Ma tran X0", data.x0)
    X, _ = run_iteration(iteration, data.x0, data.eps)
    print_matrix("Nghiem gan dung lap don", X)

    if data.mode == "standard":
        print_exact_solution_standard(data.left, data.right)
    else:
        print_exact_solution_jacobi(data.left, data.right)

    print(f"{'=' * 72}\n")


if __name__ == "__main__":
    main()
