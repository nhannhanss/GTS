from pathlib import Path
import sys

import numpy as np


np.set_printoptions(suppress=True, linewidth=180, precision=8)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


EPS = 1e-12


def input_path(default_name: str) -> Path:
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    else:
        path = Path(default_name)

    if not path.is_absolute():
        candidate = Path(__file__).resolve().parent / path
        if candidate.exists():
            return candidate
    return path


def read_square_matrix(path: Path) -> np.ndarray:
    A = np.loadtxt(path, dtype=float)
    A = np.atleast_2d(A)
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"Ma tran phai vuong, nhung input co kich thuoc {A.shape}.")
    return A


def clean(M: np.ndarray) -> np.ndarray:
    return np.real_if_close(M, tol=1000)


def print_matrix(title: str, M: np.ndarray) -> None:
    print(f"\n{title}")
    print(np.array2string(clean(M), precision=8, suppress_small=True))


def format_number(x) -> str:
    x = np.real_if_close(x, tol=1000)
    if np.iscomplexobj(x):
        return f"{x:.12g}"
    return f"{float(x):.12g}"


def cholesky_upper_with_steps(A: np.ndarray, eps: float = EPS) -> np.ndarray:
    n = A.shape[0]
    S = np.zeros((n, n), dtype=complex)

    print("\n" + "=" * 72)
    print("PHAN RA CHOLESKY: A1 = S^T S, S la ma tran tam giac tren")

    for j in range(n):
        print("\n" + "-" * 72)
        print(f"Tinh cot {j + 1} cua S")

        for i in range(j):
            partial_sum = sum(S[k, i] * S[k, j] for k in range(i))
            numerator = A[i, j] - partial_sum
            if abs(S[i, i]) < eps:
                raise ValueError("Khong the chia cho phan tu duong cheo bang 0 trong Cholesky.")
            S[i, j] = numerator / S[i, i]
            print(
                f"s[{i + 1},{j + 1}] = (a[{i + 1},{j + 1}] - sum) / s[{i + 1},{i + 1}] "
                f"= ({format_number(A[i, j])} - {format_number(partial_sum)}) / "
                f"{format_number(S[i, i])} = {format_number(S[i, j])}"
            )

        diagonal_sum = sum(S[k, j] * S[k, j] for k in range(j))
        diagonal_value = A[j, j] - diagonal_sum
        if abs(diagonal_value) < eps:
            raise ValueError("Gia tri tren duong cheo Cholesky bang 0. Ma tran suy bien.")
        S[j, j] = np.sqrt(diagonal_value)
        print(
            f"s[{j + 1},{j + 1}] = sqrt(a[{j + 1},{j + 1}] - sum) "
            f"= sqrt({format_number(A[j, j])} - {format_number(diagonal_sum)}) = {format_number(S[j, j])}"
        )
        print_matrix(f"S sau khi tinh xong cot {j + 1}:", S)

    return S


def invert_upper_triangular_with_steps(S: np.ndarray, eps: float = EPS) -> np.ndarray:
    n = S.shape[0]
    Y = np.zeros((n, n), dtype=complex)

    print("\n" + "=" * 72)
    print("GIAI S * Y = I DE TIM Y = S^(-1)")

    for col in range(n):
        print("\n" + "-" * 72)
        print(f"Giai cot {col + 1} cua Y")
        for i in range(n - 1, -1, -1):
            rhs = 1.0 if i == col else 0.0
            known_sum = sum(S[i, k] * Y[k, col] for k in range(i + 1, n))
            if abs(S[i, i]) < eps:
                raise ValueError("S co phan tu duong cheo bang 0, khong the nghich dao.")
            Y[i, col] = (rhs - known_sum) / S[i, i]
            print(
                f"y[{i + 1},{col + 1}] = (delta - sum) / s[{i + 1},{i + 1}] "
                f"= ({rhs:.0f} - {format_number(known_sum)}) / {format_number(S[i, i])} "
                f"= {format_number(Y[i, col])}"
            )
        print_matrix(f"Y sau khi giai cot {col + 1}:", Y)

    return Y


def inverse_by_cholesky(A: np.ndarray) -> np.ndarray:
    if abs(np.linalg.det(A)) < EPS:
        raise ValueError("Ma tran A khong kha nghich.")

    is_symmetric = np.allclose(A, A.T, atol=1e-10)
    if is_symmetric:
        A1 = A.astype(complex)
        print("\nA doi xung nen dung truc tiep A1 = A.")
        post_multiplier = None
    else:
        A1 = A @ A.T
        print("\nA khong doi xung, lap A1 = A * A^T de khai trien Cholesky.")
        post_multiplier = A.T

    print_matrix("Ma tran A1 dung trong Cholesky:", A1)

    try:
        S = cholesky_upper_with_steps(A1)
    except ValueError:
        if not is_symmetric:
            raise
        print("\nA doi xung nhung khong khai trien Cholesky truc tiep duoc.")
        print("Chuyen sang A1 = A * A^T, sau do A^(-1) = A^T * A1^(-1).")
        A1 = A @ A.T
        post_multiplier = A.T
        print_matrix("Ma tran A1 moi:", A1)
        S = cholesky_upper_with_steps(A1)

    Y = invert_upper_triangular_with_steps(S)
    A1_inv = Y @ Y.T
    print_matrix("A1^(-1) = Y * Y^T:", A1_inv)

    if post_multiplier is None:
        return clean(A1_inv)
    return clean(post_multiplier @ A1_inv)


def main() -> None:
    path = input_path("test2.txt")
    print("=" * 72)
    print("CHOLESKY TIM MA TRAN NGHICH DAO")
    print("=" * 72)
    print(f"Doc input tu: {path}")

    A = read_square_matrix(path)
    print_matrix("Ma tran A:", A)
    print(f"det(A) = {np.linalg.det(A):.12g}")

    A_inv = inverse_by_cholesky(A)

    print("\n" + "=" * 72)
    print_matrix("Ma tran nghich dao A^(-1):", A_inv)
    print_matrix("Kiem tra A * A^(-1):", A @ A_inv)
    print("=" * 72)


if __name__ == "__main__":
    main()
