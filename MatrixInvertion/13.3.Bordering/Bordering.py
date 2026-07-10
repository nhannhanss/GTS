from pathlib import Path
import sys
import time

import numpy as np


np.set_printoptions(suppress=True, linewidth=180, precision=10)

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


def read_matrix(path: Path) -> np.ndarray:
    A = np.loadtxt(path, dtype=float)
    return np.atleast_2d(A)


def print_matrix(title: str, M: np.ndarray) -> None:
    print(f"\n{title}")
    print(np.array2string(M, precision=10, suppress_small=True))


def natural_order_is_valid(A: np.ndarray, eps: float = EPS) -> bool:
    n = A.shape[0]
    for k in range(1, n + 1):
        if abs(np.linalg.det(A[:k, :k])) < eps:
            return False
    return True


def find_bordering_order(A: np.ndarray, eps: float = EPS):
    n = A.shape[0]
    if natural_order_is_valid(A, eps):
        return list(range(n)), list(range(n)), False

    def backtrack(row_order, col_order):
        k = len(row_order)
        if k == n:
            return row_order, col_order

        unused_rows = [r for r in range(n) if r not in row_order]
        unused_cols = [c for c in range(n) if c not in col_order]
        candidates = []
        for r in unused_rows:
            for c in unused_cols:
                rows = row_order + [r]
                cols = col_order + [c]
                det_value = abs(np.linalg.det(A[np.ix_(rows, cols)]))
                if det_value > eps:
                    candidates.append((det_value, r, c))

        candidates.sort(reverse=True)
        for _, r, c in candidates:
            result = backtrack(row_order + [r], col_order + [c])
            if result is not None:
                return result
        return None

    result = backtrack([], [])
    if result is None:
        raise ValueError("Khong tim duoc cach sap xep khoi vien quanh. Ma tran co the suy bien.")
    return result[0], result[1], True


def undo_permutation(inv_permuted: np.ndarray, row_order, col_order) -> np.ndarray:
    n = inv_permuted.shape[0]
    A_inv = np.zeros_like(inv_permuted)
    for i_new, original_col in enumerate(col_order):
        for j_new, original_row in enumerate(row_order):
            A_inv[original_col, original_row] = inv_permuted[i_new, j_new]
    return A_inv


def bordering_inverse_with_steps(A: np.ndarray, eps: float = EPS) -> np.ndarray:
    n = A.shape[0]
    row_order, col_order, changed = find_bordering_order(A, eps)

    if changed:
        print("\nCan sap xep lai hang/cot vi mot so khoi dau khong kha nghich.")
        print("Thu tu hang moi  :", [i + 1 for i in row_order])
        print("Thu tu cot moi   :", [i + 1 for i in col_order])
    else:
        print("\nCac khoi dau A_k tu nhien deu kha nghich, khong can sap xep lai.")

    B = A[np.ix_(row_order, col_order)]
    print_matrix("Ma tran dung de vien quanh B = A[hang_moi, cot_moi]:", B)

    if abs(B[0, 0]) < eps:
        raise ValueError("Phan tu dau tien bang 0, khong the bat dau vien quanh.")

    inv = np.array([[1.0 / B[0, 0]]], dtype=float)
    print("\n" + "=" * 72)
    print("BUOC 1: khoi dau voi A1 = [a11]")
    print(f"a11 = {B[0, 0]:.12g}, A1^(-1) = [1/a11] = [{inv[0, 0]:.12g}]")
    print_matrix("A1^(-1):", inv)

    for k in range(2, n + 1):
        A_k = B[:k, :k]
        u = B[: k - 1, k - 1 : k]
        v_t = B[k - 1 : k, : k - 1]
        alpha = B[k - 1, k - 1]

        print("\n" + "=" * 72)
        print(f"BUOC {k}: vien quanh tu A{k - 1} len A{k}")
        print_matrix(f"A{k} =", A_k)
        print_matrix(f"A{k - 1}^(-1) da co =", inv)
        print_matrix("u = cot moi:", u)
        print_matrix("v^T = hang moi:", v_t)
        print(f"alpha = {alpha:.12g}")

        X = inv @ u
        Y = v_t @ inv
        theta = float(alpha - (Y @ u)[0, 0])

        print_matrix("X = A11^(-1) * u:", X)
        print_matrix("Y = v^T * A11^(-1):", Y)
        print(f"theta = alpha - Y*u = {theta:.12g}")

        if abs(theta) < eps:
            raise ValueError(f"theta gan bang 0 tai buoc {k}. Ma tran khong kha nghich theo cach sap xep nay.")

        inv_new = np.zeros((k, k), dtype=float)
        inv_new[: k - 1, : k - 1] = inv + (X @ Y) / theta
        inv_new[: k - 1, k - 1 : k] = -X / theta
        inv_new[k - 1 : k, : k - 1] = -Y / theta
        inv_new[k - 1, k - 1] = 1.0 / theta

        print_matrix("X*Y/theta:", (X @ Y) / theta)
        print_matrix(f"A{k}^(-1) sau buoc {k}:", inv_new)
        inv = inv_new

    if changed:
        inv_original = undo_permutation(inv, row_order, col_order)
        print_matrix("Doi nguoc thu tu hang/cot de thu duoc A^(-1):", inv_original)
        return inv_original
    return inv


def main() -> None:
    path = input_path("test1.txt")
    print("=" * 72)
    print("PHUONG PHAP VIEN QUANH TIM MA TRAN NGHICH DAO")
    print("=" * 72)
    print(f"Doc input tu: {path}")

    A = read_matrix(path)
    print_matrix("Ma tran vua nhap A:", A)

    if A.shape[0] == A.shape[1]:
        work_matrix = A
        post_multiplier = None
        print(f"det(A) = {np.linalg.det(A):.12g}")
    else:
        print("\nA khong vuong, chuong trinh lap G = A^T A va tinh nghich dao trai (A^T A)^(-1) A^T.")
        work_matrix = A.T @ A
        post_multiplier = A.T
        print_matrix("G = A^T A:", work_matrix)
        print(f"det(G) = {np.linalg.det(work_matrix):.12g}")

    start = time.time()
    work_inverse = bordering_inverse_with_steps(work_matrix)
    result = work_inverse if post_multiplier is None else work_inverse @ post_multiplier
    elapsed_ms = (time.time() - start) * 1000

    print("\n" + "=" * 72)
    print_matrix("Ma tran nghich dao can tim:", result)
    if A.shape[0] == A.shape[1]:
        print_matrix("Kiem tra A * A^(-1):", A @ result)
    else:
        print_matrix("Kiem tra A_left_inv * A:", result @ A)

    output_path = Path(__file__).resolve().parent / "output.txt"
    np.savetxt(output_path, result, fmt="%-.10f", delimiter=" ")
    print(f"Da ghi ket qua vao: {output_path}")
    print(f"Thoi gian chay: {elapsed_ms:.3f} ms")
    print("=" * 72)


if __name__ == "__main__":
    main()
