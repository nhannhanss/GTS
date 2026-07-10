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


def print_matrix(title: str, M: np.ndarray) -> None:
    print(f"\n{title}")
    print(np.array2string(M, precision=8, suppress_small=True))


def gauss_jordan_inverse(A: np.ndarray, eps: float = EPS) -> np.ndarray:
    n = A.shape[0]
    aug = np.hstack((A.astype(float).copy(), np.eye(n)))

    print_matrix("Ma tran mo rong ban dau [A | I]:", aug)

    for k in range(n):
        print("\n" + "=" * 72)
        print(f"BUOC {k + 1}: tao cot don vi thu {k + 1}")

        pivot_row = k + int(np.argmax(np.abs(aug[k:, k])))
        pivot_value = aug[pivot_row, k]
        print(f"Chon pivot tren cot {k + 1}: hang {pivot_row + 1}, gia tri = {pivot_value:.12g}")

        if abs(pivot_value) < eps:
            raise ValueError("Pivot gan bang 0. Ma tran khong kha nghich hoac can doi cot.")

        if pivot_row != k:
            aug[[k, pivot_row], :] = aug[[pivot_row, k], :]
            print(f"Doi hang R{k + 1} <-> R{pivot_row + 1}")
            print_matrix("Ma tran sau khi doi hang:", aug)

        pivot_value = aug[k, k]
        aug[k, :] = aug[k, :] / pivot_value
        print(f"Chuan hoa hang pivot: R{k + 1} = R{k + 1} / ({pivot_value:.12g})")
        print_matrix("Ma tran sau khi chuan hoa hang pivot:", aug)

        for i in range(n):
            if i == k:
                continue

            factor = aug[i, k]
            if abs(factor) < eps:
                print(f"Hang R{i + 1}: he so khu = 0, bo qua.")
                continue

            aug[i, :] = aug[i, :] - factor * aug[k, :]
            print(f"Khu phan tu a[{i + 1},{k + 1}]: R{i + 1} = R{i + 1} - ({factor:.12g}) * R{k + 1}")
            print_matrix(f"Ma tran sau khi khu hang {i + 1}:", aug)

        print_matrix(f"Ket thuc buoc {k + 1}, [A | I] =", aug)

    return aug[:, n:]


def main() -> None:
    path = input_path("test3.txt")
    print("=" * 72)
    print("GAUSS-JORDAN TIM MA TRAN NGHICH DAO")
    print("=" * 72)
    print(f"Doc input tu: {path}")

    A = read_square_matrix(path)
    print_matrix("Ma tran A:", A)
    print(f"det(A) = {np.linalg.det(A):.12g}")

    A_inv = gauss_jordan_inverse(A)

    print("\n" + "=" * 72)
    print_matrix("Ma tran nghich dao A^(-1):", A_inv)
    print_matrix("Kiem tra A * A^(-1):", A @ A_inv)
    print("=" * 72)


if __name__ == "__main__":
    main()
