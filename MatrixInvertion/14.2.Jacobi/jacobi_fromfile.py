from pathlib import Path
import sys

import numpy as np

from lib_jacobi import jacobi_mat_inversion


np.set_printoptions(suppress=True, linewidth=180, precision=10)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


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


def read_eps() -> float:
    if len(sys.argv) > 2:
        return float(sys.argv[2])
    return float(input("Nhap sai so eps: "))


def print_matrix(title: str, M: np.ndarray) -> None:
    print(f"\n{title}")
    print(np.array2string(M, precision=10, suppress_small=True))


def main() -> None:
    path = input_path("input.txt")
    eps = read_eps()

    print("=" * 72)
    print("JACOBI TIM GAN DUNG MA TRAN NGHICH DAO")
    print("=" * 72)
    print(f"Doc input tu: {path}")
    print(f"eps = {eps}")

    A = read_square_matrix(path)
    n = A.shape[0]
    print_matrix("Ma tran A:", A)
    print(f"det(A) = {np.linalg.det(A):.12g}")

    solver = jacobi_mat_inversion(A, n, eps, verbose=True)

    A_inv_pre = solver.jacobi_iteration(1)
    print("\n" + "=" * 72)
    print_matrix("Ma tran nghich dao theo Jacobi tien nghiem:", A_inv_pre)
    print_matrix("Kiem tra A_inv * A:", A_inv_pre @ A)
    print_matrix("Kiem tra A * A_inv:", A @ A_inv_pre)

    A_inv_post = solver.jacobi_iteration(2)
    print("\n" + "=" * 72)
    print_matrix("Ma tran nghich dao theo Jacobi hau nghiem:", A_inv_post)
    print_matrix("Kiem tra A_inv * A:", A_inv_post @ A)
    print_matrix("Kiem tra A * A_inv:", A @ A_inv_post)
    print("=" * 72)


if __name__ == "__main__":
    main()
