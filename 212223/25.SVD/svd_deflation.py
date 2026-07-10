"""
SVD by the power method and Wielandt deflation.

Because y has 4 entries, the singular values are found from eigenpairs of
B = A @ A.T. For each deflation step the program prints:
    - the current deflated matrix B_k,
    - the eigenvector VTR used for deflation, normalized by ||VTR||_2 = 1,
    - the new matrix B_{k+1} = B_k - lambda_k * VTR * VTR.T.

The code does not call numpy.linalg.svd.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

np.set_printoptions(precision=10, suppress=True)

DEFAULT_EPS = 1e-10
DEFAULT_MAX_ITER = 10000


def _is_int_token(token: str) -> bool:
    try:
        return float(token).is_integer()
    except ValueError:
        return False


def _read_data_lines(filepath: Union[str, Path]) -> List[str]:
    path = Path(filepath)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path

    with open(path, "r", encoding="utf-8") as f:
        lines = [
            line.split("#", 1)[0].strip()
            for line in f
            if line.split("#", 1)[0].strip()
        ]

    if not lines:
        raise ValueError("File du lieu dang rong.")

    return lines


def read_svd_input(filepath: Union[str, Path]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    lines = _read_data_lines(filepath)
    first = lines[0].split()
    tokens = " ".join(lines).split()

    if len(first) == 2 and all(_is_int_token(x) for x in first):
        m, n = map(lambda x: int(float(x)), first)
        body_rows = [[float(x) for x in line.split()] for line in lines[1:]]

        if len(body_rows) >= m and all(len(row) == n for row in body_rows[:m]):
            A = np.array(body_rows[:m], dtype=float)
            remaining = [value for row in body_rows[m:] for value in row]
            if remaining:
                if len(remaining) != m:
                    raise ValueError(f"Vector khoi dau phai co {m} phan tu.")
                return A, np.array(remaining, dtype=float).reshape(m, 1)
            return A, None

        # Compatibility with older inputs that wrote "n m" for an m-by-n matrix.
        if len(body_rows) >= n and all(len(row) == m for row in body_rows[:n]):
            A = np.array(body_rows[:n], dtype=float)
            remaining = [value for row in body_rows[n:] for value in row]
            if remaining:
                if len(remaining) != n:
                    raise ValueError(f"Vector khoi dau phai co {n} phan tu.")
                return A, np.array(remaining, dtype=float).reshape(n, 1)
            return A, None

        values = [float(x) for x in tokens[2:]]
        if len(values) in (m * n, m * n + m):
            A = np.array(values[: m * n], dtype=float).reshape(m, n)
            if len(values) == m * n + m:
                return A, np.array(values[m * n :], dtype=float).reshape(m, 1)
            return A, None

    rows = [[float(x) for x in line.split()] for line in lines]
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("Cac hang cua ma tran phai co cung so phan tu.")

    return np.array(rows, dtype=float), None


def read_matrix(filepath: Union[str, Path]) -> np.ndarray:
    matrix, _ = read_svd_input(filepath)
    return matrix


def normalize_2(vector: np.ndarray, tol: float = 1e-15) -> np.ndarray:
    v = np.array(vector, dtype=float).reshape(-1, 1)
    norm = float(np.linalg.norm(v, ord=2))
    if norm <= tol:
        raise ValueError("Khong the chuan hoa vector 0.")
    return v / norm


def fix_vector_sign(vector: np.ndarray) -> np.ndarray:
    v = np.array(vector, dtype=float).reshape(-1, 1).copy()
    pivot = int(np.argmax(np.abs(v[:, 0])))
    if v[pivot, 0] < 0:
        v *= -1
    return v


def print_matrix(name: str, matrix: np.ndarray) -> None:
    print(f"\n{name}:")
    for row in np.asarray(matrix):
        print("  [" + "  ".join(f"{value:13.8f}" for value in row) + "]")


def print_vector(name: str, vector: np.ndarray) -> None:
    values = ", ".join(f"{value:.10f}" for value in np.asarray(vector).reshape(-1))
    print(f"{name}: [{values}]")


def rayleigh_quotient(matrix: np.ndarray, vector: np.ndarray) -> float:
    v = np.array(vector, dtype=float).reshape(-1, 1)
    numerator = float((v.T @ matrix @ v)[0, 0])
    denominator = float((v.T @ v)[0, 0])
    if abs(denominator) <= 1e-15:
        raise ValueError("Khong the tinh Rayleigh quotient voi vector 0.")
    return numerator / denominator


def power_method_symmetric(
    matrix: np.ndarray,
    initial_vector: np.ndarray,
    eps: float = DEFAULT_EPS,
    max_iter: int = DEFAULT_MAX_ITER,
) -> Tuple[float, np.ndarray, Dict[str, Any]]:
    A = np.array(matrix, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Phuong phap luy thua can ma tran vuong.")
    if not np.allclose(A, A.T, atol=100 * eps):
        raise ValueError("Phuong phap luy thua can ma tran doi xung.")

    x = normalize_2(initial_vector)
    previous_lambda: Optional[float] = None
    history: List[Dict[str, Any]] = []
    delta = float("inf")

    for iteration in range(1, max_iter + 1):
        z = A @ x
        z_norm = float(np.linalg.norm(z, ord=2))
        if z_norm <= eps:
            return 0.0, x, {
                "iterations": iteration,
                "residual": z_norm,
                "delta": 0.0,
                "history": history,
                "converged": True,
            }

        x_next = z / z_norm
        if float((x_next.T @ x)[0, 0]) < 0:
            x_next *= -1

        lam = rayleigh_quotient(A, x_next)
        residual = float(np.linalg.norm(A @ x_next - lam * x_next, ord=2))
        delta = min(
            float(np.linalg.norm(x_next - x, ord=2)),
            float(np.linalg.norm(x_next + x, ord=2)),
        )
        lambda_delta = (
            float("inf")
            if previous_lambda is None
            else abs(lam - previous_lambda)
        )

        history.append(
            {
                "iteration": iteration,
                "lambda": lam,
                "vector": x_next.copy(),
                "residual": residual,
                "delta": delta,
            }
        )

        if (
            previous_lambda is not None
            and delta <= eps
            and lambda_delta <= eps * max(1.0, abs(lam))
        ):
            return lam, fix_vector_sign(x_next), {
                "iterations": iteration,
                "residual": residual,
                "delta": delta,
                "history": history,
                "converged": True,
            }

        x = x_next
        previous_lambda = lam

    lam = rayleigh_quotient(A, x)
    residual = float(np.linalg.norm(A @ x - lam * x, ord=2))
    return lam, fix_vector_sign(x), {
        "iterations": max_iter,
        "residual": residual,
        "delta": delta,
        "history": history,
        "converged": False,
    }


def complete_orthonormal_basis(
    columns: List[np.ndarray],
    dimension: int,
    tol: float,
) -> np.ndarray:
    basis: List[np.ndarray] = []

    for column in columns:
        v = np.array(column, dtype=float).reshape(dimension, 1)
        for q in basis:
            v -= q * float((q.T @ v)[0, 0])
        for q in basis:
            v -= q * float((q.T @ v)[0, 0])

        norm = float(np.linalg.norm(v, ord=2))
        if norm > tol:
            basis.append(v / norm)

    for i in range(dimension):
        v = np.zeros((dimension, 1))
        v[i, 0] = 1.0
        for q in basis:
            v -= q * float((q.T @ v)[0, 0])
        for q in basis:
            v -= q * float((q.T @ v)[0, 0])

        norm = float(np.linalg.norm(v, ord=2))
        if norm > tol:
            basis.append(fix_vector_sign(v / norm))

        if len(basis) == dimension:
            break

    if len(basis) != dimension:
        raise RuntimeError("Khong the bo sung thanh co so truc chuan.")

    return np.column_stack([v.reshape(-1) for v in basis])


def deflated_svd(
    matrix: np.ndarray,
    initial_vector: Optional[np.ndarray] = None,
    eps: float = DEFAULT_EPS,
    max_iter: int = DEFAULT_MAX_ITER,
    rank_tol: Optional[float] = None,
) -> Dict[str, Any]:
    A = np.array(matrix, dtype=float)
    if A.ndim != 2:
        raise ValueError("Du lieu dau vao phai la mot ma tran hai chieu.")

    m, n = A.shape
    if initial_vector is None:
        initial_vector = np.ones((m, 1))
    y0 = normalize_2(initial_vector)
    if y0.shape[0] != m:
        raise ValueError(f"Vector khoi dau phai co {m} phan tu.")

    B0 = A @ A.T
    B_current = B0.copy()
    max_rank = min(m, n)
    scale = max(float(np.linalg.norm(B0, ord=2)), 1.0)
    if rank_tol is None:
        rank_tol = max(m, n) * np.finfo(float).eps * np.sqrt(scale)
    eigen_tol = max(eps, rank_tol * rank_tol)

    left_vectors: List[np.ndarray] = []
    right_vectors: List[np.ndarray] = []
    singular_values: List[float] = []
    deflation_steps: List[Dict[str, Any]] = []

    for step in range(1, max_rank + 1):
        B_before = (B_current + B_current.T) / 2.0
        eigenvalue, u, info = power_method_symmetric(
            B_before,
            y0,
            eps=eps,
            max_iter=max_iter,
        )
        eigenvalue = 0.0 if abs(eigenvalue) <= eigen_tol else eigenvalue

        if eigenvalue <= eigen_tol:
            break

        sigma = float(np.sqrt(eigenvalue))
        v = A.T @ u / sigma
        v = normalize_2(v)

        B_after = B_before - eigenvalue * (u @ u.T)
        B_after = (B_after + B_after.T) / 2.0
        B_after[np.abs(B_after) < 10 * eps] = 0.0

        left_vectors.append(u)
        right_vectors.append(v)
        singular_values.append(sigma)
        deflation_steps.append(
            {
                "step": step,
                "matrix_before": B_before,
                "eigenvalue": eigenvalue,
                "singular_value": sigma,
                "left_vector": u,
                "right_vector": v,
                "matrix_after": B_after,
                "iterations": info["iterations"],
                "residual": info["residual"],
                "converged": info["converged"],
            }
        )
        B_current = B_after

    rank = len(singular_values)
    U = complete_orthonormal_basis(left_vectors, m, tol=max(rank_tol, eps))
    V = complete_orthonormal_basis(right_vectors, n, tol=max(rank_tol, eps))

    sigma_diag = np.zeros(min(m, n))
    sigma_diag[:rank] = singular_values

    Sigma = np.zeros((m, n))
    for i in range(min(m, n)):
        Sigma[i, i] = sigma_diag[i]

    Sigma_plus = np.zeros((n, m))
    for i in range(rank):
        Sigma_plus[i, i] = 1.0 / sigma_diag[i]

    pseudo_inverse = V @ Sigma_plus @ U.T
    condition_number = (
        sigma_diag[0] / sigma_diag[rank - 1]
        if rank == min(m, n) and rank > 0
        else np.inf
    )

    return {
        "U": U,
        "Sigma": Sigma,
        "V": V,
        "VT": V.T,
        "singular_values": sigma_diag,
        "rank": rank,
        "ATA": A.T @ A,
        "AAT": B0,
        "pseudo_inverse": pseudo_inverse,
        "condition_number": condition_number,
        "initial_vector": y0,
        "deflation_steps": deflation_steps,
        "final_deflated_matrix": B_current,
    }


def svd_decomposition(
    matrix: np.ndarray,
    eps: float = DEFAULT_EPS,
    rank_tol: Optional[float] = None,
) -> Dict[str, Any]:
    initial_vector = np.ones((np.asarray(matrix).shape[0], 1))
    return deflated_svd(matrix, initial_vector, eps=eps, rank_tol=rank_tol)


def reconstruct(result: Dict[str, Any]) -> np.ndarray:
    return result["U"] @ result["Sigma"] @ result["VT"]  # type: ignore[operator]


def truncated_svd_factors(
    result: Dict[str, Any],
    k: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return U_k, Sigma_k, V_k.T for the rank-k SVD approximation."""
    U = np.asarray(result["U"], dtype=float)
    Sigma = np.asarray(result["Sigma"], dtype=float)
    VT = np.asarray(result["VT"], dtype=float)
    singular_values = np.asarray(result["singular_values"], dtype=float).reshape(-1)
    max_terms = min(Sigma.shape[0], Sigma.shape[1], singular_values.size)

    if k < 0 or k > max_terms:
        raise ValueError(f"So gia tri ky di n phai nam trong doan [0, {max_terms}].")

    U_k = U[:, :k]
    Sigma_k = np.diag(singular_values[:k])
    VT_k = VT[:k, :]

    return U_k, Sigma_k, VT_k


def truncated_svd_approximation(result: Dict[str, Any], k: int) -> np.ndarray:
    """Approximate A by the first k largest singular values."""
    U_k, Sigma_k, VT_k = truncated_svd_factors(result, k)
    return U_k @ Sigma_k @ VT_k


def ask_truncated_svd_approximation(A: np.ndarray, result: Dict[str, Any]) -> None:
    max_terms = min(A.shape)
    if max_terms == 0:
        return

    try:
        raw_k = input(
            f"\nNhap n de tinh xap xi A bang n gia tri ky di lon nhat "
            f"(0 <= n <= {max_terms}, Enter de bo qua): "
        ).strip().lower()
    except EOFError:
        return

    if raw_k in {"", "n", "no", "khong", "k"}:
        return

    if raw_k in {"y", "yes", "c", "co"}:
        try:
            raw_k = input(f"Nhap n (0 <= n <= {max_terms}): ").strip()
        except EOFError:
            return

    while True:
        try:
            k = int(raw_k)
            U_k, Sigma_k, VT_k = truncated_svd_factors(result, k)
            A_k = U_k @ Sigma_k @ VT_k
        except ValueError as exc:
            print(f"Gia tri n khong hop le: {exc}")
            try:
                raw_k = input(f"Nhap lai n (0 <= n <= {max_terms}): ").strip()
            except EOFError:
                return
            continue

        error = float(np.linalg.norm(A - A_k, ord="fro"))
        norm_A = float(np.linalg.norm(A, ord="fro"))
        relative_error = 0.0 if norm_A <= 1e-15 else error / norm_A

        singular_values = np.asarray(result["singular_values"], dtype=float)
        total_energy = float(np.sum(singular_values**2))
        kept_energy = float(np.sum(singular_values[:k] ** 2))
        energy_ratio = 0.0 if total_energy <= 1e-15 else kept_energy / total_energy

        print_matrix(f"U_{k} dung de tinh A_{k}", U_k)
        print_matrix(f"Sigma_{k} dung de tinh A_{k}", Sigma_k)
        print_matrix(f"V_{k}.T dung de tinh A_{k}", VT_k)
        print_matrix(
            f"Ma tran xap xi A_{k} = U_{k} @ Sigma_{k} @ V_{k}.T",
            A_k,
        )
        print(f"Sai so xap xi ||A - A_{k}||_F: {error:.3e}")
        print(f"Sai so tuong doi: {relative_error:.6f}")
        print(f"Ti le nang luong giu lai: {energy_ratio:.6%}")
        return


def solve_least_squares(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    result = svd_decomposition(A)
    return result["pseudo_inverse"] @ b  # type: ignore[operator]


def main() -> None:
    script_dir = Path(__file__).resolve().parent

    if len(sys.argv) > 1:
        input_path = Path(sys.argv[1])
        candidates = [input_path if input_path.is_absolute() else script_dir / input_path]
    else:
        candidates = [script_dir / "svd.txt", script_dir / "input.txt"]

    found_path = next((path for path in candidates if path.exists()), None)

    if found_path is not None:
        A = read_matrix(found_path)
        source = str(found_path)
    else:
        A = np.array(
            [
                [3.0, 3.0, 7.0],
                [3.0, 9.0, 10.0],
                [8.0, 2.0, 10.0],
                [2.0, 10.0, 9.0],
            ]
        )
        source = "ma tran demo theo de bai"

    y = np.ones((A.shape[0], 1))
    result = deflated_svd(A, y)
    A_rebuilt = reconstruct(result)
    error = np.linalg.norm(A - A_rebuilt, ord="fro")

    print("=" * 78)
    print("SVD bang thuat toan luy thua va xuong thang Wielandt")
    print("Tim tri rieng cua B = A @ A.T, voi y = [1, 1, 1, 1]^T")
    print("VTR o moi buoc duoc chuan hoa theo chuan 2 bang 1.")
    print("=" * 78)
    print(f"Du lieu doc tu: {source}")

    print_matrix("A", A)
    print_vector("Vector khoi dau y sau khi chuan hoa 2", result["initial_vector"])  # type: ignore[arg-type]
    print_matrix("B0 = A @ A.T", result["AAT"])  # type: ignore[arg-type]

    for item in result["deflation_steps"]:  # type: ignore[union-attr]
        step = item["step"]
        print("\n" + "-" * 78)
        print(f"Buoc xuong thang {step}")
        print_matrix(f"B{step - 1}", item["matrix_before"])
        print(f"lambda_{step} = {item['eigenvalue']:.10f}")
        print(f"sigma_{step} = sqrt(lambda_{step}) = {item['singular_value']:.10f}")
        print(f"So lan lap luy thua: {item['iterations']}")
        print(f"Sai so residual ||B*v - lambda*v||_2: {item['residual']:.3e}")
        print_vector(
            f"VTR u_{step}, ||u_{step}||_2 = {np.linalg.norm(item['left_vector']):.10f}",
            item["left_vector"],
        )
        print_vector(f"Vector ky di phai v_{step}", item["right_vector"])
        print_matrix(
            f"B{step} = B{step - 1} - lambda_{step} * u_{step} * u_{step}.T",
            item["matrix_after"],
        )

    print("\n" + "=" * 78)
    print_vector("Cac gia tri ky di", result["singular_values"])  # type: ignore[arg-type]
    print(f"Hang cua A: {result['rank']}")
    print_matrix("U", result["U"])  # type: ignore[arg-type]
    print_matrix("Sigma", result["Sigma"])  # type: ignore[arg-type]
    print_matrix("V.T", result["VT"])  # type: ignore[arg-type]
    print_matrix("Ma tran tai tao U @ Sigma @ V.T", A_rebuilt)
    print_matrix("Nghich dao suy rong A^+", result["pseudo_inverse"])  # type: ignore[arg-type]
    print(f"\nSai so tai tao theo chuan Frobenius: {error:.3e}")
    print(f"So dieu kien cua ma tran: {result['condition_number']}")
    ask_truncated_svd_approximation(A, result)
    print("=" * 78)


if __name__ == "__main__":
    main()
