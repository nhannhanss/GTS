from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

np.set_printoptions(precision=10, suppress=True)

EPS = 1e-12


def read_matrix(filepath: Union[str, Path]) -> np.ndarray:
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

    first = lines[0].split()
    body = lines[1:]
    if len(first) == 1 and _is_int_token(first[0]):
        n = int(float(first[0]))
        values = [float(x) for x in " ".join(body).split()]
        if len(values) != n * n:
            raise ValueError(f"Ma tran {n}x{n} can {n*n} so, nhung input co {len(values)} so.")
        return np.array(values, dtype=float).reshape(n, n)

    rows = [[float(x) for x in line.split()] for line in lines]
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("Cac hang cua ma tran phai co cung so phan tu.")
    if len(rows) != width:
        raise ValueError(f"Danilevsky can ma tran vuong, nhung input co kich thuoc {len(rows)}x{width}.")
    return np.array(rows, dtype=float)


def _is_int_token(token: str) -> bool:
    try:
        return float(token).is_integer()
    except ValueError:
        return False


def print_matrix(name: str, matrix: np.ndarray) -> None:
    print(f"\n{name}:")
    for row in np.asarray(matrix):
        print("  [" + "  ".join(_format_number(x, width=14) for x in row) + "]")


def print_vector(name: str, vector: np.ndarray) -> None:
    values = ", ".join(_format_number(x) for x in np.asarray(vector).reshape(-1))
    print(f"{name}: [{values}]")


def _format_number(value: complex, width: int = 0) -> str:
    z = complex(value)
    if abs(z.imag) < 1e-10:
        text = f"{z.real:.10g}"
    elif abs(z.real) < 1e-10:
        text = f"{z.imag:.10g}j"
    else:
        sign = "+" if z.imag >= 0 else "-"
        text = f"{z.real:.10g}{sign}{abs(z.imag):.10g}j"
    return f"{text:>{width}}" if width else text


def _trim_small(matrix: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    out = np.array(matrix, dtype=float, copy=True)
    out[np.abs(out) < eps] = 0.0
    return out


def build_transform(A: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    pivot = A[k, k - 1]
    if abs(pivot) <= EPS:
        raise ZeroDivisionError("Phan tu tru bang 0, can doi hang/cot truoc khi bien doi.")

    n = A.shape[0]
    M = np.eye(n)
    M[k - 1, :] = A[k, :]

    M_inv = np.eye(n)
    M_inv[k - 1, :] = -A[k, :] / pivot
    M_inv[k - 1, k - 1] = 1.0 / pivot
    return M, M_inv


def swap_similarity(A: np.ndarray, k: int, j: int) -> Tuple[np.ndarray, np.ndarray]:
    n = A.shape[0]
    P = np.eye(n)
    P[[k - 1, j], :] = P[[j, k - 1], :]
    return P @ A @ P.T, P.T


def frobenius_polynomial(F: np.ndarray) -> np.ndarray:
    n = F.shape[0]
    coeffs = np.ones(n + 1)
    coeffs[1:] = -F[0, :]
    return coeffs


def polynomial_to_string(coeffs: np.ndarray, variable: str = "lambda") -> str:
    pieces: List[str] = []
    degree = len(coeffs) - 1
    for i, coef in enumerate(coeffs):
        power = degree - i
        if abs(coef) < 1e-10:
            continue

        sign = "-" if coef < 0 else "+"
        abs_coef = abs(float(coef))

        if power == 0:
            term = f"{abs_coef:.10g}"
        elif power == 1:
            term = variable if abs(abs_coef - 1.0) < 1e-10 else f"{abs_coef:.10g}{variable}"
        else:
            term = f"{variable}^{power}" if abs(abs_coef - 1.0) < 1e-10 else f"{abs_coef:.10g}{variable}^{power}"

        if not pieces:
            pieces.append(term if sign == "+" else f"-{term}")
        else:
            pieces.append(f" {sign} {term}")

    return "".join(pieces) if pieces else "0"


def _sort_roots(roots: np.ndarray) -> np.ndarray:
    return np.array(sorted(roots, key=lambda z: (-complex(z).real, -complex(z).imag)))


def frobenius_eigenvector(lam: complex, n: int) -> np.ndarray:
    powers = [lam ** power for power in range(n - 1, -1, -1)]
    return np.array(powers, dtype=complex).reshape(n, 1)


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    v = np.array(vector, dtype=complex).reshape(-1, 1)
    norm = np.linalg.norm(v)
    if norm <= EPS:
        return v
    v = v / norm
    pivot = int(np.argmax(np.abs(v[:, 0])))
    if abs(v[pivot, 0]) > EPS:
        phase = v[pivot, 0] / abs(v[pivot, 0])
        v = v / phase
    v[np.abs(v.real) < 1e-10] = 1j * v[np.abs(v.real) < 1e-10].imag
    return v


def residual_norm(A: np.ndarray, lam: complex, vector: np.ndarray) -> float:
    v = np.array(vector, dtype=complex).reshape(-1, 1)
    return float(np.linalg.norm(A.astype(complex) @ v - lam * v))


def Danilevski(
    A: np.ndarray,
    verbose: bool = True,
    eps: float = EPS,
    return_report: bool = False,
) -> Any:
    matrix = np.array(A, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Danilevsky can ma tran vuong.")

    n = matrix.shape[0]
    current = matrix.copy()
    # current = S @ A @ S_inv. Eigenvectors of A are S_inv @ y.
    S_inv_total = np.eye(n)
    steps: List[Dict[str, Any]] = []

    if verbose:
        print("=" * 78)
        print("PHUONG PHAP DANILEVSKY")
        print("Muc tieu: dua A ve dang Frobenius de lay phuong trinh dac trung.")
        print("=" * 78)
        print_matrix("A ban dau", current)

    k = n - 1
    step_no = 1
    while k > 0:
        if verbose:
            print("\n" + "-" * 78)
            print(f"Buoc {step_no}: xu ly hang k = {k + 1}, cot tru a[{k + 1},{k}]")
            print(f"Phan tu tru a[{k + 1},{k}] = {_format_number(current[k, k - 1])}")

        if abs(current[k, k - 1]) <= eps:
            swap_col: Optional[int] = None
            for j in range(k - 1):
                if abs(current[k, j]) > eps:
                    swap_col = j
                    break

            if swap_col is None:
                raise ValueError(
                    "Gap truong hop suy bien tach khoi, ban hien tai can ma tran co "
                    "phan tu tru khac 0 sau doi hang/cot."
                )

            current, P_inv = swap_similarity(current, k, swap_col)
            S_inv_total = S_inv_total @ P_inv
            if verbose:
                print(f"Phan tu tru bang 0, doi dong/cot {k} voi {swap_col + 1}.")
                print_matrix("Ma tran sau doi dong/cot", current)
            continue

        M, M_inv = build_transform(current, k)
        next_matrix = _trim_small(M @ current @ M_inv)
        S_inv_total = S_inv_total @ M_inv

        step_info = {
            "step": step_no,
            "k": k,
            "pivot": current[k, k - 1],
            "matrix_before": current.copy(),
            "M": M,
            "M_inv": M_inv,
            "matrix_after": next_matrix.copy(),
            "S_inv_total": S_inv_total.copy(),
        }
        steps.append(step_info)

        if verbose:
            print_matrix("M", M)
            print_matrix("M^-1", M_inv)
            print_matrix(f"A_{step_no} = M * A_{step_no - 1} * M^-1", next_matrix)
            print_matrix("Tich luy S^-1 de doi vector rieng ve A ban dau", S_inv_total)

        current = next_matrix
        k -= 1
        step_no += 1

    F = _trim_small(current)
    coeffs = frobenius_polynomial(F)
    roots = _sort_roots(np.roots(coeffs))

    eigenvectors: List[np.ndarray] = []
    eigenpairs: List[Dict[str, Any]] = []
    for i, lam in enumerate(roots, start=1):
        y = frobenius_eigenvector(lam, n)
        x = normalize_vector(S_inv_total.astype(complex) @ y)
        res = residual_norm(matrix, lam, x)
        eigenvectors.append(x)
        eigenpairs.append(
            {
                "index": i,
                "eigenvalue": lam,
                "frobenius_vector": y,
                "eigenvector": x,
                "residual": res,
            }
        )

    if verbose:
        print("\n" + "=" * 78)
        print_matrix("Dang Frobenius F", F)
        print_vector("He so phuong trinh dac trung", coeffs)
        print("Phuong trinh dac trung:")
        print(f"  p(lambda) = {polynomial_to_string(coeffs)} = 0")
        print("\nGia tri rieng va vector rieng:")
        for pair in eigenpairs:
            i = pair["index"]
            lam = pair["eigenvalue"]
            print(f"\nGia tri rieng lambda_{i} = {_format_number(lam)}")
            print_vector(f"Vector rieng cua F y_{i}", pair["frobenius_vector"])
            print_vector(f"Vector rieng cua A x_{i}, ||x_{i}||_2 = {np.linalg.norm(pair['eigenvector']):.10f}", pair["eigenvector"])
            print(f"Sai so ||A*x_{i} - lambda_{i}*x_{i}||_2 = {pair['residual']:.3e}")
        print("=" * 78)

    report = {
        "frobenius_matrix": F,
        "characteristic_coefficients": coeffs,
        "characteristic_polynomial": polynomial_to_string(coeffs),
        "eigenvalues": roots,
        "eigenvectors": eigenvectors,
        "eigenpairs": eigenpairs,
        "steps": steps,
        "S_inv": S_inv_total,
    }
    if return_report:
        return report
    return list(roots), eigenvectors


def findValue(A: np.ndarray) -> List[complex]:
    coeffs = frobenius_polynomial(np.asarray(A, dtype=float))
    return list(_sort_roots(np.roots(coeffs)))


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    if len(sys.argv) > 1:
        input_path = Path(sys.argv[1])
        candidates = [input_path if input_path.is_absolute() else script_dir / input_path]
    else:
        candidates = [script_dir / "input.txt"]

    found_path = next((path for path in candidates if path.exists()), None)
    if found_path is not None:
        A = read_matrix(found_path)
        print(f"Doc input tu: {found_path}")
    else:
        A = np.array(
            [
                [1.0, 2.0, 3.0, 4.0],
                [2.0, 1.0, 2.0, 3.0],
                [3.0, 2.0, 1.0, 2.0],
                [4.0, 3.0, 2.0, 1.0],
            ]
        )
        print("Khong thay input.txt, dung ma tran demo trong file.")

    Danilevski(A, verbose=True, return_report=True)


if __name__ == "__main__":
    main()
