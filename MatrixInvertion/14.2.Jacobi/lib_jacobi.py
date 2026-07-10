import sys

import numpy as np


np.set_printoptions(suppress=True, linewidth=180, precision=10)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


class jacobi_mat_inversion:
    max_iterations = 10000

    def __init__(self, A, n, eps, verbose=True):
        self.A = np.reshape(np.array(A, dtype=float), (n, n))
        self.eps = eps
        self.n = n
        self.verbose = verbose

    def _print(self, text=""):
        if self.verbose:
            print(text)

    def _print_matrix(self, title, M):
        if self.verbose:
            print(f"\n{title}")
            print(np.array2string(M, precision=10, suppress_small=True))

    def __norm(self, A, norm_type=2):
        return np.linalg.norm(A, norm_type)

    def __check_domination(self, A):
        n = A.shape[0]
        diag_abs = np.abs(np.diag(A))
        row_off = np.sum(np.abs(A), axis=1) - diag_abs
        col_off = np.sum(np.abs(A), axis=0) - diag_abs

        self._print("\n" + "=" * 72)
        self._print("KIEM TRA CHEO TROI")
        for i in range(n):
            self._print(
                f"i={i + 1}: |a_ii|={diag_abs[i]:.12g}, "
                f"tong hang ngoai cheo={row_off[i]:.12g}, "
                f"tong cot ngoai cheo={col_off[i]:.12g}"
            )

        row_dom = np.all(diag_abs > row_off)
        col_dom = np.all(diag_abs > col_off)
        if row_dom:
            self._print("Ket luan: A cheo troi hang, dung chuan vo cung.")
            return 1
        if col_dom:
            self._print("Ket luan: A cheo troi cot, dung chuan 1.")
            return -1
        self._print("Ket luan: A khong cheo troi hang/cot theo dieu kien Jacobi.")
        return 0

    def __norm_for_domination(self, A, domination_status):
        if domination_status == 1:
            return self.__norm(A, np.inf)
        return self.__norm(A, 1)

    def __norm_name(self, domination_status):
        return "||.||_inf" if domination_status == 1 else "||.||_1"

    def __lambda_value(self, A, domination_status):
        if domination_status == 1:
            return 1.0
        diag_abs = np.abs(np.diag(A))
        return float(np.max(diag_abs) / np.min(diag_abs))

    def __predecessor_iteration(self, X0, B, T, q, lda, domination_status):
        norm_name = self.__norm_name(domination_status)
        X = X0.copy()
        X1 = B @ X0 + T
        first_delta = self.__norm_for_domination(X1 - X0, domination_status)
        q_power = 1.0
        bound = lda * q_power * first_delta / (1 - q)

        self._print("\n" + "=" * 72)
        self._print("JACOBI - DANH GIA TIEN NGHIEM")
        self._print(f"||X1 - X0|| = {first_delta:.12g} theo {norm_name}")
        self._print(f"Cong thuc: sai_so_k <= lambda * q^k/(1-q) * ||X1-X0||")
        self._print_matrix("X0:", X)
        self._print(f"Danh gia sai so tai k=0: {bound:.12g}")

        k = 0
        while bound > self.eps and k < self.max_iterations:
            k += 1
            X = B @ X + T
            q_power *= q
            bound = lda * q_power * first_delta / (1 - q)

            self._print("\n" + "-" * 72)
            self._print(f"Lan lap {k}")
            self._print_matrix(f"X{k} = B*X{k - 1} + T:", X)
            self._print(f"q^{k} = {q_power:.12g}")
            self._print(f"Danh gia sai so tien nghiem = {bound:.12g}")

        self._print(f"\nKet thuc tien nghiem sau {k} buoc, sai so danh gia = {bound:.12g}")
        return X

    def __successor_iteration(self, X0, B, T, q, lda, domination_status):
        norm_name = self.__norm_name(domination_status)
        old_X = X0.copy()
        new_X = B @ old_X + T
        k = 1
        delta = self.__norm_for_domination(new_X - old_X, domination_status)
        bound = lda * q * delta / (1 - q)

        self._print("\n" + "=" * 72)
        self._print("JACOBI - DANH GIA HAU NGHIEM")
        self._print(f"Cong thuc: sai_so_k <= lambda * q/(1-q) * ||Xk-X(k-1)||")
        self._print_matrix("X0:", old_X)
        self._print_matrix("X1 = B*X0 + T:", new_X)
        self._print(f"||X1-X0|| = {delta:.12g} theo {norm_name}")
        self._print(f"Danh gia sai so hau nghiem = {bound:.12g}")

        while bound > self.eps and k < self.max_iterations:
            old_X = new_X
            new_X = B @ old_X + T
            k += 1
            delta = self.__norm_for_domination(new_X - old_X, domination_status)
            bound = lda * q * delta / (1 - q)

            self._print("\n" + "-" * 72)
            self._print(f"Lan lap {k}")
            self._print_matrix(f"X{k} = B*X{k - 1} + T:", new_X)
            self._print(f"||X{k}-X{k - 1}|| = {delta:.12g} theo {norm_name}")
            self._print(f"Danh gia sai so hau nghiem = {bound:.12g}")

        self._print(f"\nKet thuc hau nghiem sau {k} buoc, sai so danh gia = {bound:.12g}")
        return new_X

    def jacobi_iteration(self, mode=1):
        A = self.A
        n = self.n
        E = np.eye(n)

        if abs(np.linalg.det(A)) < 1e-12:
            print("A khong kha nghich nen khong dua ra duoc ma tran nghich dao.")
            return np.full((n, n), float("nan"))
        if np.any(np.isclose(np.diag(A), 0.0)):
            print("A co phan tu duong cheo bang 0, khong the lap Jacobi dang nay.")
            return np.full((n, n), float("nan"))

        domination_status = self.__check_domination(A)
        if domination_status == 0:
            print("A khong cheo troi nen khong ap dung duoc Jacobi theo dieu kien trong tai lieu.")
            return np.full((n, n), float("nan"))

        T = np.diag(1 / np.diag(A))
        B = E - T @ A
        q = self.__norm_for_domination(B, domination_status)
        lda = self.__lambda_value(A, domination_status)
        X0 = T.copy()

        self._print("\n" + "=" * 72)
        self._print("BIEN DOI AX = I THANH X = B*X + T")
        self._print_matrix("T = D^(-1):", T)
        self._print_matrix("B = I - T*A:", B)
        self._print(f"q = ||B|| = {q:.12g} theo {self.__norm_name(domination_status)}")
        self._print(f"lambda = {lda:.12g}")
        self._print_matrix("Chon X0 = T:", X0)

        if q >= 1:
            print("q >= 1 nen khong co dam bao hoi tu theo danh gia Jacobi.")
            return np.full((n, n), float("nan"))

        if mode == 1:
            return self.__predecessor_iteration(X0, B, T, q, lda, domination_status)
        return self.__successor_iteration(X0, B, T, q, lda, domination_status)
