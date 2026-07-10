import sys

import numpy as np


np.set_printoptions(suppress=True, linewidth=180, precision=10)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


class newton_mat_inversion:
    max_refine_attempt = 10
    max_iterations = 100

    def __init__(self, A, n, eps, verbose=True):
        self.A = np.reshape(np.array(A, dtype=float), (n, n))
        self.n = n
        self.eps = eps
        self.verbose = verbose
        self.nr_iterations = 0

    def norm(self, A, norm_type=2):
        return np.linalg.norm(A, norm_type)

    def _print_matrix(self, title, M):
        if self.verbose:
            print(f"\n{title}")
            print(np.array2string(M, precision=10, suppress_small=True))

    def _print(self, text=""):
        if self.verbose:
            print(text)

    def __refine_initial_approx(self):
        E = np.eye(self.n)
        A = self.A

        norm_1 = self.norm(A, 1)
        norm_inf = self.norm(A, np.inf)
        X = A.T / (norm_1 * norm_inf)

        self._print("\n" + "=" * 72)
        self._print("TIM XAP XI DAU THEO CONG THUC X0 = A^T / (||A||_1 * ||A||_inf)")
        self._print(f"||A||_1   = {norm_1:.12g}")
        self._print(f"||A||_inf = {norm_inf:.12g}")
        self._print_matrix("X0 ban dau:", X)

        R = E - A @ X
        q = self.norm(R)
        self._print_matrix("R0 = I - A*X0:", R)
        self._print(f"q0 = ||R0||_2 = {q:.12g}")

        attempt = 0
        while q >= 1 and attempt < self.max_refine_attempt:
            attempt += 1
            X = X @ (2 * E - A @ X)
            R = E - A @ X
            q = self.norm(R)
            self.nr_iterations += 1
            self._print("\n" + "-" * 72)
            self._print(f"Hieu chinh X0 lan {attempt}: X <- X(2I - AX)")
            self._print_matrix(f"X0 sau hieu chinh lan {attempt}:", X)
            self._print_matrix(f"R = I - A*X0 sau hieu chinh lan {attempt}:", R)
            self._print(f"q = ||R||_2 = {q:.12g}")

        return X

    def __pure_newton(self, X_0):
        E = np.eye(self.n)
        A = self.A
        eps = self.eps
        X = np.array(X_0, dtype=float).copy()

        R = E - A @ X
        q0 = self.norm(R)
        norm_X0 = self.norm(X)

        self._print("\n" + "=" * 72)
        self._print("LAP NEWTON-SCHULZ: X(k+1) = X(k) * (2I - A*X(k))")
        self._print(f"||X0||_2 = {norm_X0:.12g}")
        self._print(f"q = ||I - A*X0||_2 = {q0:.12g}")

        if q0 >= 1:
            self._print("\nCanh bao: q >= 1, khong dung duoc danh gia sai so ly thuyet.")
            self._print("Chuong trinh van lap va dung theo ||I - A*X||_2 <= eps.")
            for k in range(1, self.max_iterations + 1):
                X = X @ (2 * E - A @ X)
                R = E - A @ X
                residual = self.norm(R)
                self.nr_iterations += 1
                self._print("\n" + "-" * 72)
                self._print(f"Lan lap {k}: residual = ||I - A*X||_2 = {residual:.12g}")
                self._print_matrix(f"X{k}:", X)
                if residual <= eps:
                    self._print(f"Dung sau {k} buoc vi residual <= eps.")
                    return X
            self._print("Khong dat eps trong gioi han lap.")
            return X

        q_power = q0
        error_bound = norm_X0 * q_power / (1 - q0)
        self._print(f"Danh gia sai so ban dau: ||A^(-1)-X0|| <= {error_bound:.12g}")
        self._print_matrix("X0:", X)

        k = 0
        while error_bound > eps and k < self.max_iterations:
            k += 1
            X = X @ (2 * E - A @ X)
            R = E - A @ X
            residual = self.norm(R)
            q_power = q_power * q_power
            error_bound = norm_X0 * q_power / (1 - q0)
            self.nr_iterations += 1

            self._print("\n" + "-" * 72)
            self._print(f"Lan lap {k}")
            self._print_matrix(f"X{k}:", X)
            self._print_matrix(f"R{k} = I - A*X{k}:", R)
            self._print(f"||R{k}||_2 thuc te       = {residual:.12g}")
            self._print(f"q^(2^{k}) dung danh gia = {q_power:.12g}")
            self._print(f"Danh gia sai so         = {error_bound:.12g}")

        self._print("\n" + "=" * 72)
        self._print(f"Newton ket thuc sau {k} buoc lap chinh, danh gia sai so = {error_bound:.12g}")
        return X

    def improved_newton(self):
        if abs(np.linalg.det(self.A)) < 1e-12:
            print("A khong kha nghich nen khong dua ra duoc ma tran nghich dao.")
            return np.full((self.n, self.n), float("nan"))
        X0 = self.__refine_initial_approx()
        return self.__pure_newton(X0)

    def pure_newton(self, X_0):
        if abs(np.linalg.det(self.A)) < 1e-12:
            print("A khong kha nghich nen khong dua ra duoc ma tran nghich dao.")
            return np.full((self.n, self.n), float("nan"))
        return self.__pure_newton(X_0)
