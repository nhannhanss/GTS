"""
Phương pháp lặp Gauss-Seidel
Giải hệ phương trình tuyến tính AX = B
"""


# ── 1. Kiểm tra chéo trội ────────────────────
def calDig(A):
    """
    Kiểm tra loại chéo trội của ma trận A.
    Trả về:
        1 → chéo trội hàng
        2 → chéo trội cột
        0 → không chéo trội
    """
    n = len(A)
    if all(abs(A[i][i]) > sum(abs(A[i][j]) for j in range(n) if j != i) for i in range(n)):
        return 1
    if all(abs(A[i][i]) > sum(abs(A[j][i]) for j in range(n) if j != i) for i in range(n)):
        return 2
    return 0


# ── 2. Chuyển AX=B → X = CX + D ─────────────
def setAtoC(A):
    n = len(A)
    C = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                C[i][j] = -A[i][j] / A[i][i]
    return C


def setBtoD(A, B):
    n = len(A)
    return [B[i] / A[i][i] for i in range(n)]


# ── 3. Chuẩn vector ───────────────────────────
def getNormVec(v, p=1):
    """p=1 → chuẩn vô cùng (max), p=2 → chuẩn 1 (sum)"""
    if p == 1:
        return max(abs(x) for x in v)
    return sum(abs(x) for x in v)


# ── 4. Hệ số co λ ────────────────────────────
def getY(C):
    """λ = max_i [ Q_i / (1 - P_i) ]"""
    n = len(C)
    lam = 0.0
    for i in range(n):
        P_i = sum(abs(C[i][j]) for j in range(i))
        Q_i = sum(abs(C[i][j]) for j in range(i, n))
        if 1 - P_i > 0:
            lam = max(lam, Q_i / (1 - P_i))
    return lam


# ── 5. Vòng lặp Seidel ───────────────────────
def SeidelLoop(C, D, p, lam, eps2, X0):
    """Lặp đến khi λ/(1-λ) * ||X^k - X^{k-1}|| ≤ eps2"""
    n = len(D)
    X = X0[:]
    iters = 0
    while True:
        X_old = X[:]
        for i in range(n):
            s = D[i]
            for j in range(i):      # dùng giá trị mới
                s += C[i][j] * X[j]
            for j in range(i, n):   # dùng giá trị cũ
                s += C[i][j] * X_old[j]
            X[i] = s
        iters += 1
        diff = [X[i] - X_old[i] for i in range(n)]
        if (lam / (1 - lam)) * getNormVec(diff, p) <= eps2:
            break
    return X, iters


# ── 6. Hàm chính ─────────────────────────────
def gauss_seidel(A, B, X0=None, eps=1e-3):
    """
    Giải AX = B bằng phương pháp lặp Gauss-Seidel.

    Tham số:
        A   : ma trận hệ số (list 2D)
        B   : vector vế phải (list)
        X0  : xấp xỉ ban đầu, mặc định = vector 0
        eps : sai số yêu cầu

    Trả về:
        X     : nghiệm xấp xỉ (list)
        iters : số vòng lặp
    """
    A = [list(map(float, row)) for row in A]
    B = list(map(float, B))
    n = len(A)
    X0 = [0.0] * n if X0 is None else list(map(float, X0))

    dig = calDig(A)
    if dig == 0:
        print("[!] Cảnh báo: ma trận không chéo trội, phương pháp có thể không hội tụ!")
    elif dig == 1:
        print("[OK] Chéo trội HÀNG → chuẩn vô cùng")
    else:
        print("[OK] Chéo trội CỘT  → chuẩn 1")

    p = 1 if dig <= 1 else 2
    C = setAtoC(A)
    D = setBtoD(A, B)
    lam = getY(C)
    print(f"     Hệ số co λ = {lam:.6f}")

    if lam >= 1:
        raise ValueError("λ ≥ 1, phương pháp không hội tụ!")

    X, iters = SeidelLoop(C, D, p, lam, eps / 2, X0)
    return X, iters


# ── 7. Nhập liệu & chạy ──────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("   PHƯƠNG PHÁP LẶP GAUSS-SEIDEL")
    print("=" * 50)

    n = int(input("\nNhập số ẩn n: "))

    print("\nNhập ma trận A (mỗi hàng cách nhau bằng dấu cách):")
    A = []
    for i in range(n):
        row = list(map(float, input(f"  Hàng {i+1}: ").split()))
        A.append(row)

    print("\nNhập vector B:")
    B = list(map(float, input("  B: ").split()))

    print("\nNhập xấp xỉ đầu X0 (nhấn Enter để dùng vector 0):")
    raw = input("  X0: ").strip()
    X0 = list(map(float, raw.split())) if raw else None

    eps = float(input("\nNhập sai số ε: "))

    print()
    X, iters = gauss_seidel(A, B, X0=X0, eps=eps)

    print(f"\n  Số vòng lặp : {iters}")
    print(f"  Nghiệm X    : {[round(x, 8) for x in X]}")

    AX = [sum(A[i][j] * X[j] for j in range(n)) for i in range(n)]
    print(f"  Kiểm tra AX : {[round(v, 6) for v in AX]}")
    print(f"  B           : {B}")
