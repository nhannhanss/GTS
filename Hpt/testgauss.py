import numpy as np

def gaussian_elimination_multiB(A, B):
    # Ép kiểu float
    A = A.astype(float)
    B = B.astype(float)
    
    # Nếu B là vector → chuyển thành ma trận cột
    if B.ndim == 1:
        B = B.reshape(-1, 1)

    n = A.shape[0]
    m = B.shape[1]

    # Ma trận mở rộng [A | B]
    Ab = np.hstack([A, B])

    print("--- Ma trận mở rộng ban đầu [A|B] ---")
    print(Ab)

    # 1. Khử tiến
    for i in range(n):
        # Pivoting
        max_row = np.argmax(abs(Ab[i:, i])) + i
        Ab[[i, max_row]] = Ab[[max_row, i]]

        print(f"\nPivot tại bước {i+1}: vị trí ({i},{i}) = {Ab[i,i]}")

        if np.isclose(Ab[i, i], 0):
            print("(!) Ma trận suy biến, không có nghiệm duy nhất")
            return None

        # Khử dưới
        for j in range(i + 1, n):
            ratio = Ab[j, i] / Ab[i, i]
            Ab[j, i:] -= ratio * Ab[i, i:]

        print(f"\n--- Sau khi khử cột {i+1} ---")
        print(np.round(Ab, 4))

    # 2. Giải ngược
    X = np.zeros((n, m))

    for i in range(n - 1, -1, -1):
        for k in range(m):
            X[i, k] = (Ab[i, n + k] - np.dot(Ab[i, i+1:n], X[i+1:n, k])) / Ab[i, i]

    print("\n--- Kết quả cuối cùng ---")
    print("Nghiệm X:")
    print(np.round(X, 6))

    return X


# ================== TEST ==================
A = np.array([[3, 2, -1, 3],
              [2, 5, -5, 8],
              [5, 4, 4, 6],
              [4, 8, 12, 14]])

# B có 2 cột (giải 2 hệ cùng lúc)
B = np.array([[2, 1],
              [2, 0],
              [13, 3],
              [14, 4]])

gaussian_elimination_multiB(A, B)