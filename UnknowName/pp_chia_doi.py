import math
def f(x):
    # Định nghĩa hàm số
    return 3* math.sin(x) +  x**3 - 8* x**2 + 8* x + 1

def bisection_method(a, b, tol):
    # 1. Kiểm tra điều kiện đầu vào
    if f(a) * f(b) >= 0:
        print("Lỗi: Hàm số không đổi dấu trong khoảng [a, b]")
        return None

    step = 1
    condition = True
    print(f"\n{'Bước':<10} {'c (Điểm giữa)':<20} {'f(c)':<20}")

    while condition:
        # 2. Chia đôi khoảng
        c = (a + b) / 2
        
        print(f"{step:<10} {c:<20.8f} {f(c):<20.8f}")

        # 3. Quyết định chọn nửa khoảng nào tiếp theo
        if f(a) * f(c) < 0:
            b = c
        else:
            a = c

        step = step + 1
        # 4. Điều kiện dừng
        condition = abs(a-b) > tol
    print(f"Nghiệm xấp xỉ tìm được là: {c:.8f}")
    return c

bisection_method(6, 7, 0.0000005)