import numpy as np

def numerical_jacobian(F, x, h=1e-5):
    n = len(x)
    J = np.zeros((n, n))
    f_x = F(x)
    
    for j in range(n):
        x_step = np.copy(x)
        x_step[j] += h
        f_x_step = F(x_step)
        J[:, j] = (f_x_step - f_x) / h
        
    return J, f_x

# 🔥 NEWTON MODIFIED
def newton_modified_system(F, x0, mode, tol=1e-6, num_iters=10):
    x = np.array(x0, dtype=float)
    
    print(f"\n{'Vòng lặp':<10} | {'Giá trị X (Nghiệm dự đoán)'}")
    print("-" * 65)
    print(f"{0:<10} | {x}")

    # ✅ TÍNH JACOBIAN 1 LẦN DUY NHẤT
    J, _ = numerical_jacobian(F, x)

    for k in range(1, num_iters + 1):
        # chỉ tính F(x)
        _, f_x = numerical_jacobian(F, x)

        try:
            delta_x = np.linalg.solve(J, -f_x)
        except np.linalg.LinAlgError:
            print("-" * 65)
            print("[!] Lỗi: Jacobian suy biến. Dừng.")
            return x, k

        x_new = x + delta_x
        print(f"{k:<10} | {x_new}")

        # kiểm tra epsilon
        if mode == 2:
            sai_so = np.linalg.norm(delta_x, np.inf)
            if sai_so < tol:
                print("-" * 65)
                print(f"[*] Hội tụ sau {k} vòng lặp.")
                return x_new, k

        x = x_new

    print("-" * 65)
    if mode == 1:
        print(f"[*] Đã chạy đủ {num_iters} vòng.")
    else:
        print(f"[!] Chưa đạt epsilon sau {num_iters} vòng.")

    return x, num_iters

# ==========================================
# MAIN
# ==========================================
def main():
    np.set_printoptions(precision=12, floatmode='fixed')
    
    print("--- BƯỚC 1: THIẾT LẬP HỆ PHƯƠNG TRÌNH F(X) = 0 ---")
    
    num_vars = int(input("Nhập số lượng ẩn (VD: 2): "))
    var_names = input("Nhập tên các ẩn (VD: x y): ").split()
    
    if len(var_names) != num_vars:
        print("Lỗi: Số lượng tên ẩn không khớp!")
        return
        
    print("\nNhập các hàm F(X) = 0")
    print("VD: x**2 + y**2 - 4")
    
    expressions = []
    for i in range(num_vars):
        expr = input(f"F{i+1}({', '.join(var_names)}) = ")
        expressions.append(expr)
        
    math_env = {
        "sin": np.sin, "cos": np.cos, "tan": np.tan,
        "exp": np.exp, "log": np.log, "sqrt": np.sqrt,
        "pi": np.pi, "e": np.e
    }
    
    def F_dynamic(vars_values):
        local_env = dict(zip(var_names, vars_values))
        env = {**math_env, **local_env}
        
        return np.array([
            eval(expr, {"__builtins__": {}}, env)
            for expr in expressions
        ], dtype=float)

    print("\n--- BƯỚC 2: NHẬP GIÁ TRỊ KHỞI TẠO ---")
    x0 = []
    for var in var_names:
        val = float(input(f"{var}_0 = "))
        x0.append(val)

    print("\n--- BƯỚC 3: CHỌN CHẾ ĐỘ ---")
    print("1. Số vòng lặp")
    print("2. Sai số epsilon")
    
    mode = int(input("Chọn (1 hoặc 2): "))
    
    if mode == 1:
        n = int(input("Nhập số vòng lặp: "))
        sol, it = newton_modified_system(F_dynamic, x0, mode=1, num_iters=n)
    elif mode == 2:
        eps = float(input("Nhập epsilon: "))
        max_iter = int(input("Max vòng lặp: "))
        sol, it = newton_modified_system(F_dynamic, x0, mode=2, tol=eps, num_iters=max_iter)
    else:
        print("Lựa chọn không hợp lệ.")
        return

    print("\nKẾT QUẢ:")
    for name, val in zip(var_names, sol):
        print(f"{name} ≈ {val:.12f}")

# chạy chương trình
if __name__ == "__main__":
    main()