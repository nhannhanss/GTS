import numpy as np

def fixed_point_iteration(G, x0, mode, tol=1e-6, num_iters=10, q=None):
    """
    Giải hệ phương trình phi tuyến bằng phương pháp lặp đơn.
    Có hỗ trợ điều kiện dừng chuẩn với hệ số co q.
    """
    x = np.array(x0, dtype=float)
    
    print(f"\n{'Vòng lặp':<10} | {'Giá trị X (Nghiệm dự đoán)'}")
    print("-" * 60)
    print(f"{0:<10} | {x}")

    # Tính ngưỡng dừng
    if q is not None:
        nguong = (1 - q) / q * tol
        print(f"[*] Dùng điều kiện chuẩn với q = {q} → ngưỡng = {nguong:.2e}")
    else:
        nguong = tol
        print(f"[*] Không có q → dùng sai số tương đối trực tiếp")

    for k in range(1, num_iters + 1):
        x_new = G(x)
        print(f"{k:<10} | {x_new}")

        if mode == 2:
            # Sai số tương đối chuẩn vô cùng
            sai_so = np.linalg.norm(x_new - x, np.inf) / max(np.linalg.norm(x_new, np.inf), 1e-12)

            if sai_so < nguong:
                print("-" * 60)
                print(f"[*] Hội tụ sau {k} vòng lặp với sai số = {sai_so:.2e}")
                return x_new, k

        x = x_new

    print("-" * 60)
    if mode == 1:
        print(f"[*] Hoàn thành đúng {num_iters} vòng lặp.")
    else:
        print(f"[!] Chưa đạt epsilon sau {num_iters} vòng lặp.")
        
    return x, num_iters


# ==========================================
# CHƯƠNG TRÌNH CHÍNH
# ==========================================
if __name__ == "__main__":
    np.set_printoptions(precision=12, floatmode='fixed')

    print("--- BƯỚC 1: THIẾT LẬP HỆ ---")
    try:
        num_vars = int(input("Nhập số ẩn: "))
        var_names = input("Nhập tên biến (cách nhau bởi khoảng trắng): ").split()

        if len(var_names) != num_vars:
            print("Lỗi: số biến không khớp!")
            exit()

        print("\nNhập hệ dạng X = G(X)")
        expressions = []
        for var in var_names:
            expr = input(f"{var} = ")
            expressions.append(expr)

        math_env = {
            "sin": np.sin, "cos": np.cos, "tan": np.tan,
            "exp": np.exp, "log": np.log, "sqrt": np.sqrt,
            "pi": np.pi, "e": np.e
        }

        def G_dynamic(vals):
            local_env = dict(zip(var_names, vals))
            env = {**math_env, **local_env}
            return np.array([eval(expr, {"__builtins__": {}}, env) for expr in expressions], dtype=float)

        print("\n--- BƯỚC 2: GIÁ TRỊ BAN ĐẦU ---")
        x0 = [float(input(f"{var}_0 = ")) for var in var_names]

        print("\n--- BƯỚC 3: CHỌN CHẾ ĐỘ ---")
        print("1. Lặp theo số vòng")
        print("2. Lặp theo epsilon (chuẩn có q)")
        mode = int(input("Chọn: "))

        if mode == 1:
            n = int(input("Số vòng lặp: "))
            result, steps = fixed_point_iteration(G_dynamic, x0, mode=1, num_iters=n)

        elif mode == 2:
            eps = float(input("Nhập epsilon: "))
            max_iter = int(input("Số vòng tối đa: "))

            # Nhập q (có thể bỏ qua)
            q_input = input("Nhập q (bỏ trống nếu không có): ").strip()
            q = float(q_input) if q_input else None

            result, steps = fixed_point_iteration(
                G_dynamic, x0,
                mode=2,
                tol=eps,
                num_iters=max_iter,
                q=q
            )
        else:
            print("Lựa chọn sai!")
            exit()

        print("\n--- KẾT QUẢ ---")
        for name, val in zip(var_names, result):
            print(f"{name} ≈ {val:.12f}")

    except Exception as e:
        print(f"Lỗi: {e}")