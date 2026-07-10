import math

def f(x):
    return math.log(x) - 1

def df(x):
    return 1/x

def newton_raphson(x0, tol):
    x = x0
    step = 0 
    error = float('inf')

    print(f"{'Bước': <5} {'x': <10} {'f(x)': <10} {'Sai số': <15}")

    while error > tol:
        fx = f(x)
        dfx = df(x)

        # Kiểm tra đạo hàm
        if abs(dfx) < 1e-10:
            print('Lỗi đạo hàm quá nhỏ')
            break

        # Công thức Newton
        x_new = x - fx / dfx

        # Sai số tương đối
        error = abs((x_new - x)/x_new) if x_new != 0 else float('inf')

        step += 1

        # In đúng giá trị
        print(f"{step:<5} {x_new:<10.6f} {f(x_new):<10.6f} {error:<15.15f}")

        x = x_new

    return x


# Chạy thử
newton_raphson(2.71, 0.0000005)