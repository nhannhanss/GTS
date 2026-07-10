import math
def f(x):
    return x - math.cos(x)
def df(x):
    return 1 + math.sin(x)
def newton_raphson(x0, ss):
    x = x0
    step = 0 
    print(f"{'Bước': <5} {'x': <10} {'f(x)': <10} {'Sai số': <15}")
    error = float('inf')

    while error > ss:
        fx = f(x)
        dfx = df(x)
        if dfx < 1e-10:
            print('Lỗi đạo hàm quá nhỏ')
            break

        x_new = x - fx / dfx
        error = abs(x_new - x)
        step += 1
        
        print(f"{step: <5} {x_new:<10.6f} {f(x): <10.6f} {error:<15.15f}")
        x = x_new

    return x

newton_raphson(0.5, 0.001)