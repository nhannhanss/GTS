import math

def g(x):
    return math.cbrt(1 - 3*(x**2))

def fixed_point(tol):
    print(f"{'Bước':<5} {'x':<10} {'Sai số':<15}")
    
    x = -2
    step = 0
    error = float('inf')
    q = 0.8087200329
    
    while error > tol:
        x_new = g(x)

        # Sai số tương đối
        error = abs((x_new - x)/x_new) if x_new != 0 else float('inf')

        step += 1
        print(f"{step:<5} {x_new:.8f} {error:.10e}")

        x_old = x
        x = x_new

        if step > 100:
            print("Đã lặp quá 100 lần, hãy kiểm tra lại")
            break
            
    print(f"\nVậy nghiệm gần đúng là {x:.8f}")
    print(f"Ước lượng sai số: |x_n - x*| <= {(q/(1-q))*abs(x - x_old):.10f}")
    
    return x

fixed_point(0.00000005)