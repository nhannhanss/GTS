import math
def g(x):
    return math.cbrt(1 - 3*(x**2))
def fixed_point(ss):
    print (f"{'Bước':<5} {'a':<10}")
    
    x = -2
    step = 0
    error = float('inf')
    q = 0.8087200329
    
    while error > ss:
        x_new = g(x)
        error = abs(x_new-x)

        x_old = x
        x = x_new
        print(f"\n{step:<5} {x:.8f}")
        step += 1

        if step > 100:
            print("đã lặp quá 100 lần, hãy kiểm tra lại hàm hoặc giá trị x đầu tiên")
            break
            
    print(f"Vậy nghiệm gần đúng là {x:.8f}")
    print(f"và sai số là |x_n-x^*| <= {(q/(1-q))*abs(x_old - x):.10f}")
    return x
fixed_point(0.00000005)