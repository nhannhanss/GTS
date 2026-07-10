import math

def f(x):
    return math.log(x) - 1

def phuong_phap_day_cung(d, x0, epsilon):
    """
    d: Điểm chốt cố định (thỏa mãn f(d)*f''(d) > 0)
    x0: Điểm bắt đầu di động
    epsilon: Độ chính xác (sai số cho phép)
    """
    x_n = x0
    buoc = 0
    
    print(f"{'Bước':<10} | {'x_n':<15} | {'f(x_n)':<15} | {'Sai số':<15}")
    print("-" * 60)

    while True:
        # Công thức lặp với d cố định
        f_xn = f(x_n)
        f_d = f(d)
        
        # Tính x_tiep_theo
        x_next = x_n - f_xn * (d - x_n) / (f_d - f_xn)
        
        sai_so = abs(x_next - x_n)
        buoc += 1
        
        print(f"{buoc:<10} | {x_next:<15.6f} | {f(x_next):<15.6e} | {sai_so:<15.6e}")
        
        if sai_so < epsilon:
            return x_next
        
        x_n = x_next

# --- Chạy thử nghiệm ---
# Từ phân tích trước: d = 2 (điểm chốt), x0 = 3 (điểm bắt đầu)
nghiem = phuong_phap_day_cung(d=2, x0=3, epsilon=0.0005)

print("-" * 60)
print(f"Nghiem gan dung tìm được: {nghiem:.8f}")
print(f"Nghiem dung (e): {math.e:.8f}")