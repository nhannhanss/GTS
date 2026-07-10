import math

# ============================================================
# 1. KHU VỰC NHẬP DỮ LIỆU
# ============================================================
def f(x):
    # Hàm số của bài toán
    return x**5 - 3*x**3 + 2*x**2 - x + 5

# Chọn điểm Fourier d và điểm xuất phát x0
# (Đảm bảo d là đầu mút thỏa mãn f(d)*f''(d) > 0, x0 là đầu mút còn lại)
d = -2.2      # Điểm bất động (Fourier)
x0 = -2.1     # Điểm chạy ban đầu

# Khai báo m1, M1 (min và max của |f'(x)| trên khoảng [a,b])
# TỚ ĐỂ TẠM GIÁ TRỊ GIẢ ĐỊNH, cậu nhớ tự đạo hàm và thay số thật vào nhé!
m1 = 15.0     # min |f'(x)|
M1 = 25.0     # max |f'(x)|

# Sai số tương đối yêu cầu:
epsilon_tuong_doi = 5e-8

# ============================================================
# 2. THUẬT TOÁN DÂY CUNG (ĐÁNH GIÁ SAI SỐ TƯƠNG ĐỐI)
# ============================================================
def giai_day_cung_tuong_doi(f, d, x0, m1, M1, sai_so_cho_phep):
    if f(d) * f(x0) >= 0:
        print("[-] Lỗi: f(d) và f(x0) không trái dấu. Hãy kiểm tra lại d và x0!")
        return None

    # Tính hệ số k của công thức 2 lần xấp xỉ liên tiếp
    he_so_k = (M1 - m1) / m1

    # Tạo tiêu đề bảng siêu chi tiết để chép vào bài thi
    header = f"{'Lần lặp k':<10} | {'x_k':<15} | {'x_{k+1} (x_new)':<17} | {'Sai số tuyệt đối':<18} | {'Sai số tương đối':<20}"
    print(header)
    print("-" * 90)

    buoc = 0
    x_k = x0

    while True:
        # 1. Tính x_{k+1} theo công thức Dây cung
        tu_so = f(x_k) * (x_k - d)
        mau_so = f(x_k) - f(d)
        
        if mau_so == 0:
            print("[-] Lỗi: Mẫu số bằng 0, thuật toán gãy!")
            return None
            
        x_new = x_k - (tu_so / mau_so)
        
        # 2. Tính sai số tuyệt đối (Công thức 2 lần xấp xỉ liên tiếp)
        sai_so_tuyet_doi = he_so_k * abs(x_new - x_k)
        
        # 3. Tính sai số tương đối = Sai số tuyệt đối / |x_{k+1}|
        sai_so_tuong_doi = sai_so_tuyet_doi / abs(x_new)
        
        # In dữ liệu của bước hiện tại
        print(f"{buoc:<10} | {x_k:<15.10f} | {x_new:<17.10f} | {sai_so_tuyet_doi:<18.10f} | {sai_so_tuong_doi:<20.10f}")

        # 4. KIỂM TRA ĐIỀU KIỆN DỪNG THEO SAI SỐ TƯƠNG ĐỐI
        if sai_so_tuong_doi <= sai_so_cho_phep:
            return x_new, sai_so_tuong_doi

        # 5. Cập nhật x_k cho vòng lặp tiếp theo
        x_k = x_new
        buoc += 1

# ============================================================
# 3. CHẠY VÀ KẾT LUẬN
# ============================================================
print(f"[+] Bắt đầu giải phương trình bằng DÂY CUNG với sai số tương đối <= {epsilon_tuong_doi * 100}%")
ket_qua = giai_day_cung_tuong_doi(f, d, x0, m1, M1, epsilon_tuong_doi)

if ket_qua:
    nghiem, sai_so_cuoi = ket_qua
    print("-" * 90)
    print(f"==> KẾT LUẬN (Chép vào bài thi):")
    print(f"    - Nghiệm xấp xỉ là: x = {nghiem:.10f}")
    print(f"    - Sai số tương đối: {sai_so_cuoi:.10f} (Đã thỏa mãn điều kiện <= {epsilon_tuong_doi})")