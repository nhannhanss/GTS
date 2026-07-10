import math

# ============================================================
# 1. KHU VỰC NHẬP DỮ LIỆU (Simon chỉnh sửa ở đây)
# ============================================================
def f(x):
    # Hàm số của bài 6
    return x**5 - 3*x**3 + 2*x**2 - x + 5

a = -2.2       # Đầu mút trái
b = -2.1       # Đầu mút phải

# Sai số tương đối yêu cầu: 0.05% = 0.0005
epsilon_tuong_doi = 0.0005  

# ============================================================
# 2. THUẬT TOÁN CHIA ĐÔI (ĐÁNH GIÁ HẬU NGHIỆM)
# ============================================================
def giai_chia_doi_hau_nghiem(f, a, b, sai_so_cho_phep):
    if f(a) * f(b) >= 0:
        print("[-] Lỗi: f(a) và f(b) không trái dấu. Hãy kiểm tra lại khoảng phân ly!")
        return None

    # Tạo tiêu đề bảng siêu chi tiết để chép vào bài thi
    header = f"{'Lần lặp':<8} | {'a':<12} | {'b':<12} | {'c (Nghiệm)':<12} | {'f(c)':<6} | {'Delta c':<10} | {'Sai số tương đối (delta)':<25}"
    print(header)
    print("-" * 105) # Đã fix cứng độ dài đường kẻ ở đây

    buoc = 0
    while True:
        buoc += 1
        c = (a + b) / 2
        
        # 1. Tính sai số tuyệt đối (Delta c)
        sai_so_tuyet_doi = (b - a) / 2
        
        # 2. Tính sai số tương đối (Hậu nghiệm) = Delta c / |c|
        sai_so_tuong_doi = sai_so_tuyet_doi / abs(c)
        
        # Lấy dấu của f(c)
        gia_tri_fc = f(c)
        dau_fc = "+" if gia_tri_fc > 0 else "-"
        
        # In dữ liệu của bước hiện tại (In 5 chữ số sau dấu phẩy cho gọn)
        print(f"{buoc:<8} | {a:<12.10f} | {b:<12.10f} | {c:<12.10f} | {dau_fc:^6} | {sai_so_tuyet_doi:<10.10f} | {sai_so_tuong_doi:<25.10f}")

        # 3. KIỂM TRA ĐIỀU KIỆN DỪNG THEO SAI SỐ TƯƠNG ĐỐI
        if sai_so_tuong_doi <= sai_so_cho_phep:
            break

        # 4. Cập nhật khoảng phân ly mới
        if f(a) * gia_tri_fc < 0:
            b = c
        else:
            a = c

    # Trả về nghiệm cuối cùng và sai số tương đối của nó
    return c, sai_so_tuong_doi

# ============================================================
# 3. CHẠY VÀ KẾT LUẬN
# ============================================================
print(f"[+] Bắt đầu giải phương trình với sai số tương đối <= {epsilon_tuong_doi * 100}%")
ket_qua = giai_chia_doi_hau_nghiem(f, a, b, epsilon_tuong_doi)

if ket_qua:
    nghiem, sai_so_cuoi = ket_qua
    print("-" * 105) # <--- ĐÃ FIX LỖI Ở ĐÂY
    print(f"==> KẾT LUẬN (Chép vào bài thi):")
    print(f"    - Nghiệm xấp xỉ là: x = {nghiem:.4f}")
    print(f"    - Sai số tương đối: {sai_so_cuoi:.5f} (Đã thỏa mãn điều kiện <= {epsilon_tuong_doi})")