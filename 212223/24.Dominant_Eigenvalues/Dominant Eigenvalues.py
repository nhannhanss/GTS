#Khai báo thư viện
from pathlib import Path
import sys
import numpy as np
import  math

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
np.set_printoptions(precision=8, suppress=True)
#Load file
input_path = Path(__file__).with_name("input.txt")
with open(input_path, "r", encoding="utf-8") as f:
    a = f.readline()
    n =  int(a)
    print('Ma trận cỡ: {} x {}'.format(n, n))
    b = f.readline()
    b = b.split()
    c = f.read()
X = []
for i in (b):
    X.append(float(i))
if len(X) != n:
    raise ValueError("Vector Y cần {} số, nhưng input.txt có {} số.".format(n, len(X)))
X = np.array(X)
Y = X.reshape(n, 1)
#print('Vector Y là: ',X)
# Y = np.random.rand(n, 1)
c = c.split()
A = []
for i in c:
    A.append(float(i))
if len(A) != n * n:
    raise ValueError("Ma trận A cỡ {} x {} cần {} số, nhưng input.txt có {} số.".format(n, n, n * n, len(A)))
A = np.array(A).reshape(n, n)
print('Ma trận A là: ')
print(A)
print('_'*100)

E = 0.01
MAX_ITER = 200
#Chuẩn hóa
def Chuan_Hoa_Kem_He_So(M):
    maxi = abs(M[0][0])
    c = M[0][0]
    for i in range (len(M)):
        if maxi < abs(M[i][0]):
            maxi = abs(M[i][0])
            c = M[i][0]
    if abs(c) < 1e-12:
        raise ValueError("Không thể chuẩn hóa vector 0.")
    matrix = M / c
    return matrix, c

def Chuan_Hoa(M):
    return Chuan_Hoa_Kem_He_So(M)[0]
#Kiểm tra
def Kiem_tra(B, m, n):
    A = B[m] - B[n]
    return float(np.max(np.abs(A)))
#Lũy thừa
def Luy_thua(A, B, m):
    M = A.dot(B[m])
    return M

def Gia_tri_rieng_xap_xi(A, V):
    V_T = V.reshape(1, n)
    return (V_T.dot(A.dot(V)) / V_T.dot(V))[0][0]

def In_lan_lap(lan_lap, he_so, V):
    print('Lần lặp {}: lambda xấp xỉ = {}'.format(lan_lap, round(he_so, 8)))
    print('Vector sau chuẩn hóa:')
    print(V)

#Xử lí
def Xu_li(A, Y):
    B = [Chuan_Hoa(Y)]
    he_so_lap = []
    TH = 4

    for m in range(1, MAX_ITER + 1):
        Z = A.dot(B[-1])
        if np.max(np.abs(Z)) < 1e-12:
            sys.exit()

        Y_moi, he_so = Chuan_Hoa_Kem_He_So(Z)
        B.append(Y_moi)
        he_so_lap.append(he_so)
        In_lan_lap(m, he_so, Y_moi)

        if Kiem_tra(B, -1, -2) <= E:
            TH = 1
            break
        if len(B) >= 3 and Kiem_tra(B, -1, -3) <= E:
            TH = 3
            break


    return m, TH, B, he_so_lap
#Chuyển ma trận xuống thang
def Chuyen_MT(A, VTR, lamda):
    if np.allclose(A, A.T, atol=1e-8):
        print('Dùng xuống thang Wielandt cho ma trận đối xứng: A1 = A - lambda*v*v.T')
        V = VTR / np.linalg.norm(VTR)
        return A - lamda * V.dot(V.T)

    print('Dùng xuống thang tổng quát trong báo cáo: A1 = theta*A')
    index = int(np.argmax(np.abs(VTR[:, 0])))
    V = VTR / VTR[index][0]
    hang_i = A[index:index + 1, :]
    return A - V.dot(hang_i)
for i in range(n):
    m, TH, B, he_so_lap = Xu_li(A, Y)

    if TH == 1:
        VTR = B[-1]
        lamda = he_so_lap[-1]
        lamda_rayleigh = Gia_tri_rieng_xap_xi(A, VTR)
        print('Sau {} lần lặp'.format(m))
        print('Giá trị riêng theo hệ số chuẩn hóa là: ', lamda)
        print('Giá trị riêng theo Rayleigh để kiểm tra là: ', lamda_rayleigh)
        print('Vector riêng tương ứng là: ')
        print(VTR)
        A = Chuyen_MT(A, VTR, lamda)
        print('Ma trận A mới sau khi biến đổi là:')
        print(A)
        Y = np.ones((n, 1))
        print('_' * 100)
    elif TH == 3:
        AmY = A.dot(B[-1])
        Am1Y = A.dot(AmY)
        Am2Y = A.dot(Am1Y)
        lamda_N = max(Am2Y)/max(AmY)
        lamda_N = math.sqrt(lamda_N[0])

        VTR_N = Am1Y + lamda_N * AmY
        VTR_N = Chuan_Hoa(VTR_N)
        print('Sau {} lần lặp'.format(m))
        print('Giá trị riêng là: ', round(lamda_N, 4))
        print('Vector tương ứng là: ')
        print(VTR_N)
        break

    elif TH == 4:
        M = B[-1]
        AmY = A.dot(M)
        Am1Y = A.dot(AmY)
        a_1 = Am1Y[0][0]
        a_2 = Am1Y[1][0]
        b_1 = AmY[0][0]
        b_2 = AmY[1][0]
        c_1 = M[0][0]
        c_2 = M[1][0]
        a = 1
        b = (a_1 * c_2 - c_1 * a_2) / (c_1 * b_2 - b_1 * c_2)
        c = (b_1 * a_2 - a_1 * b_2) / (c_1 * b_2 - b_1 * c_2)
        print('Phươnng trình tìm đc: Z^2 + {}Z + {} = 0 '.format(b, c))
        print()
        denta = b ** 2 - 4 * a * c
        if denta >= 0:
            print('Phương trình có denta >= 0')
        else:
            lamda_1 = complex(-b / (2 * a), -math.sqrt(abs(denta)) / (2 * a))
            lamda_2 = complex(-b / (2 * a), math.sqrt(abs(denta)) / (2 * a))
            VTR_1 = Am1Y - lamda_1 * AmY
            VTR_2 = Am1Y - lamda_2 * AmY
            print('Giá trị riêng là: {}'.format(lamda_1))
            print('Vector riêng tương ứng là: ')
            print(VTR_1)
            print('*' * 100)
            print('Gía trị riêng là: {}'.format(lamda_2))
            print('Vector riêng tương ứng là: ')
            print(VTR_2)
        break

