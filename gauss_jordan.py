import numpy as np

class Gauss_Jordan_Algorithms:
    np.set_printoptions(suppress=True, linewidth=np.inf, precision=10)

    def __init__(self):
        self.matrix = np.loadtxt("siu.txt", delimiter=' ')
        self.index_row = []
        self.index_column = []

        self.n = 3  # 🔥 TỰ CHỌN SỐ ẨN TẠI ĐÂY

    def find_pivot_element(self):
        pivot_element = 0

        for row in range(len(self.matrix)):
            if row in self.index_row:
                continue

            max_row = np.amax(abs(self.matrix[row, :self.n]))

            if (1 in self.matrix[row, :self.n]) or (-1 in self.matrix[row, :self.n]):
                pivot_element = 1
                row_pivot = row
                col_pivot = np.where(abs(self.matrix[row, :self.n]) == 1)[0][0]
                break

            elif max_row > pivot_element:
                pivot_element = max_row
                row_pivot = row
                col_pivot = np.where(abs(self.matrix[row, :self.n]) == pivot_element)[0][0]

        if pivot_element != 0:
            self.index_row.append(row_pivot)
            self.index_column.append(col_pivot)

            # 🔥 Lưu pivot
            self.pivot_value = self.matrix[row_pivot][col_pivot]
            self.pivot_pos = (row_pivot, col_pivot)

    def Gauss_Jordan_method(self):
        self.find_pivot_element()

        print(f"\n--- Buoc {len(self.index_row)} ---")
        print(f"Pivot tai (hang {self.pivot_pos[0]+1}, cot {self.pivot_pos[1]+1}) = {self.pivot_value}")

        zeros_array = np.zeros_like(self.matrix)

        for row in range(len(self.matrix)):
            if row == self.index_row[-1]:
                continue

            m = - self.matrix[row][self.index_column[-1]] / \
                self.matrix[self.index_row[-1]][self.index_column[-1]]

            zeros_array[row] = self.matrix[self.index_row[-1]] * m

        self.matrix = self.matrix + zeros_array

        print("Ma tran sau khu:")
        print(self.matrix)

    def normalize_pivot_element(self):
        for i in range(len(self.index_row)):
            r = self.index_row[i]
            c = self.index_column[i]
            self.matrix[r] = self.matrix[r] / self.matrix[r][c]

        print("\n--- Sau chuan hoa ---")
        print(self.matrix)

    def rank(self):
        A = self.matrix[:, :self.n]
        rankA = np.linalg.matrix_rank(A)
        rankAB = np.linalg.matrix_rank(self.matrix)

        if rankA < rankAB:
            print("\nHe PT vo nghiem!")
            with open("GJ_output.txt", "w") as f:
                f.write("He PT vo nghiem!")
        else:
            self.display_solutions()

    def display_solutions(self):
        X = self.matrix[:, self.n:]

        print("\n--- Nghiem (multi-B) ---")
        print(X)

        np.savetxt("GJ_output.txt", X, fmt="%.5f")

    def main(self):
        for _ in range(min(len(self.matrix), self.n)):
            self.Gauss_Jordan_method()

        self.normalize_pivot_element()
        self.rank()


# ===== RUN =====
try:
    RUN = Gauss_Jordan_Algorithms()
    RUN.main()
except Exception as e:
    print("Loi:", e)
    with open("GJ_output.txt", "w") as f:
        f.write("Da co loi xay ra!")