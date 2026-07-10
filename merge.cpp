#include <iostream>
using namespace std;

void merge(int leftArray[], int rightArray[], int array[], int leftSize, int rightSize) {
    int i = 0, l = 0, r = 0;

    // Trộn 2 mảng
    while (l < leftSize && r < rightSize) {
        if (leftArray[l] <= rightArray[r]) { // <= để stable
            array[i++] = leftArray[l++];
        } else {
            array[i++] = rightArray[r++];
        }
    }

    // Thêm phần còn lại
    while (l < leftSize) {
        array[i++] = leftArray[l++];
    }

    while (r < rightSize) {
        array[i++] = rightArray[r++];
    }
}

void mergeSort(int array[], int length) {
    if (length <= 1) return; // base case

    int middle = length / 2;

    // Tạo mảng con
    int* leftArray = new int[middle];
    int* rightArray = new int[length - middle];

    // Copy dữ liệu
    for (int i = 0; i < middle; i++) {
        leftArray[i] = array[i];
    }

    for (int i = middle; i < length; i++) {
        rightArray[i - middle] = array[i];
    }

    // Đệ quy
    mergeSort(leftArray, middle);
    mergeSort(rightArray, length - middle);

    // Trộn lại
    merge(leftArray, rightArray, array, middle, length - middle);

    // Giải phóng bộ nhớ
    delete[] leftArray;
    delete[] rightArray;
}

int main() {
    int array[] = {8, 2, 5, 3, 4, 7, 6, 1};
    int length = sizeof(array) / sizeof(array[0]);

    mergeSort(array, length);

    for (int i = 0; i < length; i++) {
        cout << array[i] << " ";
    }

    return 0;
}