import math
import matplotlib.pyplot as plt


# ===== 1. LOAD DỮ LIỆU TRAINING =====
def load_data():
    return [
        (6, 3, "A"),
        (4, 4, "A"),
        (3, 7, "A"),
        (6, 5, "B"),
        (5, 6, "B"),
        (3, 3, "A"),
        (4, 2, "A"),
        (7, 7, "B"),
        (8, 6, "B"),
        (6, 6, "B")
    ]


# ===== 2. TÍNH KHOẢNG CÁCH EUCLID =====
def compute_distance(p1, p2):
    x1, y1 = p1
    x2, y2 = p2
    return math.sqrt((x1 - x2)**2 + (y1 - y2)**2)


# ===== 3. TÌM K LÁNG GIỀNG GẦN NHẤT =====
def get_neighbors(data, new_point, k):

    distances = []

    print("\nKhoảng cách từ điểm test đến các điểm training:")

    for x, y, label in data:
        d = compute_distance((x, y), new_point)

        print(f"Điểm ({x},{y}) - lớp {label} → khoảng cách = {round(d,2)}")

        distances.append((d, label, (x, y)))

    distances.sort()

    k = min(k, len(data))

    return distances[:k]


# ===== 4. DỰ ĐOÁN NHÃN =====
def predict_label(neighbors):

    labels = [label for _, label, _ in neighbors]

    print("\nCác láng giềng gần nhất:")

    for d, label, point in neighbors:
        print(f"Điểm {point} - lớp {label} - khoảng cách {round(d,2)}")

    result = max(set(labels), key=labels.count)

    return result


# ===== 5. VẼ ĐỒ THỊ =====
def plot_points(data, new_point, neighbors):

    xA = []
    yA = []
    xB = []
    yB = []

    for x, y, label in data:
        if label == "A":
            xA.append(x)
            yA.append(y)
        else:
            xB.append(x)
            yB.append(y)

    # Vẽ điểm training
    plt.scatter(xA, yA, color="blue", label="Class A")
    plt.scatter(xB, yB, color="green", label="Class B")

    # Vẽ điểm test
    plt.scatter(new_point[0], new_point[1],
                color="red", marker="X", s=200, label="Test Point")

    # Vẽ các K láng giềng gần nhất
    for d, label, point in neighbors:
        plt.scatter(point[0], point[1],
                    facecolors='none', edgecolors='black', s=200)

    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("Minh họa thuật toán KNN")
    plt.legend()
    plt.grid(True)

    plt.show()


# ===== CHƯƠNG TRÌNH CHÍNH =====

data = load_data()

print("Dữ liệu training:")
for x, y, label in data:
    print(f"({x},{y}) → lớp {label}")

# Nhập điểm test
x_test = float(input("\nNhập x của điểm test: "))
y_test = float(input("Nhập y của điểm test: "))

new_point = (x_test, y_test)

# Nhập K
k = int(input("Nhập giá trị K: "))

neighbors = get_neighbors(data, new_point, k)

result = predict_label(neighbors)

print("\nKẾT QUẢ DỰ ĐOÁN:", result)

# Vẽ đồ thị
plot_points(data, new_point, neighbors)
