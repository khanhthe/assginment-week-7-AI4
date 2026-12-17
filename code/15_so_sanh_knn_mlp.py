"""Bài tập buổi 8 - Hoạt động: phân loại hoa Iris bằng scikit-learn.

Chạy k-NN và MLP (cấu hình đúng như slide), so sánh độ chính xác trên tập kiểm tra.
Chạy từ thư mục gốc:  python code/15_so_sanh_knn_mlp.py
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)

TEN_LOP = ["setosa", "versicolor", "virginica"]

# ---------- 1. Dữ liệu: chia 70/30, giữ tỉ lệ lớp (giống các slide) ----------
df = pd.read_csv("data/iris.csv")
X, y = df.iloc[:, :4].to_numpy(), df["nhan"].to_numpy()
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)
print(f"Tap train: {len(X_tr)} mau | Tap test: {len(X_te)} mau\n")

sc = StandardScaler().fit(X_tr)            # chỉ học tham số chuẩn hóa trên tập train
Xs_tr, Xs_te = sc.transform(X_tr), sc.transform(X_te)

# ---------- 2. Huấn luyện và đánh giá trên tập kiểm tra ----------
knn = KNeighborsClassifier(n_neighbors=5)
knn_raw = KNeighborsClassifier(n_neighbors=5).fit(X_tr, y_tr)       # không chuẩn hóa (như 04_knn_scratch.py)
knn.fit(Xs_tr, y_tr)                                                # có chuẩn hóa
mlp = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0)
mlp.fit(Xs_tr, y_tr)

ket_qua = {
    "k-NN (k=5), khong chuan hoa": (knn_raw, X_te),
    "k-NN (k=5), co chuan hoa": (knn, Xs_te),
    "MLP (16, 8), co chuan hoa": (mlp, Xs_te),
}
print("=== Do chinh xac tren tap kiem tra (45 mau) ===")
pred = {}
for ten, (m, Xt) in ket_qua.items():
    pred[ten] = m.predict(Xt)
    acc = accuracy_score(y_te, pred[ten])
    sai = int((pred[ten] != y_te).sum())
    print(f"{ten:30s} accuracy = {acc:.3f}  ({len(y_te) - sai}/{len(y_te)} dung, {sai} sai)")

for ten in ("k-NN (k=5), co chuan hoa", "MLP (16, 8), co chuan hoa"):
    print(f"\n--- {ten} ---")
    print("Ma tran nham lan (hang = thuc te, cot = du doan):")
    print(confusion_matrix(y_te, pred[ten]))
    print(classification_report(y_te, pred[ten], target_names=TEN_LOP, digits=3))

# Hình ma trận nhầm lẫn
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, ten in zip(ax, ("k-NN (k=5), co chuan hoa", "MLP (16, 8), co chuan hoa")):
    ConfusionMatrixDisplay.from_predictions(
        y_te, pred[ten], display_labels=TEN_LOP, cmap="Blues", ax=a, colorbar=False)
    a.set_title(f"{ten}\naccuracy = {accuracy_score(y_te, pred[ten]):.3f}", fontsize=10)
    a.set_xlabel("Du doan"); a.set_ylabel("Thuc te")
plt.tight_layout(); plt.savefig("results/ma_tran_nham_lan.png", dpi=150); plt.close()

# ---------- 3. Một lần chia có thể "may rủi": kiểm tra chéo và lặp nhiều lần chia ----------
print("\n=== Kiem tra cheo 5 phan (toan bo 150 mau; chuan hoa nam trong pipeline) ===")
mo_hinh = {
    "Cay quyet dinh": DecisionTreeClassifier(max_depth=3, random_state=0),
    "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
    "MLP (16, 8)": make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0)),
}
for ten, m in mo_hinh.items():
    s = cross_val_score(m, X, y, cv=5)
    print(f"{ten:15s} {s.mean():.3f} +/- {s.std():.3f}")

print("\n=== Lap lai 20 lan chia train/test khac nhau (random_state = 0..19) ===")
TEN_KNN, TEN_KNN_RAW, TEN_MLP = "k-NN (k=5), co chuan hoa", "k-NN (k=5), khong chuan hoa", "MLP (16, 8)"
acc = {TEN_KNN_RAW: [], TEN_KNN: [], TEN_MLP: []}
for seed in range(20):
    a, b, c, d = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    s = StandardScaler().fit(a)
    acc[TEN_KNN_RAW].append(KNeighborsClassifier(5).fit(a, c).score(b, d))
    acc[TEN_KNN].append(KNeighborsClassifier(5).fit(s.transform(a), c).score(s.transform(b), d))
    acc[TEN_MLP].append(
        MLPClassifier((16, 8), max_iter=2000, random_state=0).fit(s.transform(a), c).score(s.transform(b), d))
for ten, v in acc.items():
    print(f"{ten:30s} trung binh = {np.mean(v):.3f} | do lech chuan = {np.std(v):.3f} "
          f"| thap nhat = {np.min(v):.3f} | cao nhat = {np.max(v):.3f}")
for ten in (TEN_KNN_RAW, TEN_KNN):
    m, k = np.array(acc[TEN_MLP]), np.array(acc[ten])
    print(f"MLP so voi {ten}: thang {(m > k).sum()}/20 | hoa {(m == k).sum()}/20 | thua {(m < k).sum()}/20 lan")

# ---------- 4. So sánh thời gian ----------
import time
t = time.perf_counter(); KNeighborsClassifier(5).fit(Xs_tr, y_tr); t_knn_fit = time.perf_counter() - t
t = time.perf_counter(); MLPClassifier((16, 8), max_iter=2000, random_state=0).fit(Xs_tr, y_tr); t_mlp_fit = time.perf_counter() - t
print(f"\n=== Thoi gian huan luyen (1 lan) === k-NN: {t_knn_fit*1000:.1f} ms | MLP: {t_mlp_fit*1000:.1f} ms")
print(f"So tham so cua MLP (16,8): {sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)}")
