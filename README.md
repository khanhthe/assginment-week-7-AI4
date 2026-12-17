# Bài tập buổi 8 – AI hoạt động như thế nào? (UET.AI2010)

**Họ và tên:** Nguyễn Thế Khanh  **MSSV:** 26022882  **Lớp:** AI4

Bài làm gồm ba phần theo slide "Thảo luận và hoạt động": (1) trả lời hai câu thảo luận,
(2) chạy k-NN và MLP trên bộ hoa Iris rồi so sánh độ chính xác trên tập kiểm tra,
(3) trả lời câu hỏi về sự khác biệt giữa các phương pháp.

## Cấu trúc thư mục

```
.
├── code/                       # 14 tệp của giảng viên + 15_so_sanh_knn_mlp.py (bài làm)
├── data/                       # iris.csv, diem_thi.csv, khach_hang.csv
├── results/                    # kết quả chạy thật: *.txt và ma_tran_nham_lan.png
├── gen_data.py                 # sinh lại dữ liệu (seed cố định)
├── requirements.txt
└── README.md                   # báo cáo này
```

## Cách chạy lại

Chạy từ thư mục gốc của repo:

```bash
pip install -r requirements.txt
python code/15_so_sanh_knn_mlp.py      # bài làm chính; ghi hình vào results/
python code/04_knn_scratch.py          # k-NN viết từ đầu (các tệp 01–14 chạy tương tự)
```

Môi trường đã chạy: Python 3, scikit-learn 1.9.1. Slide ghi rõ kết quả có thể lệch nhẹ nếu khác phiên bản thư viện.

---

## Phần 1. Thảo luận

### Câu 1. Khi nào nên dùng hệ chuyên gia thay vì học máy?

Nên dùng hệ chuyên gia khi **tri thức đã có sẵn dưới dạng luật rõ ràng** và dữ liệu thì ít hoặc khó gán nhãn:

- **Luật ổn định, phạm vi hẹp.** Ví dụ tư vấn thuế, cấu hình máy tính, chẩn đoán lỗi thiết bị: quy tắc do con người viết ra và ít thay đổi. Học máy không có lợi thế vì không cần "khám phá" quy luật.
- **Cần giải thích rõ ràng.** Hệ chuyên gia chỉ ra được chuỗi luật dẫn tới kết luận, nên kiểm toán và kiểm chứng được. Học máy chỉ ở mức trung bình, học sâu thì khó giải thích. Điều này quan trọng khi hậu quả sai lớn (y tế, pháp lý, tài chính).
- **Ít dữ liệu.** Học máy cần dữ liệu gán nhãn đủ nhiều. Khi chưa có dữ liệu mà đã có chuyên gia, viết luật là cách nhanh hơn.
- **Cập nhật có kiểm soát.** Khi quy định đổi, chỉ cần sửa đúng luật liên quan. Mô hình học máy phải huấn luyện lại và đánh giá lại toàn bộ.

Ngược lại, nên chuyển sang học máy khi quy luật khó viết thành luật (ví dụ phân biệt loài hoa từ số đo cánh hoa) và đã có dữ liệu gán nhãn đủ lớn. Hạn chế của hệ chuyên gia là chi phí khai thác tri thức từ chuyên gia và việc sửa luật thủ công khi miền bài toán lớn dần.

### Câu 2. Vì sao học sâu cần rất nhiều dữ liệu và năng lực tính toán lớn?

**Về dữ liệu:**

1. **Rất nhiều tham số.** Mạng sâu có từ hàng triệu đến hàng tỷ trọng số. Dữ liệu ít thì mạng dễ *quá khớp*: nhớ dữ liệu huấn luyện và kém trên dữ liệu mới.
2. **Tự học biểu diễn đặc trưng.** Học sâu không dùng đặc trưng viết tay mà tự học từ dữ liệu thô (ảnh, tiếng nói, văn bản), nên cần nhiều ví dụ đa dạng để đặc trưng học được tổng quát hóa tốt.

Ví dụ từ chính bài thực hành: ở `14_regularization.py`, mạng MLP (100, 100) trên chỉ 180 mẫu huấn luyện (`make_moons`, nhiễu 0,35) cho độ chính xác train **0,906** nhưng test **0,850** khi không điều chuẩn. Khoảng cách giữa hai số này là dấu hiệu quá khớp, và phải dùng weight decay hoặc early stopping để giảm. Với mạng lớn hơn nhiều lần thì càng cần nhiều dữ liệu để không rơi vào tình trạng này.

**Về tính toán:**

1. Huấn luyện là vòng lặp **lan truyền tới → tính mất mát → lan truyền ngược → hạ gradient** lặp qua nhiều epoch trên toàn bộ dữ liệu (xem `09_forward_backward.py`, `10_mlp_scratch.py`).
2. Lõi của mỗi bước là **nhân ma trận** cỡ lớn. GPU/TPU làm các phép nhân này song song nên rút ngắn đáng kể thời gian huấn luyện và suy luận.

Số liệu đo được trong bài này cho thấy chiều hướng đó dù quy mô nhỏ: MLP (16, 8) trên Iris chỉ có **243 tham số** nhưng huấn luyện mất khoảng **128 ms**, trong khi k-NN "huấn luyện" (chỉ lưu dữ liệu) mất khoảng **0,6 ms**. Mạng thực tế có số tham số lớn hơn nhiều bậc nên chi phí tăng theo. Đổi lại học sâu có chi phí điện năng cao và khó giải thích.

---

## Phần 2. Hoạt động – k-NN và MLP trên Iris

**Thiết lập (giống các slide):** `iris.csv` 150 mẫu, 4 đặc trưng, 3 lớp. Chia train/test = 70/30 (105/45 mẫu), `random_state=42`, `stratify=y`. Bộ chuẩn hóa `StandardScaler` chỉ học trên tập train. k-NN dùng k = 5; MLP có hai lớp ẩn (16, 8), `max_iter=2000`, `random_state=0`.

### 2.1. Độ chính xác trên tập kiểm tra (45 mẫu)

| Mô hình | Accuracy | Số mẫu đúng | Số mẫu sai |
|---|---|---|---|
| k-NN (k=5), **không** chuẩn hóa (giống `04_knn_scratch.py`) | **0,978** | 44/45 | 1 |
| k-NN (k=5), có chuẩn hóa | 0,911 | 41/45 | 4 |
| MLP (16, 8), có chuẩn hóa | 0,956 | 43/45 | 2 |

Cả ba mô hình đều phân loại đúng toàn bộ *setosa* (15/15) và *versicolor* (15/15). Mọi lỗi đều cùng một kiểu: nhầm *virginica* sang *versicolor*, với 1 mẫu (k-NN không chuẩn hóa), 2 mẫu (MLP) và 4 mẫu (k-NN có chuẩn hóa). Điều này hợp lý vì hai loài này nằm gần nhau trong không gian đặc trưng, còn *setosa* tách hẳn. Hình dưới vẽ ma trận nhầm lẫn của hai mô hình có chuẩn hóa.

![Ma trận nhầm lẫn](results/ma_tran_nham_lan.png)

Kết quả MLP (0,956; 2 mẫu virginica bị nhầm sang versicolor) và k-NN không chuẩn hóa (0,978) trùng với con số trong slide.

### 2.2. Một lần chia dữ liệu chưa đủ để kết luận

Tập kiểm tra chỉ có 45 mẫu, nên 1 mẫu thay đổi làm accuracy lệch gần 0,022. Vì vậy mình kiểm tra thêm bằng hai cách:

**Kiểm tra chéo 5 phần trên toàn bộ 150 mẫu** (chuẩn hóa đặt trong `Pipeline` để không rò rỉ dữ liệu):

| Mô hình | Accuracy (trung bình ± độ lệch chuẩn) |
|---|---|
| Cây quyết định (max_depth=3) | 0,960 ± 0,025 |
| k-NN (k=5) | 0,960 ± 0,025 |
| MLP (16, 8) | 0,967 ± 0,030 |

**Lặp lại 20 lần chia train/test khác nhau** (`random_state` = 0…19):

| Mô hình | Trung bình | Độ lệch chuẩn | Thấp nhất | Cao nhất |
|---|---|---|---|---|
| k-NN, không chuẩn hóa | 0,966 | 0,025 | 0,911 | 1,000 |
| k-NN, có chuẩn hóa | 0,951 | 0,033 | 0,889 | 1,000 |
| MLP (16, 8) | 0,969 | 0,026 | 0,911 | 1,000 |

MLP so với k-NN không chuẩn hóa: thắng 4 / hòa 14 / thua 2 trong 20 lần. MLP so với k-NN có chuẩn hóa: thắng 13 / hòa 5 / thua 2.

### 2.3. Nhận xét

- **Trên Iris, hai mô hình gần như ngang nhau.** Với lần chia cố định của slide, k-NN không chuẩn hóa nhỉnh hơn MLP (0,978 so với 0,956), nhưng chênh lệch này chỉ là **1 mẫu** trên 45. Khi lặp 20 lần chia, MLP (0,969) và k-NN không chuẩn hóa (0,966) chênh nhau không đáng kể. Không thể kết luận mô hình nào "tốt hơn" từ dữ liệu này.
- **Kiểm tra chéo cũng cho kết luận tương tự:** cả ba mô hình ở mức 0,96–0,97 và độ lệch chuẩn (≈ 0,03) lớn hơn cả khoảng cách giữa chúng.
- **Chuẩn hóa không giúp k-NN trên Iris.** Cả bốn đặc trưng đều đo bằng cm và cùng cỡ, và bản có chuẩn hóa kém hơn bản không chuẩn hóa ở cả lần chia cố định (0,911 so với 0,978) lẫn trung bình 20 lần (0,951 so với 0,966). Mình chỉ nêu quan sát này, chưa kiểm tra nguyên nhân. Lưu ý chuẩn hóa vẫn cần thiết với k-NN khi các đặc trưng khác thang đo (xem slide k-NN) và gần như bắt buộc với MLP.
- **Khác biệt rõ nhất nằm ở chi phí, không nằm ở độ chính xác:** k-NN không có bước huấn luyện (≈ 0,6 ms) nhưng phải lưu toàn bộ dữ liệu và tính khoảng cách tới mọi mẫu khi dự đoán. MLP huấn luyện lâu hơn (≈ 128 ms, 243 tham số) nhưng dự đoán chỉ là vài phép nhân ma trận. Thời gian đo trên máy chạy bài và chỉ có giá trị tương đối.

---

## Phần 3. Sự khác biệt giữa các phương pháp

### 3.1. Hệ chuyên gia – học máy – học sâu

| Tiêu chí | Hệ chuyên gia | Học máy | Học sâu |
|---|---|---|---|
| Nguồn tri thức | Luật do chuyên gia viết | Học từ dữ liệu có cấu trúc | Tự học đặc trưng từ dữ liệu thô |
| Dữ liệu cần | Ít | Vừa phải | Rất nhiều |
| Giải thích | Rõ ràng | Trung bình | Khó |
| Chi phí cập nhật | Sửa luật thủ công | Huấn luyện lại | Huấn luyện lại, cần GPU |
| Phù hợp với | Luật ổn định, phạm vi hẹp | Dữ liệu bảng, nhãn đủ | Ảnh, tiếng nói, ngôn ngữ |

Học sâu là **một nhánh của học máy**, và học máy là **một nhánh của AI**; học sâu không đồng nghĩa với toàn bộ AI.

### 3.2. Chọn phương pháp nào?

1. Luật có rõ, ổn định và cần giải thích được không? **Có** → hệ chuyên gia.
2. Nếu không rõ: có dữ liệu gán nhãn không?
   - Có, ít → học máy có giám sát (cây, hồi quy, k-NN…).
   - Có, rất nhiều và là dữ liệu phi cấu trúc (ảnh, tiếng nói, văn bản) → học sâu.
   - Không có nhãn → phân cụm; có tương tác với môi trường → học tăng cường.
3. Luôn đánh giá trên dữ liệu chưa dùng để huấn luyện và cân nhắc hậu quả khi sai.

**Áp vào bài Iris:** dữ liệu chỉ 150 mẫu, 4 đặc trưng dạng bảng, có nhãn → học máy cổ điển (k-NN, cây) là đủ, và kết quả ở Phần 2 xác nhận: MLP không đem lại lợi thế đáng kể so với k-NN hay cây. Slide cũng nhắc "không mặc định phương pháp phức tạp hơn luôn phù hợp hơn".

### 3.3. Bài học về đánh giá

- Chia dữ liệu train/test (hoặc train/validation/test) để tránh rò rỉ dữ liệu; chuẩn hóa chỉ học tham số trên tập train.
- Một con số accuracy trên tập test nhỏ rất dễ bị "may rủi": cần xem thêm kiểm tra chéo hoặc nhiều lần chia (Phần 2.2).
- Accuracy chưa đủ; ma trận nhầm lẫn, precision và recall cho thấy mô hình sai ở lớp nào, quan trọng khi hậu quả sai lớn.

---

## Kết quả các tệp mã kèm theo

Hai tệp mình chạy lại để dẫn số liệu trong báo cáo: `results/ketqua_14_regularization.txt` và `results/ketqua_12_digits.txt` (test accuracy 0,976 trên 1797 ảnh chữ số). Kết quả của bài chính nằm ở `results/ketqua_15_so_sanh_knn_mlp.txt`.
