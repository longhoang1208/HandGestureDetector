

<h1 align="center">
    Hand Gesture Detector
</h1>

<p align="center">
    <i>Nền tảng hỗ trợ giao tiếp thông qua ký hiệu tay</i>
</p>

---

## Tổng quan sản phẩm
Đây là mã nguồn cho một phần mềm nhận diện cử chỉ tay thông qua webcam máy tính, bằng cách sử dụng một mô hình BiLSTM để nhận diện cử chỉ và trả về các câu/từ trong bộ nhãn (labels).

Người dùng có thể tự thu thập dữ liệu và huấn luyện mô hình
để nhận diện các ký hiệu riêng tùy theo nhu cầu sử dụng.

Hiện tại, sản phẩm có 2 chế độ là nhận diện ký hiệu đơn lẻ và nhận diện chuỗi ký hiệu (ghép các từ thành câu).

Output khi nhận diện ký hiệu bao gồm chữ hiển thị trên màn hình giao diện phần mềm và âm thanh phát ra loa.

## Ứng dụng
Sản phẩm hướng đến các tình huống sử dụng cụ thể, quy mô nhỏ như trường học, bệnh viện, các điểm dịch vụ công, ...

Mô hình deep learning có thể được huấn luyện riêng cho từng đối tượng và môi trương sử dụng.

---

## Chi tiết sản phẩm

### 4 module chính
- Thu thập dữ liệu của các ký hiệu muốn dùng để nhận diện.
- Huấn luyện mô hình để nhận diện các ký hiệu.
- Nhận diện các ký hiệu riêng lẻ.
- Nhận diện các chuỗi ký hiệu, ghép các từ thành câu.

### Thu thập dữ liệu
- Người dùng đặt tên cho file ghi bộ nhãn.
- Nhập các câu muốn nhận diện
- Sau khi gán nhãn cho các ký hiệu xong, cửa sổ camera sẽ hiện ra. Người dùng nhấn start sau đó thực hiện ký hiệu trước camera để thu thập dữ liệu huấn luyện.

### Huấn luyện mô hình
- Người dùng đặt tên model.
- Chọn bộ nhãn đã ghi để huấn luyện mô hình.
- Quá trình huấn luyện mô hình sẽ tự động chạy, sau khi kết thúc sẽ hiện biểu đồ đánh giá quá trình huấn luyện và confusion matrix.

### Nhận diện ký hiệu
- Cửa sổ camera sẽ hiện ra, người dùng thực hiện cử chỉ trước camera và model sẽ dự đoán câu/từ.
- Nhấn nút read aloud để bật/tắt chế độ đọc thành tiếng.
- Nhấn nút stop để tạm dừng chương trình, đổi model và bộ nhãn.

---

## Nguyên lý hoạt động
### Xử lý dữ liệu
- Dùng MediaPipe để trích xuất tọa độ của các landmark.
- Lấy các tọa độ đã thu được cùng trừ cho một điểm gốc *(tương ứng với vị trí của cổ tay đối với hand landmarks và vị trí mũi đối với pose landmarks)*.
- Chia các giá trị vừa tính được cho giá trị tuyệt đối lớn nhất.
- Mỗi khung hình đều sẽ bao gồm các dữ liệu trên, ghép các dữ liệu đã xử lý của các khung hình theo thứ tự thời gian để cho ra chuỗi dữ liệu.

### Huấn luyện mô hình
**Kiến trúc mô hình:**
- **BiLSTM**: Mô hình sẽ học chuỗi dữ liệu từ dataset theo cả chiều thuận *(quá khứ -> tương lai)* và chiều nghịch *(tương lai -> quá khứ)*.
- **LSTM**: Layer lstm dùng để học các thông tin đặc trưng cuối cùng trước khi qua các fully-connected layer.
- **BatchNormalization**: Ổn định các output của layer trước để tăng hiệu quả huấn luyện.
- **Dropout**: Bỏ đi ngẫu nhiên (30%) các output của layer trước để tránh model học thuộc dư liệu (overfit).
- **Dense** *(fully-connected layer)*: Phân loại các nhãn (các câu) thành dạng xác xuất để dự đoán câu.

---

## Cấu trúc dự án
```text
d:/Project/
│
├── labels/                 ← các bộ nhãn được chuẩn bị sẵn
│   ├── asl_labels.json     ← bộ nhãn asl
│   ├── asl_labels_vi.json  ← bộ nhãn asl - dịch sang tiếng Việt
│   └── medic_labels.json   ← bộ nhãn ký hiệu trong y tế
│
├── models/                 ← các mô hình được chuẩn bị sẵn
│   ├── asl_model.keras     ← mô hình cho bộ ký hiệu asl
│   └── medic_model.keras   ← mô hình cho bộ ký hiệu y tế
│
├── modules/
│   ├── collect_data.py     ← Thu thập dữ liệu
│   ├── train_model.py      ← Huấn luyện mô hình
│   ├── single_sign.py      ← Nhận diện ký hiệu lẻ
│   └── multi_sign.py       ← Nhận diện chuỗi ký hiệu
│
├── Users/
│   ├── default_user/
│   │   ├── data/
│   │   │   ├── processed/        ← dataset directory
│   │   │   │   ├── Xin chào/     ← class name
│   │   │   │   │   ├── 0.npy     ← processed data
│   │   │   │   │   ├── 1.npy
│   │   │   │   │   └── ...
│   │   │   │   └── ...
│   │   │   │
│   │   │   └── training_plot/    ← training plots directory
│   │   │       ├── training_plot.png     ← accuracy, loss
│   │   │       └── confusion_matrix.png  ← confusion matrix
│   │   │
│   │   ├── labels/
│   │   │   ├── asl_labels.json
│   │   │   ├── asl_labels_vi.json
│   │   │   └── medic_labels.json
│   │   │
│   │   └── models/
│   │       ├── asl_model.keras
│   │       └── medic_model.keras
│   │    
│   └── <user_1>/
│       └── ...
│
├── utils/
│   ├── _config.py
│   ├── _detector.py
│   ├── _landmark.py
│   ├── _tts_module.py
│   └── init.py
│
├── voices/
│   ├── voices en_US-lessac-medium.onnx
│   └── en_US-lessac-medium.onnx.json
│
├── main.py
│
├── requirements.txt
├── resources_rc.py
└── resources.qrc
```

## Cấu trúc lưu dữ liệu huấn luyện mô hình
```text
Users/
└── <user_name>/
    └── data/
        ├── processed/
        │   ├── Xin chào/
        │   │   ├── 0.npy
        │   │   ├── 1.npy
        │   │   ├── ...
        │   │   └── 19.npy
        │   └── ...
        │
        └── Training_plot/
            ├── plot.png
            └── confusion_matrix.png
```

---

## Yêu cầu hệ thống & cài đặt
- `python >= 3.9`

- `requirements.txt`
    ```text
    mediapipe==0.10.21
    opencv-python==4.8.1.78
    tensorflow==2.16.1
    scikit-learn==1.7.2
    numpy==1.26.4
    piper-tts
    pyside6
    ```

- Cài đặt: `pip install -r requirements.txt`

- Tải model và giọng đọc: https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/lessac/medium

- Lưu `en_US-lessac-medium.onnx` và `en_US-lessac-medium.onnx.json` trong thư mục voices.

---

## Mã nguồn

### Lệnh chạy chương trình
```bash
python main.py
```

### Biên dịch mã nguồn sang file thực thi
#### Cài đặt:
```
pip install pyinstaller
```

#### Lệnh biên dịch:
```bash
pyinstaller main.py --name HandGestureDetector --windowed --onedir --collect-all mediapipe --collect-all tensorflow --collect-all piper --add-data "voices;voices"
```

#### Setup môi trường
Lưu thư mục `labels` và `models` vào cùng thư mục với `HandGestureDetector.exe`