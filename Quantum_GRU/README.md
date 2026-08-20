# Quantum GRU (QGRU)

Triển khai **Quantum GRU** — một biến thể của GRU (Gated Recurrent Unit) trong đó reset gate, update gate và candidate hidden state được tính thông qua một **Variational Quantum Circuit (VQC)** thay vì phép nhân ma trận cổ điển.

Dựa trên bài báo: [https://ieeexplore.ieee.org/document/10734792](https://ieeexplore.ieee.org/document/10734792)

## Cấu trúc project

```
.
├── vqc_cell.py       # Mạch lượng tử biến phân (VQC) dùng PennyLane
├── Quantum_gru.py    # QGRUCell + QGRU (kiến trúc GRU dùng VQC cho các gate)
├── train.py          # Dataset, vòng lặp train/eval, early stopping
└── README.md
```

## Kiến trúc

### 1. VQC Layer (`vqc_cell.py`)

Mỗi mạch lượng tử gồm 3 bước:

| Bước | Mô tả |
|---|---|
| **State init** | \|ψ₀⟩ = \|0⟩<sup>⊗n</sup>, n = 5 qubit |
| **Data Encoding E(x)** | Angle Encoding bằng cổng `RX(x_i)` cho từng đặc trưng đầu vào |
| **Ansatz U(θ)** | `BasicEntanglerLayers` (RX + CNOT vòng), lặp `l = 2` lớp |
| **Measurement** | Kỳ vọng `⟨PauliZ⟩` trên từng qubit → vector đặc trưng đầu ra |

`VQCLayer` là một `nn.Module` với tham số học được `theta` (shape `(n_layers, n_qubits)`), nhận input `(batch, n_qubits)` và trả về output cùng shape.

### 2. QGRU Cell (`Quantum_gru.py`)

Thay vì `r_t = σ(W_r · [h_{t-1}, x_t])` như GRU cổ điển, mỗi cổng đi qua một VQC riêng:

```
concat = [h_{t-1}, x_t]

r_t     = σ( fc_out_r( VQC_r( fc_in_r(concat) ) ) )
z_t     = σ( fc_out_z( VQC_z( fc_in_z(concat) ) ) )
h̃_t     = tanh( fc_out_h( VQC_h( fc_in_h([r_t * h_{t-1}, x_t]) ) ) )

h_t     = (1 - z_t) * h̃_t + z_t * h_{t-1}
```

- `fc_in_*`: nén `[h_{t-1}, x_t]` từ `hidden_dim + input_dim` chiều xuống `n_qubits` chiều (để đưa vào Angle Encoding).
- `fc_out_*`: giải nén output của VQC (`n_qubits` chiều) về lại `hidden_dim` chiều.
- **3 VQC độc lập**, mỗi cái có `theta` riêng — không share trọng số giữa các gate.

`QGRU` là wrapper chạy `QGRUCell` qua chuỗi `T` bước thời gian, cộng thêm lớp `fc_y` để map hidden state sang `output_dim`.

## Cài đặt

```bash
pip install torch pennylane scikit-learn pandas
```

## Sử dụng

### Khởi tạo model

```python
from Quantum_gru import QGRU

model = QGRU(
    input_dim=4,      # số feature đầu vào mỗi timestep
    hidden_dim=32,     # kích thước hidden state
    output_dim=1,      # số giá trị dự báo (PRED_LEN)
    n_qubits=5,        # số qubit (theo bài báo)
    n_layers=2,        # số lớp BasicEntanglerLayers
)
```

### Forward

```python
X = torch.rand(batch_size, seq_len, input_dim)
y, h_last = model(X)
# y shape:      (batch_size, seq_len, output_dim)
# h_last shape: (batch_size, hidden_dim)
```

### Chuẩn bị dữ liệu chuỗi thời gian

`TimeSeriesDataset` cắt dữ liệu thành các cửa sổ trượt `(seq_x, seq_y)`:

```python
train_dataset = TimeSeriesDataset(train_data_scaled, SEQ_LEN, PRED_LEN)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
```

- `seq_x`: `SEQ_LEN` bước thời gian gần nhất, đầy đủ các feature.
- `seq_y`: `PRED_LEN` bước tiếp theo, chỉ lấy **cột cuối** (cột target).

### Train

```python
model, history = train_model(
    model, train_loader, val_loader, criterion, optimizer,
    device=device, num_epochs=50, patience=10,
)

test_loss = evaluate(model, test_loader, criterion, device)
```

`train_model` có sẵn early stopping (theo `val_loss`) và tự lưu/khôi phục checkpoint tốt nhất (`best_qgru.pt`).

## Lưu ý quan trọng

- **Dtype**: `VQCLayer` (PennyLane `default.qubit`) trả về `float64` mặc định — đã được ép về `float32` trong `vqc_cell.py` để tương thích với các lớp `nn.Linear` phía sau. Nếu bạn thay đổi device/dtype, kiểm tra lại điểm này.
- **Trainability**: `theta` trong `VQCLayer` **bắt buộc** phải được bọc bằng `nn.Parameter` — nếu không, optimizer sẽ không cập nhật được trọng số của mạch lượng tử (bug đã từng gặp và đã fix).
- **Tốc độ**: mỗi timestep gọi **3 mạch lượng tử** (reset, update, candidate), và `VQCLayer` chạy tuần tự từng sample trong batch (`for x_i in x`) vì PennyLane `default.qubit` không hỗ trợ vector hóa toàn batch. Với `batch_size` và `seq_len` lớn, thời gian train sẽ chậm hơn đáng kể so với GRU cổ điển — nên thử chạy 1 epoch nhỏ để ước lượng thời gian trước khi train full.
- **Biên độ input vào Angle Encoding**: `RX(x_i)` có tính tuần hoàn theo `2π`, nên nếu `fc_in_*` xuất ra giá trị quá lớn, mạch có thể "quấn vòng" và học không ổn định. Cân nhắc chuẩn hóa/`tanh` giá trị trước khi đưa vào VQC nếu thấy loss dao động mạnh khi train.
- **Target normalization**: `StandardScaler` được fit trên `train_data` (toàn bộ feature). Vì `seq_y` chỉ lấy cột cuối, khi muốn xem giá trị dự báo thực tế cần `inverse_transform` đúng cột target (hoặc dùng scaler riêng chỉ cho cột target để tránh sai lệch khi ghép ngược).

## Tham khảo

- Bài báo gốc: [IEEE Xplore — 10734792](https://ieeexplore.ieee.org/document/10734792)
- [PennyLane Documentation](https://docs.pennylane.ai/)
