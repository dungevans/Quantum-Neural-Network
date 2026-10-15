import torch
import torch.nn as nn
from vqc_cell import VQCLayer


class QGRUCell(nn.Module):
    """
    Một bước GRU trong đó reset gate (r_t), update gate (z_t)
    và candidate hidden state (h_tilde) được tính qua VQC thay vì
    một phép nhân ma trận cổ điển W_r / W_z / W_h.

    Luồng của mỗi cổng:
        concat -> fc_in (nén về n_qubits) -> VQCLayer (mạch lượng tử)
                -> fc_out (giải nén về hidden_dim) -> Sigmoid/Tanh
    """

    def __init__(self, input_dim: int, hidden_dim: int,
                 n_qubits: int, n_layers: int = 2):
        super().__init__()
        self.hidden_dim = hidden_dim
        concat_dim = input_dim + hidden_dim

        self.fc_in_r = nn.Linear(concat_dim, n_qubits)
        self.vqc_r = VQCLayer(n_qubits, n_layers)
        self.fc_out_r = nn.Linear(n_qubits, hidden_dim)

        self.fc_in_z = nn.Linear(concat_dim, n_qubits)
        self.vqc_z = VQCLayer(n_qubits, n_layers)
        self.fc_out_z = nn.Linear(n_qubits, hidden_dim)

  
        self.fc_in_h = nn.Linear(concat_dim, n_qubits)
        self.vqc_h = VQCLayer(n_qubits, n_layers)
        self.fc_out_h = nn.Linear(n_qubits, hidden_dim)

        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        concat = torch.cat([h_prev, x_t], dim=1)

        
        r_pre = self.fc_in_r(concat)
        r_q = self.vqc_r(r_pre)
        r_t = self.sigmoid(self.fc_out_r(r_q))

     
        z_pre = self.fc_in_z(concat)
        z_q = self.vqc_z(z_pre)
        z_t = self.sigmoid(self.fc_out_z(z_q))

  
        concat_reset = torch.cat([r_t * h_prev, x_t], dim=1)
        h_pre = self.fc_in_h(concat_reset)
        h_q = self.vqc_h(h_pre)
        h_tilde = self.tanh(self.fc_out_h(h_q))

        h_t = (1 - z_t) * h_tilde + z_t * h_prev
        return h_t


class QGRU(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 n_qubits: int, n_layers: int = 2):
        super().__init__()
        self.n_layers = n_layers
        self.n_qubits = n_qubits
        self.hidden_dim = hidden_dim  
        self.cell = QGRUCell(input_dim, hidden_dim, n_qubits, n_layers)
        self.fc_y = nn.Linear(hidden_dim, output_dim)

    def forward(self, X: torch.Tensor) -> tuple:
        """
        X shape: (N, T, D)  hoặc (T, D) nếu chỉ có 1 sample
        y shape: (N, T, output_dim)
        h_last shape: (N, H)
        """
        X = torch.as_tensor(X, dtype=torch.float32)
        was_2d = X.ndim == 2
        if was_2d:
            X = X.unsqueeze(0)

        N, T, D = X.shape
        h_t = torch.zeros(N, self.hidden_dim, device=X.device)

        y_list = []
        for t in range(T):
            x_t = X[:, t, :]
            h_t = self.cell(x_t, h_t)
            y_t = self.fc_y(h_t)
            y_list.append(y_t)

        y = torch.stack(y_list, dim=1)
        h_last = h_t

        if was_2d:
            y = y[0]
            h_last = h_last[0]

        return y, h_last


if __name__ == "__main__":
    # Ví dụ nhanh: input_dim=4, hidden_dim=3, output_dim=2, n_qubits=5 (theo bài báo)
    model = QGRU(input_dim=4, hidden_dim=3, output_dim=2, n_qubits=5, n_layers=2)

    X = torch.rand(2, 6, 4)  # batch=2, T=6, D=4
    y, h_last = model(X)

    print("y shape:", y.shape)        # (2, 6, 2)
    print("h_last shape:", h_last.shape)  # (2, 3)