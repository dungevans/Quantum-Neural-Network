"""
Variational Quantum Circuit (VQC) cho mô hình QGRU
====================================================
Triển khai bằng PennyLane:
  1. Khởi tạo: |psi_0> = |0>^{⊗n},  n = 5 qubit
  2. Data Encoding E(x): Angle Encoding bằng cổng RX(x_i)
  3. Ansatz U(theta): Basic Entangler Layer (RX + CNOT vòng), lặp l = 2 lần
  4. Measurement: expectation value <phi(x)| U(theta)^dagger M U(theta) |phi(x)>
     với M = PauliZ trên từng qubit -> đưa vào FC_out
Document : "https://ieeexplore.ieee.org/document/10734792"
"""

import pennylane as qml
import torch
import torch.nn as nn


N_QUBITS = 5     
N_LAYERS = 2     

dev = qml.device("default.qubit", wires=N_QUBITS)

def data_encoding(x):
    """x: tensor 1D độ dài N_QUBITS (mỗi phần tử là một đặc trưng x_i)"""
    for i in range(N_QUBITS):
        qml.RX(x[i], wires=i)

def ansatz(theta):
    """theta: tensor shape (N_LAYERS, N_QUBITS)"""
    qml.BasicEntanglerLayers(weights=theta, wires=range(N_QUBITS), rotation=qml.RX)



@qml.qnode(dev, interface="torch", diff_method="backprop")
def vqc_circuit(x, theta):
    data_encoding(x)      
    ansatz(theta)          
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]



class VQCLayer(nn.Module):
    def __init__(self, n_qubits: int = N_QUBITS, n_layers: int = N_LAYERS):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.theta = nn.Parameter(0.01 * torch.randn(n_layers, n_qubits))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: tensor shape (batch_size, n_qubits) - đặc trưng cổ điển đầu vào
        return: tensor shape (batch_size, n_qubits) - expectation values
        """
        batch_outputs = [
            torch.stack(vqc_circuit(x_i, self.theta)) for x_i in x
        ]
        out = torch.stack(batch_outputs)
 
        return out.to(dtype=x.dtype)



if __name__ == "__main__":
    vqc = VQCLayer()

    x_sample = torch.rand(N_QUBITS)
    theta_sample = vqc.theta
    print(qml.draw(vqc_circuit)(x_sample, theta_sample))

    batch_x = torch.rand(4, N_QUBITS)  
    out = vqc(batch_x)
    print("\nOutput shape:", out.shape) 
    print(out)