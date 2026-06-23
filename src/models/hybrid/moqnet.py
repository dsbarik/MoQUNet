import pennylane as qml
import torch
import torch.nn as nn

from src.models.registry import register_model


@register_model("moqunet")
class MOQUNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_qubits = cfg.model.n_qubits
        self.n_layers = cfg.model.layers
        self.img_size = cfg.data.img_size

        self.bn_spatial = self.img_size // 8
        self.bn_channels = 64
        self.q_input_dim = 2**self.n_qubits

        self.dev = qml.device("lightning.qubit", wires=self.n_qubits)

        # 1. Classical Encoder
        self.enc1 = self._conv_block(1, 16)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = self._conv_block(16, 32)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = self._conv_block(32, 64)
        self.pool3 = nn.MaxPool2d(2)

        # 2. ZERO-PARAMETER QUANTUM BOTTLENECK COMPRESSION
        self.bottleneck_pre = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # Averages 32x32 spatial features into 1x1
            nn.Flatten(),  # Flattens (Batch, 64, 1, 1) -> (Batch, 64)
            nn.Linear(self.bn_channels, self.q_input_dim),
            nn.Sigmoid(),  # Bounds data to [0, 1] for the QPU
        )

        self.qnode = qml.QNode(
            self._circuit, self.dev, interface="torch", diff_method="adjoint"
        )
        self.q_layer = qml.qnn.TorchLayer(
            self.qnode, {"weights": (self.n_layers, self.n_qubits, 3)}
        )

        # 3. LIGHTWEIGHT POST-QUANTUM EXPANSION
        self.bottleneck_post = nn.Sequential(
            nn.Linear(
                self.n_qubits, self.bn_channels
            ),  # Only maps 6 to 64! (448 parameters)
            nn.ReLU(),
        )

        # 4. Classical Decoder
        self.up3 = nn.ConvTranspose2d(self.bn_channels, 64, kernel_size=2, stride=2)
        self.dec3 = self._conv_block(128, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec2 = self._conv_block(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.dec1 = self._conv_block(32, 16)

        self.final = nn.Conv2d(16, 1, kernel_size=1)

    def _conv_block(self, in_ch, out_ch):
        """
        Uses Depthwise Separable Convolutions to reduce classical parameters by ~80%.
        Perfect for creating 'Edge-Ready' Quantum Hybrid models.
        """
        return nn.Sequential(
            # First Layer: Depthwise (groups=in_ch) + Pointwise (1x1)
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch),
            nn.Conv2d(in_ch, out_ch, kernel_size=1),
            nn.GroupNorm(1, out_ch),
            nn.ReLU(inplace=True),
            # Second Layer: Depthwise (groups=out_ch) + Pointwise (1x1)
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, groups=out_ch),
            nn.Conv2d(out_ch, out_ch, kernel_size=1),
            nn.GroupNorm(1, out_ch),
            nn.ReLU(inplace=True),
        )

    def _circuit(self, inputs, weights):
        inputs = inputs + 1e-4
        qml.AmplitudeEmbedding(
            features=inputs, wires=range(self.n_qubits), normalize=True, pad_with=0.0
        )
        qml.StronglyEntanglingLayers(weights=weights, wires=range(self.n_qubits))
        return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

    def forward(self, x):
        # --- ENCODER PATH ---
        s1 = self.enc1(x)
        p1 = self.pool1(s1)

        s2 = self.enc2(p1)
        p2 = self.pool2(s2)

        s3 = self.enc3(p2)
        p3 = self.pool3(s3)

        # --- QUANTUM BOTTLENECK ---
        q_in = self.bottleneck_pre(p3)
        q_out = self.q_layer(q_in)

        # Outputs a shape of (Batch, 64)
        b_out_1d = self.bottleneck_post(q_out)

        # ZERO-PARAMETER SPATIAL EXPANSION
        # We reshape the 1D vector to 2D and copy it across the 32x32 spatial grid.
        # The QPU provides the "Global Context", and the Skip Connections (s3)
        # provide the high-resolution "Spatial Details" for the decoder.
        b_out = b_out_1d.view(-1, self.bn_channels, 1, 1).expand(
            -1, -1, self.bn_spatial, self.bn_spatial
        )

        # --- DECODER PATH ---
        d3 = self.up3(b_out)
        d3 = torch.cat([d3, s3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, s2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, s1], dim=1)
        d1 = self.dec1(d1)

        return self.final(d1)
