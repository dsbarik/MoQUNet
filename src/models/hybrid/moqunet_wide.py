import pennylane as qml
import torch
import torch.nn as nn

from src.models.registry import register_model


@register_model("moqunet_wide")
class MOQUNetWide(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_qubits = cfg.model.n_qubits
        self.n_layers = cfg.model.layers
        self.img_size = cfg.data.img_size
        self.num_classes = getattr(cfg.model, "num_classes", 1)

        self.bn_spatial = self.img_size // 8

        # --- CHANGE 1: Doubled Base Channels ---
        self.bn_channels = 128  # Was 64
        self.q_input_dim = 2**self.n_qubits

        self.dev = qml.device("lightning.qubit", wires=self.n_qubits)

        # 1. Classical Encoder (Widened)
        self.enc1 = self._conv_block(4, 32)  # Was 16
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = self._conv_block(32, 64)  # Was 32
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = self._conv_block(64, 128)  # Was 64
        self.pool3 = nn.MaxPool2d(2)

        # 2. ZERO-PARAMETER QUANTUM BOTTLENECK COMPRESSION
        self.bottleneck_pre = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(self.bn_channels, self.q_input_dim),
            nn.Sigmoid(),
        )

        self.qnode = qml.QNode(
            self._circuit, self.dev, interface="torch", diff_method="adjoint"
        )
        self.q_layer = qml.qnn.TorchLayer(
            self.qnode, {"weights": (self.n_layers, self.n_qubits, 3)}
        )

        # --- CHANGE 2: Deepened Post-Quantum MLP ---
        # 3. HEAVIER POST-QUANTUM EXPANSION
        self.bottleneck_post = nn.Sequential(
            nn.Linear(self.n_qubits, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(
                0.2
            ),  # Helps prevent the MLP from overfitting the tiny quantum state
            nn.Linear(512, self.bn_channels),  # Maps back to the new 128 channel size
            nn.ReLU(inplace=True),
        )

        # 4. Classical Decoder (Widened to match Encoder)
        self.up3 = nn.ConvTranspose2d(self.bn_channels, 128, kernel_size=2, stride=2)
        # s3 skip connection brings 128, up3 brings 128 = 256 total
        self.dec3 = self._conv_block(256, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        # s2 skip connection brings 64, up2 brings 64 = 128 total
        self.dec2 = self._conv_block(128, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        # s1 skip connection brings 32, up1 brings 32 = 64 total
        self.dec1 = self._conv_block(64, 32)

        self.final = nn.Conv2d(32, self.num_classes, kernel_size=1)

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
        # --- ENCODER PATH (Runs on MPS) ---
        s1 = self.enc1(x)
        p1 = self.pool1(s1)

        s2 = self.enc2(p1)
        p2 = self.pool2(s2)

        s3 = self.enc3(p2)
        p3 = self.pool3(s3)

        q_in = self.bottleneck_pre(p3)

        # ══════════════════════════════════════════════════════════════════
        # --- THE DEVICE BRIDGE (MPS -> CPU -> MPS) ---
        # ══════════════════════════════════════════════════════════════════

        # 1. Log the current classical device (mps)
        classical_device = q_in.device

        # 2. Move the tensor to the CPU for the quantum node
        q_in_cpu = q_in.to("cpu")

        # 3. Ensure the TorchLayer's trainable weights are also on the CPU
        # (This protects against model.to('mps') moving them to the GPU)
        self.q_layer.to("cpu")

        # 4. Execute the Quantum Circuit on the CPU
        q_out_cpu = self.q_layer(q_in_cpu)

        # 5. Move the quantum output BACK to the classical GPU (mps)
        q_out = q_out_cpu.to(classical_device)

        # ══════════════════════════════════════════════════════════════════

        # --- POST-QUANTUM EXPANSION (Runs on MPS) ---
        b_out_1d = self.bottleneck_post(q_out)

        # ZERO-PARAMETER SPATIAL EXPANSION
        b_out = b_out_1d.view(-1, self.bn_channels, 1, 1).expand(
            -1, -1, self.bn_spatial, self.bn_spatial
        )

        # --- DECODER PATH (Runs on MPS) ---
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
