import math

import torch
import torch.nn as nn

from src.models.registry import register_model

# ══════════════════════════════════════════════════════════════════════════════
# ── PURE PYTORCH QUANTUM SIMULATOR ────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════


class NativeQuantumLayer(nn.Module):
    """
    Modular PyTorch linear algebra implementation of a Quantum Circuit.
    Runs entirely on GPU/MPS with native Autograd support.
    """

    def __init__(self, n_qubits, n_layers):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        self.weights = nn.Parameter(torch.empty(n_layers, n_qubits, 3))
        nn.init.uniform_(self.weights, 0, 2 * math.pi)

    def _amplitude_embedding(self, x):
        """Normalizes classical data and maps it into an N-qubit state vector."""
        x = x + 1e-4
        norms = torch.linalg.norm(x, dim=1, keepdim=True)
        psi = (x / norms).to(torch.cfloat)
        # Reshape into a Hilbert tensor product space
        return psi.view([x.shape[0]] + [2] * self.n_qubits)

    def _apply_rotations(self, psi, layer):
        """Applies Rz(omega) @ Ry(theta) @ Rz(phi) to all qubits."""
        for i in range(self.n_qubits):
            phi, theta, omega = (
                self.weights[layer, i, 0],
                self.weights[layer, i, 1],
                self.weights[layer, i, 2],
            )

            phase_m_plus = torch.exp(-1j * (omega + phi) / 2)
            phase_m_minus = torch.exp(-1j * (omega - phi) / 2)
            phase_p_minus = torch.exp(1j * (omega - phi) / 2)
            phase_p_plus = torch.exp(1j * (omega + phi) / 2)

            ct, st = torch.cos(theta / 2), torch.sin(theta / 2)

            # Construct the 2x2 Unitary Matrix
            U = torch.stack([
                torch.stack([phase_m_plus * ct, -phase_m_minus * st]),
                torch.stack([phase_p_minus * st, phase_p_plus * ct]),
            ])

            # Apply U via tensor contraction
            psi = psi.movedim(i + 1, -1)
            psi = torch.matmul(U, psi.unsqueeze(-1)).squeeze(-1)
            psi = psi.movedim(-1, i + 1)
        return psi

    def _apply_cnot_ring(self, psi, layer):
        """Applies circular entanglement across qubits."""
        r = (layer % (self.n_qubits - 1)) + 1
        for i in range(self.n_qubits):
            control = i
            target = (i + r) % self.n_qubits

            # Move control & target to the end
            psi = psi.movedim((control + 1, target + 1), (-2, -1))

            p0 = psi[..., 0, :]  # Control |0> (Unchanged)
            p1 = psi[..., 1, :].flip(dims=[-1])  # Control |1> (Target Flipped)

            psi = torch.stack([p0, p1], dim=-2)
            psi = psi.movedim((-2, -1), (control + 1, target + 1))
        return psi

    def _measure_pauli_z(self, psi):
        """Calculates the Pauli-Z expectation value for each qubit."""
        probs = psi.real**2 + psi.imag**2
        exp_vals = []
        for i in range(self.n_qubits):
            sum_dims = [d for d in range(1, self.n_qubits + 1) if d != i + 1]
            p_i = probs.sum(dim=sum_dims)
            z_exp = p_i[:, 0] - p_i[:, 1]
            exp_vals.append(z_exp)

        return torch.stack(exp_vals, dim=1)

    def forward(self, x):
        """Clean, step-by-step execution of the quantum circuit."""
        psi = self._amplitude_embedding(x)

        for layer in range(self.n_layers):
            psi = self._apply_rotations(psi, layer)
            psi = self._apply_cnot_ring(psi, layer)

        return self._measure_pauli_z(psi)


# ══════════════════════════════════════════════════════════════════════════════
# ── MODULAR HYBRID ARCHITECTURE ───────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════


@register_model("moqunet_pure")
class MOQUNetPure(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_qubits = cfg.model.n_qubits
        self.n_layers = cfg.model.layers
        self.img_size = cfg.data.img_size

        self.variant = getattr(cfg.model, "variant", "base").lower()

        c1 = 32 if self.variant in ["wide", "both"] else 16
        c2, c3 = c1 * 2, c1 * 4

        self.bn_spatial = self.img_size // 8
        self.bn_channels = c3
        self.q_input_dim = 2**self.n_qubits

        # --- Sub-Modules ---
        self._init_encoder(c1, c2, c3)
        self._init_quantum_bottleneck()
        self._init_decoder(c1, c2, c3)

    # ─── INITIALIZATION HELPERS ───────────────────────────────────────────────

    def _init_encoder(self, c1, c2, c3):
        self.enc1 = self._conv_block(4, c1)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = self._conv_block(c1, c2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = self._conv_block(c2, c3)
        self.pool3 = nn.MaxPool2d(2)

    def _init_quantum_bottleneck(self):
        self.bottleneck_pre = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(self.bn_channels, self.q_input_dim),
            nn.Sigmoid(),
        )

        # Uses the fast, pure PyTorch linear algebra simulator!
        self.q_layer = NativeQuantumLayer(self.n_qubits, self.n_layers)

        if self.variant in ["deep", "both"]:
            self.bottleneck_post = nn.Sequential(
                nn.Linear(self.n_qubits, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(512, self.bn_channels),
                nn.ReLU(inplace=True),
            )
        else:
            self.bottleneck_post = nn.Sequential(
                nn.Linear(self.n_qubits, self.bn_channels),
                nn.ReLU(inplace=True),
            )

    def _init_decoder(self, c1, c2, c3):
        self.up3 = nn.ConvTranspose2d(self.bn_channels, c3, kernel_size=2, stride=2)
        self.dec3 = self._conv_block(c3 * 2, c3)

        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = self._conv_block(c2 * 2, c2)

        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = self._conv_block(c1 * 2, c1)

        self.final = nn.Conv2d(c1, 1, kernel_size=1)

    def _conv_block(self, in_ch, out_ch):
        """Depthwise Separable Convolution Block."""
        return nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch),
            nn.Conv2d(in_ch, out_ch, kernel_size=1),
            nn.GroupNorm(1, out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, groups=out_ch),
            nn.Conv2d(out_ch, out_ch, kernel_size=1),
            nn.GroupNorm(1, out_ch),
            nn.ReLU(inplace=True),
        )

    # ─── FORWARD PASS HELPERS ─────────────────────────────────────────────────

    def _forward_encoder(self, x):
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool1(s1))
        s3 = self.enc3(self.pool2(s2))
        p3 = self.pool3(s3)
        return p3, (s1, s2, s3)

    def _forward_bottleneck(self, p3):
        q_in = self.bottleneck_pre(p3)

        # ══════════════════════════════════════════════════════════════════
        # --- MPS TO CPU BRIDGE FOR COMPLEX NUMBER AUTOGRAD ---
        classical_device = q_in.device

        # 1. Move data to CPU where complex backprop is fully supported
        q_in_cpu = q_in.to("cpu")

        # 2. Ensure the quantum weights are also on the CPU
        self.q_layer.to("cpu")

        # 3. Execute complex quantum linear algebra
        q_out_cpu = self.q_layer(q_in_cpu)

        # 4. Move the real-valued results back to the M3 GPU (mps)
        q_out = q_out_cpu.to(classical_device)
        # ══════════════════════════════════════════════════════════════════

        b_out_1d = self.bottleneck_post(q_out)

        # Zero-Parameter Spatial Expansion
        return b_out_1d.view(-1, self.bn_channels, 1, 1).expand(
            -1, -1, self.bn_spatial, self.bn_spatial
        )

    def _forward_decoder(self, b_out, skips):
        s1, s2, s3 = skips

        d3 = self.dec3(torch.cat([self.up3(b_out), s3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), s2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), s1], dim=1))

        return self.final(d1)

    # ─── THE MASTER FORWARD PASS ──────────────────────────────────────────────

    def forward(self, x):
        """
        An ultra-clean, highly readable forward pass mapping exactly
        to the conceptual U-Net architecture diagram.
        """
        p3, skips = self._forward_encoder(x)
        b_out = self._forward_bottleneck(p3)
        return self._forward_decoder(b_out, skips)
