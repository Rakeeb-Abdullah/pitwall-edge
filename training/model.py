import torch
from torch import nn


class TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, dilation=1, dropout=0.1):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv1d(
                in_channels=in_ch,
                out_channels=out_ch,
                kernel_size=kernel_size,
                dilation=dilation,
                padding=dilation,
            ),
            nn.BatchNorm1d(num_features=out_ch),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(
                in_channels=out_ch,
                out_channels=out_ch,
                kernel_size=kernel_size,
                dilation=dilation,
                padding=dilation,
            ),
            nn.BatchNorm1d(out_ch),
        )
        self.skip = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Conv1d(
                in_channels=in_ch,
                out_channels=out_ch,
                kernel_size=1,
            )
        )

        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.main(x) + self.skip(x))


class TCNAutoencoder(nn.Module):
    def __init__(self, in_features=6, window_size=30, latent_dim=16):
        super().__init__()
        self.latent_dim = latent_dim
        self.TCNEncoder = nn.Sequential(
            TCNBlock(in_features, 32, dilation=1),
            TCNBlock(32, 32, dilation=2),
            TCNBlock(32, latent_dim, dilation=4),
        )

        self.Bottleneck = nn.Sequential(
            nn.AvgPool1d(6), nn.Flatten(), nn.Linear(80, 16)
        )

        self.Decoder = nn.Sequential(
            nn.Linear(16, 80),
            nn.GELU(),
        )

        self.Upsample1 = nn.Sequential(
            nn.Upsample(scale_factor=3, mode="nearest"), TCNBlock(16, 32, dilation=2)
        )

        self.Upsample2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"), TCNBlock(32, 32, dilation=1)
        )

        self.Head = nn.Sequential(nn.Conv1d(32, in_features, kernel_size=1))

    def forward(self, x: torch.Tensor):
        B, _, _ = x.shape
        x = x.transpose(1, 2)
        x = self.TCNEncoder(x)
        x = self.Bottleneck(x)
        x = self.Decoder(x)
        x = x.view(B, 16, 5)
        x = self.Upsample1(x)
        x = self.Upsample2(x)
        return self.Head(x).transpose(1, 2)

    @staticmethod
    def compute_anomaly_score(x, x_hat, k: int = 5):
        per_channel_err = (x - x_hat).pow(2)

        window_score = per_channel_err[:, -k:, :].mean(dim=(1, 2))

        return per_channel_err, window_score


if __name__ == "__main__":
    model = TCNAutoencoder(in_features=6, window_size=30, latent_dim=16)
    dummy = torch.randn(4, 30, 6)
    recon = model(dummy)
    per_ch, score = model.compute_anomaly_score(dummy, recon)

    assert recon.shape == dummy.shape, f"Shape mismatch: {recon.shape}"
    assert score.shape == (4,), f"Score shape mismatch: {score.shape}"
    print(
        f"OK | recon: {recon.shape} | score: {score.shape} | params: {sum(p.numel() for p in model.parameters()):,}"
    )
