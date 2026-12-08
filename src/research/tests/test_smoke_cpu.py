import torch
import torch.nn as nn

from src.research.models.physio_fm import PhysioFM


def test_physiofm_forward_and_backward_cpu():
    """Verify PhysioFM forward shapes and gradient flow on CPU without weight downloads."""
    batch_size = 1
    seq_len = 8
    embed_dim = 64

    model = PhysioFM(
        embed_dim=embed_dim,
        seq_len=seq_len,
        stds_fusion_mode="concat",
        pretrained=False,
    )
    model.train()

    dummy_rgb = torch.randn(batch_size, seq_len, 3, 256, 256)
    outputs = model(dummy_rgb, thm_video=None)

    assert outputs["hr"].shape == (batch_size, 1)
    assert outputs["rr"].shape == (batch_size, 1)
    assert outputs["waveform"].shape == (batch_size, seq_len)
    assert outputs["latent"].shape == (batch_size, embed_dim)

    loss = nn.MSELoss()(outputs["hr"], torch.zeros(batch_size, 1))
    loss.backward()

    assert any(p.grad is not None for p in model.rgb_spatial.parameters())
    assert any(p.grad is not None for p in model.rgb_stds.parameters())
    assert any(p.grad is not None for p in model.rgb_temporal.parameters())
    assert any(p.grad is not None for p in model.hr_head.parameters())
