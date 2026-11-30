"""Checks that manual attention and fused SDPA attention give the same output.

Run: pytest test_attention.py -q
"""
import pytest
import torch

from model import CausalSelfAttention, GPTConfig

ATOL = 1e-5
EMBED_DIM = 64
NUM_HEADS = 4
BLOCK_SIZE = 64


def build_attention(use_flash: bool) -> CausalSelfAttention:
    config = GPTConfig(
        block_size=BLOCK_SIZE, n_embd=EMBED_DIM, n_head=NUM_HEADS, dropout=0.0, use_flash=use_flash
    )
    return CausalSelfAttention(config).eval()


@pytest.mark.parametrize("seq_len", [1, 16, BLOCK_SIZE])
def test_manual_matches_fused_attention(seq_len: int) -> None:
    # Arrange
    torch.manual_seed(0)
    fused = build_attention(use_flash=True)
    manual = build_attention(use_flash=False)
    manual.load_state_dict(fused.state_dict(), strict=False)  # same weights; mask buffer stays
    x = torch.randn(2, seq_len, EMBED_DIM)

    # Act
    with torch.no_grad():
        fused_out = fused(x)
        manual_out = manual(x)

    # Assert
    assert torch.allclose(fused_out, manual_out, atol=ATOL)


def test_attention_is_causal() -> None:
    # Arrange: changing a future token must not change earlier outputs
    torch.manual_seed(0)
    attention = build_attention(use_flash=False)
    x = torch.randn(1, 8, EMBED_DIM)
    x_changed = x.clone()
    x_changed[:, -1] += 1.0

    # Act
    with torch.no_grad():
        out = attention(x)
        out_changed = attention(x_changed)

    # Assert
    assert torch.allclose(out[:, :-1], out_changed[:, :-1], atol=ATOL)
