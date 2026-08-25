"""CPU unit tests for Qwen3.5/3.6 TP=2 weight sharding (no GPU)."""

from __future__ import annotations

import torch

from freetoken.models.loader import shard_tensor


def test_qkv_and_o_proj_tp2_shapes():
    # Qwen3.6-35B-A3B: 16 q heads, 2 kv heads, head_dim 256, hidden 2048
    q = torch.zeros(16 * 256 * 2, 2048)
    k = torch.zeros(2 * 256, 2048)
    o = torch.zeros(2048, 16 * 256)
    o_scale = torch.zeros(2048 // 128, 4096 // 128)
    r0_q = shard_tensor("model.layers.0.self_attn.q_proj.weight", q, rank=0, world_size=2, num_kv_heads=2)
    r1_k = shard_tensor("model.layers.0.self_attn.k_proj.weight", k, rank=1, world_size=2, num_kv_heads=2)
    r0_o = shard_tensor("model.layers.0.self_attn.o_proj.weight", o, rank=0, world_size=2, num_kv_heads=2)
    r1_os = shard_tensor(
        "model.layers.0.self_attn.o_proj.weight_scale_inv", o_scale, rank=1, world_size=2, num_kv_heads=2
    )
    assert r0_q.shape == (4096, 2048)
    assert r1_k.shape == (256, 2048)
    assert r0_o.shape == (2048, 2048)
    assert r1_os.shape == (16, 16)


def test_gdn_and_moe_tp2_shapes():
    conv = torch.zeros(8192, 1, 4)
    a_log = torch.zeros(32)
    down = torch.zeros(2048, 512)
    r0_c = shard_tensor("model.layers.1.linear_attn.conv1d.weight", conv, rank=0, world_size=2, num_kv_heads=2)
    r1_a = shard_tensor("model.layers.1.linear_attn.A_log", a_log, rank=1, world_size=2, num_kv_heads=2)
    r0_d = shard_tensor(
        "model.layers.1.mlp.shared_expert.down_proj.weight", down, rank=0, world_size=2, num_kv_heads=2
    )
    assert r0_c.shape == (4096, 1, 4)
    assert r1_a.shape == (16,)
    assert r0_d.shape == (2048, 256)
