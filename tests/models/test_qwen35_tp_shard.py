"""CPU unit tests for Qwen3.5/3.6 TP=2 weight sharding (no GPU)."""

from __future__ import annotations

import torch

from freetoken.models.loader import shard_gdn_qkv_conv, shard_tensor

_KEY, _VAL = 2048, 4096  # Qwen3.6-35B-A3B linear attn


def test_qkv_and_o_proj_tp2_shapes():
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


def test_gdn_qkv_not_naive_chunk():
    # Mark q=1, k=2, v=3 in each half so a naive mid-cut is distinguishable.
    t = torch.zeros(8192, 4)
    t[:2048] = 1
    t[2048:4096] = 2
    t[4096:] = 3
    r0 = shard_tensor(
        "model.layers.1.linear_attn.in_proj_qkv.weight",
        t, rank=0, world_size=2, num_kv_heads=2,
        gdn_key_dim=_KEY, gdn_value_dim=_VAL,
    )
    r1 = shard_tensor(
        "model.layers.1.linear_attn.in_proj_qkv.weight",
        t, rank=1, world_size=2, num_kv_heads=2,
        gdn_key_dim=_KEY, gdn_value_dim=_VAL,
    )
    naive0 = t[:4096]
    assert r0.shape == (4096, 4) and r1.shape == (4096, 4)
    assert not torch.equal(r0, naive0)
    # local layout is still [q|k|v] = [1024|1024|2048]
    assert torch.unique(r0[:1024]).tolist() == [1]
    assert torch.unique(r0[1024:2048]).tolist() == [2]
    assert torch.unique(r0[2048:]).tolist() == [3]
    assert torch.unique(r1[:1024]).tolist() == [1]
    assert torch.unique(r1[1024:2048]).tolist() == [2]
    assert torch.unique(r1[2048:]).tolist() == [3]


def test_gdn_conv_and_moe_tp2_shapes():
    conv = torch.arange(8192 * 4, dtype=torch.float32).reshape(8192, 1, 4)
    r0_c = shard_tensor(
        "model.layers.1.linear_attn.conv1d.weight",
        conv, rank=0, world_size=2, num_kv_heads=2,
        gdn_key_dim=_KEY, gdn_value_dim=_VAL,
    )
    r1_a = shard_tensor("model.layers.1.linear_attn.A_log", torch.zeros(32), rank=1, world_size=2, num_kv_heads=2)
    r0_d = shard_tensor(
        "model.layers.1.mlp.shared_expert.down_proj.weight",
        torch.zeros(2048, 512), rank=0, world_size=2, num_kv_heads=2,
    )
    assert r0_c.shape == (4096, 1, 4)
    assert r1_a.shape == (16,)
    assert r0_d.shape == (2048, 256)
    # scale path
    scale = torch.zeros(8192 // 128, 2048 // 128)
    s0 = shard_gdn_qkv_conv(scale, rank=0, world_size=2, key_dim=_KEY, value_dim=_VAL, scale=True)
    assert s0.shape == (32, 16)
