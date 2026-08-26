"""CPU tests for split-GPU MoE/KV budget."""

from freetoken.engine.cache_budget import resolve_split_gpu_cache


def test_split_gpu_gives_moe_and_long_kv():
    moe, pages, ov = resolve_split_gpu_cache(
        attn_free=20 * 2**30,
        moe_free=23 * 2**30,
        weights_bytes=4 * 2**30,
        memory_ratio=0.9,
        cache_per_page=20480,
        fixed_cache_size=512 * 2**20,
        per_expert_bytes=3146112,
        num_experts=256,
        total_experts=40 * 256,
        prefill_overlap=True,
        kv_reserve_tokens=32768,
        page_size=1,
        quant_format="fp8_block",
    )
    assert ov
    assert moe >= 2 * 256
    assert pages > 200_000
