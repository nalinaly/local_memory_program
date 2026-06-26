# DeepSeek-V4-Pro Decode 128K ASCII Shape Map

This document is based on the local inference code in `inference/model.py` and
`inference/kernel.py` (referred to below as `model.py` and `kernel.py`).

Code references use this local checkout's line numbers. For example,
`[CODE] model.py:803` points to line 803 in
`model.py`.

Assumptions:

- Decode step: one new token, `B=1`, `S=1`.
- Existing logical KV context length: `L_cache=128K=131072`.
- Current token position: `start_pos=131072`.
- `args.max_seq_len` is assumed to be at least `131073`; allocation examples use
  `max_seq_len=1048576` because the HF config supports 1M context.
- Shapes below are logical full-model shapes unless an `MP=8 local` note is shown.
- Numeric activation values are not listed because they require the actual token id
  and model weights at runtime; `[A]` marks runtime activation tensors and their shapes.

Legend:

```text
[OP]  operator / kernel
[A]   activation tensor
[W]   model weight / parameter tensor
[KV]  KV cache tensor or KV state tensor
```

Global constants:

```text
dim D                  = 7168
layers                 = 61 main Transformer blocks
hc_mult                = 4
hc_dim                 = 4 * 7168 = 28672
mix_hc                 = (2 + 4) * 4 = 24
heads H                = 128
head_dim Dh            = 512
rope_dim Dr            = 64
nope_dim               = 448
q_lora_rank            = 1536
o_groups               = 16
o_lora_rank            = 1024
window_size            = 128
index_heads            = 64
index_head_dim         = 128
index_topk             = 1024
experts                = 384 routed + 1 shared
active routed experts  = 6
moe_inter_dim          = 3072
vocab                  = 129280
```

MP=8 local runtime notes:

```text
H_local                = 128 / 8 = 16
o_groups_local         = 16 / 8 = 2
index_heads_local      = 64 / 8 = 8
local routed experts   = 384 / 8 = 48
local vocab shard      = 129280 / 8 = 16160
```

## Top-Level Decode Flow

```text
[A] input_ids [1,1]
   |
   | [OP] ParallelEmbedding
   |   [CODE] model.py:803 calls embed; implementation model.py:96-105
   | [W] embed.weight [129280,7168]
   |     MP=8 local [16160,7168] + all_reduce
   v
[A] token_embedding [1,1,7168]
   |
   | [OP] HC expand: unsqueeze + repeat
   |   [CODE] model.py:805
   v
[A] h0 [1,1,4,7168]
   |
   | [OP] 61 x TransformerBlock(L0..L60)
   |   [CODE] model.py:806-807; Block.forward model.py:688-700
   v
[A] h61 [1,1,4,7168]
   |
   | [OP] ParallelHead.hc_head
   |   [CODE] model.py:808 calls head; implementation model.py:718-735
   | [W] hc_head_fn [4,28672]
   | [W] hc_head_scale [1], hc_head_base [4]
   v
[A] head_reduced [1,1,7168]
   |
   | [OP] RMSNorm
   |   [CODE] model.py:721 calls norm; RMSNorm.forward model.py:191-196
   | [W] norm.weight [7168]
   v
[A] normed_last [1,1,7168]
   |
   | [OP] LM head linear on last token
   |   [CODE] model.py:715-716; all_gather model.py:722-725
   | [W] lm_head.weight [129280,7168]
   |     MP=8 local [16160,7168] + all_gather
   v
[A] logits [1,129280]
```

The local `Transformer.forward` returns the main logits. The MTP block exists in
the code but is not invoked by this decode forward path.

## One Main Transformer Block Template

Every main layer `Li` has this skeleton. The attention branch differs by
`compress_ratio`.

```text
[A] block_in [1,1,4,7168]
   |
   | [OP] hc_pre_attn
   |   [CODE] call model.py:690; implementation model.py:673-681
   |   [CODE] sinkhorn helper call model.py:679; kernel wrapper kernel.py:430-438
   | [W] hc_attn_fn [24,28672]
   | [W] hc_attn_scale [3], hc_attn_base [24]
   | [A] flatten [1,1,28672]
   | [A] mixes [1,1,24]
   | [A] pre [1,1,4], post [1,1,4], comb [1,1,4,4]
   v
[A] attn_input [1,1,7168]
   |
   | [OP] RMSNorm(attn_norm)
   |   [CODE] call model.py:691; RMSNorm.forward model.py:191-196
   | [W] attn_norm.weight [7168]
   v
[A] attn_normed [1,1,7168]
   |
   | [OP] Attention ratio={128 or 4}
   |   [CODE] call model.py:692; Attention.forward model.py:484-543
   v
[A] attn_out [1,1,7168]
   |
   | [OP] hc_post_attn
   |   [CODE] call model.py:693; implementation model.py:683-686
   | [A] residual [1,1,4,7168]
   | [A] post [1,1,4], comb [1,1,4,4]
   v
[A] after_attn [1,1,4,7168]
   |
   | [OP] hc_pre_ffn
   |   [CODE] call model.py:696; implementation model.py:673-681
   |   [CODE] sinkhorn helper call model.py:679; kernel wrapper kernel.py:430-438
   | [W] hc_ffn_fn [24,28672]
   | [W] hc_ffn_scale [3], hc_ffn_base [24]
   | [A] flatten [1,1,28672]
   | [A] mixes [1,1,24]
   | [A] pre [1,1,4], post [1,1,4], comb [1,1,4,4]
   v
[A] ffn_input [1,1,7168]
   |
   | [OP] RMSNorm(ffn_norm)
   |   [CODE] call model.py:697; RMSNorm.forward model.py:191-196
   | [W] ffn_norm.weight [7168]
   v
[A] ffn_normed [1,1,7168]
   |
   | [OP] MoE
   |   [CODE] call model.py:698; MoE.forward model.py:629-644
   v
[A] moe_out [1,1,7168]
   |
   | [OP] hc_post_ffn
   |   [CODE] call model.py:699; implementation model.py:683-686
   | [A] residual [1,1,4,7168]
   | [A] post [1,1,4], comb [1,1,4,4]
   v
[A] block_out [1,1,4,7168]
```

## Attention Common Operators

This runs in every main layer before ratio-specific cache/index logic.

```text
[A] x [1,1,7168]
   |
   | [OP] q low-rank projection
   |   [CODE] model.py:496 (`self.wq_a(x)`)
   | [W] wq_a.weight [1536,7168]
   v
[A] q_lowrank [1,1,1536]
   |
   | [OP] RMSNorm(q_norm)
   |   [CODE] model.py:496; RMSNorm.forward model.py:191-196
   | [W] q_norm.weight [1536]
   v
[A] qr [1,1,1536]
   |
   | [OP] wq_b ColumnParallelLinear
   |   [CODE] model.py:497
   | [W] wq_b.weight [65536,1536]
   |     MP=8 local [8192,1536]
   v
[A] q_flat [1,1,65536]
   |
   | [OP] reshape + per-head RMS + RoPE(last 64 dims)
   |   [CODE] reshape model.py:497; per-head RMS model.py:498
   |   [CODE] RoPE call model.py:499; apply_rotary_emb model.py:232-244
   v
[A] q [1,1,128,512]
    MP=8 local [1,1,16,512]

[A] x [1,1,7168]
   |
   | [OP] current-token KV projection
   |   [CODE] model.py:502
   | [W] wkv.weight [512,7168]
   v
[A] kv_new [1,1,512]
   |
   | [OP] RMSNorm(kv_norm) + RoPE(last 64 dims)
   |   [CODE] RMSNorm call model.py:503; RMSNorm.forward model.py:191-196
   |   [CODE] RoPE call model.py:504; apply_rotary_emb model.py:232-244
   | [W] kv_norm.weight [512]
   v
[A] kv_new_rope [1,1,512]
   |
   | [OP] act_quant inplace on nope dims
   |   [CODE] call model.py:506; wrapper kernel.py:105-125
   |   [CODE] TileLang kernel kernel.py:41-102
   | [A] nope slice [1,1,448]
   | [A] scale [1,1,7] because 448 / 64 = 7
   v
[A] kv_new_quant_sim [1,1,512]
```

Sparse attention kernel operator flow, used by both ratio types:

```text
Entry:
  [CODE] Attention.forward decode call model.py:533
  [CODE] sparse_attn wrapper kernel.py:355-368
  [CODE] sparse_attn TileLang kernel kernel.py:277-352

Sparse source length:
  ratio=128 layers:
    [KV] registered kv_cache [1,8320,512]
    [A] topk_idxs            [1,1,1152] = window128 + compressed1024

  ratio=4 layers:
    [KV] registered kv_cache [1,262272,512]
    [A] topk_idxs            [1,1,1152] = window128 + selected_compressed1024

The kernel receives the registered [KV] cache, but computes only on rows gathered
by [A] topk_idxs.

[A] q [1,1,128,512]
    MP=8 local [1,1,16,512]
   |
   | [OP] select one decode token and copy heads to shared memory
   |   [CODE] kernel.py:319
   v
[A] q_shared [128,512]
    MP=8 local [16,512]

[A] topk_idxs [1,1,1152]
   |
   | [OP] split into tiles of 64 indices
   |   [CODE] block=64 kernel.py:290; num_blocks kernel.py:291
   v
[A] idxs_tile [64] x 18 tiles
    because ceil(1152 / 64) = 18
   |
   | [OP] gather KV rows for this tile
   |   [CODE] topk index load kernel.py:321-323
   |   [CODE] KV gather kernel.py:324-325
   | [KV] kv_cache [1,N,512]
   |     N=8320 for ratio=128 registered buffer
   |     N=262272 for ratio=4 registered buffer
   v
[KV] kv_shared_tile [64,512]

Per tile, repeated 18 times:

[A] q_shared [128,512] + [KV] kv_shared_tile [64,512]
   |
   | [OP] GEMM: q_shared @ kv_shared_tile^T
   |   [CODE] kernel.py:328
   v
[A] scores_tile [128,64]
    MP=8 local [16,64]
   |
   | [OP] scale by 1 / sqrt(512)
   |   [CODE] kernel.py:329-330; scale set in model.py:464
   v
[A] scaled_scores_tile [128,64]
   |
   | [OP] online softmax update
   |   [CODE] kernel.py:331-340
   | [A] scores_max [128]
   | [A] scores_sum [128]
   v
[A] exp_scores_tile [128,64]
   |
   | [OP] GEMM: exp_scores_tile @ kv_shared_tile
   |   [CODE] kernel.py:340-343
   v
[A] acc_o_updated [128,512]
    MP=8 local [16,512]

After all 18 tiles:

[A] acc_o [128,512]
   |
   | [OP] add attention-sink term to softmax denominator
   |   [CODE] kernel.py:345-348
   | [W] attn_sink [128]
   |     MP=8 local [16]
   v
[A] normalized_o_shared [128,512]
   |
   | [OP] copy shared output to global output tensor
   |   [CODE] kernel.py:349-350
   v
[A] o_heads [1,1,128,512]
    MP=8 local [1,1,16,512]
```

Attention output projection:

```text
[A] o_heads [1,1,128,512]
   |
   | [OP] inverse RoPE on last 64 dims
   |   [CODE] call model.py:534; apply_rotary_emb model.py:232-244
   v
[A] o_heads_derot [1,1,128,512]
   |
   | [OP] view by output groups
   |   [CODE] model.py:537
   v
[A] o_grouped [1,1,16,4096]
    MP=8 local [1,1,2,4096]
   |
   | [OP] grouped einsum: "bsgd,grd->bsgr"
   |   [CODE] weight view model.py:538; einsum model.py:541
   | [W] wo_a.weight logical view [16,1024,4096]
   |     MP=8 local view [2,1024,4096]
   v
[A] o_lora [1,1,16,1024]
    MP=8 local [1,1,2,1024]
   |
   | [OP] flatten
   |   [CODE] model.py:542 (`o.flatten(2)`)
   v
[A] o_lora_flat [1,1,16384]
    MP=8 local [1,1,2048]
   |
   | [OP] wo_b RowParallelLinear
   |   [CODE] model.py:542; RowParallelLinear.forward model.py:173-180
   | [W] wo_b.weight [7168,16384]
   |     MP=8 local [7168,2048] + all_reduce
   v
[A] attn_out [1,1,7168]
```

## Attention Type A: ratio=128

Used by layers `L0,L1,L3,L5,...,L59` (31 layers).

At `L_cache=128K`:

```text
compressed_blocks = floor(131073 / 128) = 1024
window_slots      = 128
attention_topk    = 128 + 1024 = 1152

[KV] effective window cache        [1,128,512]
[KV] effective compressed cache    [1,1024,512]
[KV] effective sparse source       [1,1152,512] via topk gather

If max_seq_len=1M:
[KV] registered buffer             [1,8320,512]
       = window 128 + compressed allocation 8192
```

Decode-step ratio=128 cache/index flow:

```text
[A] kv_new_quant_sim [1,1,512]
   |
   | [OP] write ring window cache at start_pos % 128 = 0
   |   [CODE] model.py:530
   v
[KV] window_cache [1,128,512]

[A] topk_window = get_window_topk_idxs(...)
   shape [1,1,128]
   indices are ring slots [1..127,0]
   [CODE] call model.py:507; implementation model.py:255-265

[A] compress_topk = get_compress_topk_idxs(ratio=128,...)
   shape [1,1,1024]
   indices offset by window_size=128
   [CODE] call model.py:513; implementation model.py:269-276

[A] topk_idxs = concat(window, compressed)
   shape [1,1,1152]
   [CODE] model.py:514-515

[OP] Compressor state update, no new compressed block at start_pos=131072
  because (start_pos + 1) % 128 = 1
  [CODE] call model.py:532; Compressor.forward model.py:316-377
  [CODE] decode state path model.py:343-360

[A] x [1,1,7168]
   |
   | [OP] x.float()
   |   [CODE] model.py:322
   v
[A] x_fp32 [1,1,7168]
   |
   | [OP] compressor.wkv Linear
   |   [CODE] model.py:322-323
   | [W] compressor.wkv.weight [512,7168]
   v
[A] comp_kv_token [1,1,512]

[A] x [1,1,7168]
   |
   | [OP] x.float()
   |   [CODE] model.py:322
   v
[A] x_fp32 [1,1,7168]
   |
   | [OP] compressor.wgate Linear
   |   [CODE] model.py:322-324
   | [W] compressor.wgate.weight [512,7168]
   v
[A] comp_score_token [1,1,512]

[KV] compressor.kv_state    [1,128,512]
[KV] compressor.score_state [1,128,512]
```

Boundary note: if the current position completed a 128-token block, the compressor
would produce `[A] kv_compressed_new [1,1,512]`, normalize/RoPE/quantize it, and
write one slot into `[KV] compressed_cache`.

## Attention Type B: ratio=4

Used by layers `L2,L4,L6,...,L60` (30 layers).

Note: `config.json` `compress_ratios` has 62 entries, one per Block including the MTP
block. The trailing `0` is index 61 = the MTP block (`layer_id = n_layers + 0 = 61`,
model.py:791), which the decode `Transformer.forward` does not run. So
`compress_ratios[60] = 4` and L60 is a genuine ratio=4 layer (not ratio=0).

At `L_cache=128K`:

```text
compressed_blocks = floor(131073 / 4) = 32768
window_slots      = 128
index_topk        = 1024 selected from 32768 compressed blocks
attention_topk    = 128 + 1024 = 1152

[KV] effective window cache             [1,128,512]
[KV] effective attention compressed     [1,32768,512]
[KV] effective sparse source            [1,1152,512] via topk gather
[KV] effective indexer compressed       [1,32768,128]

If max_seq_len=1M:
[KV] registered attention buffer        [1,262272,512]
       = window 128 + compressed allocation 262144
[KV] registered indexer buffer          [1,262144,128]
```

Indexer flow used only for ratio=4:

```text
[A] qr [1,1,1536]  (post-q_norm latent shared with main attention; model.py:496/511)
   |
   | [OP] indexer.wq_b ColumnParallelLinear
   |   [CODE] model.py:411
   | [W] indexer.wq_b.weight [8192,1536]
   |     MP=8 local [1024,1536]
   v
[A] q_idx_flat [1,1,8192]
   |
   | [OP] reshape + RoPE + Hadamard rotate + FP4 activation sim
   |   [CODE] reshape model.py:412; RoPE model.py:413
   |   [CODE] rotate model.py:414; FP4 act quant model.py:416
   v
[A] q_idx [1,1,64,128]
    MP=8 local [1,1,8,128]

[A] x [1,1,7168]
   |
   | [OP] indexer.weights_proj
   |   [CODE] model.py:418
   | [W] indexer.weights_proj.weight [64,7168]
   |     MP=8 local [8,7168]
   v
[A] index_head_weights [1,1,64]
    MP=8 local [1,1,8]

[OP] indexer compressor state update, no new compressed block at start_pos=131072
  because (start_pos + 1) % 4 = 1
  [CODE] indexer calls compressor at model.py:417
  [CODE] Compressor.forward model.py:316-377; decode state path model.py:343-360

[A] x [1,1,7168]
   |
   | [OP] x.float()
   |   [CODE] model.py:322
   v
[A] x_fp32 [1,1,7168]
   |
   | [OP] indexer.compressor.wkv Linear
   |   [CODE] model.py:322-323
   | [W] indexer.compressor.wkv.weight [256,7168]
   v
[A] idx_comp_kv_token [1,1,256]

[A] x [1,1,7168]
   |
   | [OP] x.float()
   |   [CODE] model.py:322
   v
[A] x_fp32 [1,1,7168]
   |
   | [OP] indexer.compressor.wgate Linear
   |   [CODE] model.py:322-324
   | [W] indexer.compressor.wgate.weight [256,7168]
   v
[A] idx_comp_score_token [1,1,256]

[KV] indexer.compressor.kv_state    [1,8,256]
[KV] indexer.compressor.score_state [1,8,256]
[KV] indexer.kv_cache effective     [1,32768,128]

[A] q_idx [1,1,64,128]
   |
   | [OP] index score einsum "bshd,btd->bsht"
   |   [CODE] model.py:420
   | [KV] indexer.kv_cache [1,32768,128]
   v
[A] index_score_heads             [1,1,64,32768]
   |
   | [OP] relu + weighted sum over 64 index heads
   |   [CODE] model.py:421; all_reduce model.py:422-423
   | [A] index_head_weights [1,1,64]
   v
[A] index_score [1,1,32768]
   |
   | [OP] topk(1024)
   |   [CODE] topk model.py:427; offset add model.py:431-432
   v
[A] compress_topk_idxs [1,1,1024]
```

Main ratio=4 attention compressor:

```text
[A] x [1,1,7168]
   |
   | [OP] x.float()
   |   [CODE] model.py:322
   v
[A] x_fp32 [1,1,7168]
   |
   | [OP] compressor.wkv Linear
   |   [CODE] model.py:322-323
   | [W] compressor.wkv.weight [1024,7168]
   v
[A] comp_kv_token [1,1,1024]

[A] x [1,1,7168]
   |
   | [OP] x.float()
   |   [CODE] model.py:322
   v
[A] x_fp32 [1,1,7168]
   |
   | [OP] compressor.wgate Linear
   |   [CODE] model.py:322-324
   | [W] compressor.wgate.weight [1024,7168]
   v
[A] comp_score_token [1,1,1024]

[KV] compressor.kv_state    [1,8,1024]
[KV] compressor.score_state [1,8,1024]

No new compressed block at start_pos=131072 because (start_pos + 1) % 4 = 1.
At a ratio=4 boundary, the overlap path would pool to:
  [A] kv_compressed_new [1,1,512]
and write one slot into:
  [KV] attention compressed cache [1,32768,512] effective
```

Final ratio=4 sparse attention indices:

```text
[A] topk_window       [1,1,128]
[A] compress_topk     [1,1,1024]
[A] topk_idxs         [1,1,1152]
[KV] sparse source    [1,262272,512] registered if max_seq_len=1M
[A] sparse_attn out   [1,1,128,512]
```

## MoE Operators Per Main Layer

This runs once per block after attention. Layers `L0,L1,L2` use hash routing for
expert indices; layers `L3..L60` use score top-k.

```text
[A] ffn_normed [1,1,7168]
   |
   | [OP] flatten
   |   [CODE] model.py:629-631
   v
[A] moe_x [1,7168]
   |
   | [OP] Gate linear
   |   [CODE] MoE calls gate model.py:632; Gate.forward model.py:564-584
   |   [CODE] linear scores model.py:565
   | [W] gate.weight [384,7168]
   v
[A] gate_scores [1,384]
   |
   | [OP] sqrt(softplus)
   |   [CODE] model.py:571
   v
[A] original_scores [1,384]
   |
   | [OP] routing
   |   [CODE] hash routing model.py:576-577
   |   [CODE] score topk routing model.py:573-579
   |     L0-L2: tid2eid[input_ids]
   |       [W] tid2eid [129280,6]
   |     L3-L60: scores + bias, topk(6)
   |       [W] gate.bias [384]
   v
[A] expert_indices [1,6]
[A] expert_weights [1,6]
    [CODE] gather/normalize/scale model.py:580-583
```

For each of the 6 selected routed experts:

```text
[A] expert_x [1,7168]
   |
   | [OP] w1 linear
   |   [CODE] Expert.forward model.py:596-606; w1 call model.py:598
   | [W] expert.w1.weight [3072,7168]
   v
[A] gate [1,3072]

[A] expert_x [1,7168]
   |
   | [OP] w3 linear
   |   [CODE] model.py:599
   | [W] expert.w3.weight [3072,7168]
   v
[A] up [1,3072]

[A] gate [1,3072] + [A] up [1,3072]
   |
   | [OP] clamp + silu(gate) * up + route weight
   |   [CODE] clamp model.py:600-602; SwiGLU model.py:603
   |   [CODE] route weight multiply model.py:604-605
   v
[A] expert_hidden [1,3072]
   |
   | [OP] w2 linear
   |   [CODE] model.py:606
   | [W] expert.w2.weight [7168,3072]
   v
[A] expert_out [1,7168]
```

Shared expert, always active:

```text
[A] moe_x [1,7168]
   |
   | [OP] shared.w1 Linear
   |   [CODE] shared expert call model.py:643; Expert.forward model.py:596-606
   |   [CODE] w1 call model.py:598
   | [W] shared.w1.weight [3072,7168]
   v
[A] shared_gate [1,3072]

[A] moe_x [1,7168]
   |
   | [OP] shared.w3 Linear
   |   [CODE] model.py:599
   | [W] shared.w3.weight [3072,7168]
   v
[A] shared_up [1,3072]

[A] shared_gate [1,3072] + [A] shared_up [1,3072]
   |
   | [OP] clamp + silu(shared_gate) * shared_up
   |   [CODE] clamp model.py:600-602; SwiGLU model.py:603
   v
[A] shared_hidden [1,3072]
   |
   | [OP] shared.w2 Linear
   |   [CODE] model.py:606
   | [W] shared.w2.weight [7168,3072]
   v
[A] shared_out [1,7168]

[A] routed_sum [1,7168] + [A] shared_out [1,7168]
   |
   | [OP] add
   |   [CODE] routed expert accumulation model.py:635-640
   |   [CODE] shared add model.py:643
   v
[A] moe_sum [1,7168]
   |
   | [OP] reshape
   |   [CODE] model.py:644
   v
[A] moe_out [1,1,7168]
```

MP=8 MoE note:

```text
Each rank owns 48 routed experts. Gate produces [1,384] on every rank.
Only locally-owned selected experts run on that rank; then routed outputs all_reduce.
The shared expert is present per rank in this reference inference code.
```

## Per-Layer Decode Inventory

For every row:

- `[A] block_in` and `[A] block_out` are `[1,1,4,7168]`.
- Attention input/output are `[1,1,7168]`.
- MoE uses the operator template above.
- Attention output projection weights are always:
  `[W] wo_a [16,1024,4096]`, `[W] wo_b [7168,16384]`.
- `topk_total` is the sparse attention index count passed to `sparse_attn`.

```text
+-------+----------+----------+----------------+-------------------------+--------------------------+-------------+
| Layer | Routing  | Attn R   | [KV] effective | [KV] registered @1M     | Extra indexer            | topk_total  |
+-------+----------+----------+----------------+-------------------------+--------------------------+-------------+
| L0    | hash     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L1    | hash     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L2    | hash     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L3    | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L4    | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L5    | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L6    | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L7    | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L8    | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L9    | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L10   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L11   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L12   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L13   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L14   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L15   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L16   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L17   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L18   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L19   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L20   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L21   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L22   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L23   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L24   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L25   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L26   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L27   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L28   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L29   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L30   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L31   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L32   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L33   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L34   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L35   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L36   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L37   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L38   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L39   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L40   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L41   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L42   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L43   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L44   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L45   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L46   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L47   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L48   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L49   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L50   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L51   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L52   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L53   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L54   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L55   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L56   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L57   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L58   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
| L59   | topk     | 128      | win128+c1024   | [1,8320,512]            | none                     | 1152        |
| L60   | topk     | 4        | win128+c32768  | [1,262272,512]          | [KV] [1,32768,128]      | 1152        |
+-------+----------+----------+----------------+-------------------------+--------------------------+-------------+
```

## Per-Layer Weight Shape Template

Each main layer owns its own copy of the following weights. The only layer-to-layer
differences are routing mode and attention compression ratio.

```text
HC:
  [W] hc_attn_fn      [24,28672]
  [W] hc_attn_scale   [3]
  [W] hc_attn_base    [24]
  [W] hc_ffn_fn       [24,28672]
  [W] hc_ffn_scale    [3]
  [W] hc_ffn_base     [24]

Attention:
  [W] attn_sink       [128]             MP=8 local [16]
  [W] wq_a            [1536,7168]
  [W] q_norm          [1536]
  [W] wq_b            [65536,1536]      MP=8 local [8192,1536]
  [W] wkv             [512,7168]
  [W] kv_norm         [512]
  [W] wo_a            [16384,4096]      view [16,1024,4096]
                                      MP=8 local [2048,4096], view [2,1024,4096]
  [W] wo_b            [7168,16384]      MP=8 local [7168,2048]

Attention compressor, ratio=128:
  [W] compressor.ape      [128,512]
  [W] compressor.wkv      [512,7168]
  [W] compressor.wgate    [512,7168]
  [W] compressor.norm     [512]
  [KV] kv_state           [1,128,512]
  [KV] score_state        [1,128,512]

Attention compressor, ratio=4:
  [W] compressor.ape      [4,1024]
  [W] compressor.wkv      [1024,7168]
  [W] compressor.wgate    [1024,7168]
  [W] compressor.norm     [512]
  [KV] kv_state           [1,8,1024]
  [KV] score_state        [1,8,1024]

Indexer, ratio=4 only:
  [W] indexer.wq_b              [8192,1536]     MP=8 local [1024,1536]
  [W] indexer.weights_proj      [64,7168]       MP=8 local [8,7168]
  [W] indexer.compressor.ape    [4,256]
  [W] indexer.compressor.wkv    [256,7168]
  [W] indexer.compressor.wgate  [256,7168]
  [W] indexer.compressor.norm   [128]
  [KV] indexer.compressor.kv_state    [1,8,256]
  [KV] indexer.compressor.score_state [1,8,256]

MoE:
  [W] gate.weight        [384,7168]
  [W] gate.bias          [384]          absent in hash layers L0-L2
  [W] tid2eid            [129280,6]     present in hash layers L0-L2
  [W] routed expert w1   [3072,7168]    per expert
  [W] routed expert w3   [3072,7168]    per expert
  [W] routed expert w2   [7168,3072]    per expert
  [W] shared expert w1   [3072,7168]
  [W] shared expert w3   [3072,7168]
  [W] shared expert w2   [7168,3072]
```

## Boundary Case Reminder

For the exact requested state, `start_pos=131072` and `S=1`.

```text
ratio=128: (131072 + 1) % 128 = 1, so no new compressed KV block is emitted.
ratio=4:   (131072 + 1) % 4   = 1, so no new compressed KV block is emitted.
```

The decode step still computes compressor `wkv/wgate` activations and updates
`[KV] kv_state` / `[KV] score_state`; it simply does not append a new compressed
cache entry until the corresponding compression boundary.
