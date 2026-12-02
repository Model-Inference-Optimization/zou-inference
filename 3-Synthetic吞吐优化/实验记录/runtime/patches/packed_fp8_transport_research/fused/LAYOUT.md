# Fused packet producer and strided MoE consumer

The initial packed transport passed GPU bitwise checks but was slower in the
short eager transport test. This branch removes its two additional copies:
the already-required native MXFP8 quantization kernel writes the final packet,
and the MoE frontend reads fields from that gathered packet with row strides.
It does not rely on CUDA Graph to hide separate pack/unpack launches.

For H=4096, top-k=6, int32 IDs, each row is 4288 bytes:

| Byte range | Contents | Consumer shape | Element stride between rows |
|---|---|---|---|
| 0..4095 | E4M3 payload | [M,4096] uint8 | 4288 |
| 4096..4223 | UE8M0 K32 scales | [M,128] uint8 | 4288 |
| 4224..4247 | Exact FP32 route-weight bits | [M,6] float32 | 1072 |
| 4248..4255 | Zero alignment bytes | — | — |
| 4256..4279 | Exact int32 global expert IDs | [M,6] int32 | 1072 |
| 4280..4287 | Zero alignment bytes | — | — |

int64 IDs produce 4304-byte rows, with IDs at the same 4256-byte offset and
row stride 538 int64 elements. Pointer alignment is 16 bytes for activation
and fresh packet; source weight/ID byte pointers promise only one byte
because a contiguous view may still have a nonzero storage offset.

The producer calls the actual native quantize_block_fp8_mx intrinsic, preserving
its FP32 amax/448, integer UE8M0 round-up and PTX E4M3 conversion. Each existing
K32 quant thread writes payload and scale straight into its final row. The
first K32 group of each row also copies routing bytes and initializes gaps.

The generated consumer changes source addressing in both launch wrappers:
payload/scales use packet row-byte stride, route IDs/weights become rank-2
views, four route-read sites use slot//topk and slot%topk, and total_pairs uses
M*topk. The FC1 byte unpack helper and FC2 quantization/math are unchanged.
The dynamic path no longer calls native routing flatten helpers, which would
otherwise allocate or reject these strided views. A distinct custom-op and
compile namespace prevents cache collisions. H/topk/ID dtype already occur in
the cache key and determine the packet layout.

consumer_entry.run_packet binds BF16 output only as native input metadata,
retains live route views, then substitutes the byte payload into the generated
frontend. It verifies that the binding did not copy route fields. This function
is an explicit candidate entry; no installed source, active model class, worker,
service or previous patch is changed.

Current evidence:
- Producer and consumer/custom-op modules actually import with CUDA invisible.
- CPU contracts execute both old and new producer kernel function bodies with
  the native quantization function body and explicitly substituted CPU
  implementations of its inline PTX intrinsics. Fields and padding compare
  bit-for-bit; all four views alias one packet.
- These CPU surrogates are not proof of GPU PTX byte parity or GPU compilation.
- gpu_producer_gate.py compares the new GPU producer against the real already
  qualified native source_quant.quantize, including zero/large/tiny BF16,
  raw route bits, changed graph input and independent streams. It is written
  but has NOT been run. It does not reserve a GPU or stop services by itself.
- Generated MoE consumer has not yet been GPU compiled or numerically tested.
  Before connecting any worker, test identical gathered bytes in the original
  contiguous PrequantExperts and run_packet on the same weights, route map,
  workspace plan and output shape, then check complete-model sampling.

The packet format adds only 16 bytes/row for the common int32/top-k6 case.
It removes the separate packing/unpacking kernels, not necessarily four NCCL
kernel launches: native NCCL groups already coalesce collective submissions.
No throughput improvement is claimed until measured.
