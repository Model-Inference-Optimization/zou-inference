# Exact E2M1 nibble spread: no faster helper found

This isolated task4 search does not install or activate a serving patch. It only runs pure CPU bit arithmetic and offline SM120 PTX assembly/disassembly. It imports no torch, cutlass or CUDA driver module and runs no GPU code.

`scalar.py` implements the direct nibble mapping and three exact alternatives. `build_offline.py` contains the actual PTX bodies, compiles each to a standalone input-word/output-pair kernel using ptxas, saves cubins/SASS and records toolchain hashes. `verify_cpu.py` interprets those same PTX bodies on the CPU and pins the package intrinsics SHA256. No approximation or changed FP format is introduced.

Run on the server:

```
PYTHONDONTWRITEBYTECODE=1 python3 /home/zoujiarui/aiinfra/task4/runtime/patches/task4_fc1_spread/verify_cpu.py
PYTHONDONTWRITEBYTECODE=1 python3 /home/zoujiarui/aiinfra/task4/runtime/patches/task4_fc1_spread/build_offline.py
```

| Method | Exact bit output | Arithmetic SASS instructions | Whole harness instructions, excluding padding | Harness registers | Spill bytes |
|---|---|---:|---:|---:|---:|
| Current shift/PRMT/mask | yes | 6 | 13 | 10 | 0 |
| Mask before shift/PRMT | yes | 6 | 13 | 10 | 0 |
| BFE/BFI construction | yes | 29 | 36 | 11 | 0 |
| 64-bit SWAR spread | yes | 14 | 21 | 10 | 0 |

Current six instructions remain `IMAD.SHL`, `SHF`, two `PRMT` and two `LOP3` in both the offline harness and the previously compiled serving cubin. There is no existing compiler fusion that removes spread cost. Mask-before merely moves the two masks earlier; it does not reduce instruction count, dependency depth or measured register allocation in this harness. BFI is a PTX pseudo-operation that expands into several SASS operations; 64-bit spread similarly expands to paired 32-bit instructions. These results establish no universal lower bound over all SM120 instructions, but provide no smaller exact candidate to integrate.

420,555 input patterns passed: all 65,536 values for each of six byte-position pairs; every nibble pair and every value/position; 20,010 deterministic full-word/random patterns; zero and all 32 one-hot words. Actual PTX bodies are interpreted for the bit basis, nibble pairs and random patterns. All four bodies use only constant bit routing, masks, OR and BFI overwrite, with no arithmetic carries or dynamic selectors. Therefore each output bit is an OR of a fixed subset of source bits. Matching zero and all one-hot words proves the required singleton/empty subset for every u32, beyond the enumerated examples.

Do not delete the final padding masks: raw PRMT output has contamination in the upper/lower two bits of some bytes (for example x=0xffffffff). The required exact container mapping is `byte[j]=nibble[j]<<2`; current PTX ISA describes the central four E2M1 bits and padding. A noncanonical container experiment would require separate hardware evidence and would not satisfy this exact bitwise-helper contract.

Moving expansion to a producer-side shared tile saves no reusable work in this kernel: each B word is already expanded once per warp/K32 slice, outside the M16 block loop, then reused across all four M16 fragments for M64. Expanded shared B doubles payload from 2×4096 to 2×8192 bytes per K64 stage. For M64, two stages rise from 35,328 to 51,712 dynamic shared bytes. Existing cubins have an additional 1,024 static bytes per CTA; even unrounded two-CTA use becomes 105,472 bytes, above the observed 102,400 bytes/SM. Launch rounding can only worsen this bound. This is a concrete occupancy cost before accounting for producer register/shuffle synchronization and extra shared traffic. M16 or retiled variants may change the bound and require separate evidence.

Recommendation: retain current six-operation helper. Pursue mainloop scheduling and shortened live expanded-fragment arrays in the separate FC1 schedule candidate. No GPU run is justified by the equal-cost mask-before rewrite alone. No GPU speed claim is made.

Evidence: `cpu-evidence.json`, `offline-codegen.json`, `{reference6,mask_before6,bfi16,shift64}.{ptx,cubin,sass}`. The pinned package reference is `_lib/intrinsics.py` SHA256 `7b9a28dd3a4f6339c8fa9c15cdc327b8de23802f4b529cc8aded9b65f97f8e3b`. Broader current-layout research is in task4 `docs/fc1-native-fp4-research-20261121.md`.
