"""CPU-only static contracts; does not import torch/CUDA/CuTe."""
from collections import Counter
from pathlib import Path
import ast, hashlib, json
from .oracle import data, pack, unpack, fp4, fp8


def main():
    here = Path(__file__).resolve().parent
    for p in here.glob("*.py"):
        ast.parse(p.read_text(), filename=str(p))
    manifest = json.loads((here / "manifest.json").read_text())
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((here / name).read_bytes()).hexdigest() == digest, name
    for name, digest in manifest["sources"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    for code in range(16):
        assert unpack(pack([code] * 8)) == [code] * 8
    # Independently emulate the exact installed six-instruction PTX spread.
    def spread(word):
        s = ((word & 0xffffffff) << 2) & 0xffffffff
        t = (word & 0xffffffff) >> 2
        source = [(s >> (8 * i)) & 255 for i in range(4)] + [(t >> (8 * i)) & 255 for i in range(4)]
        def prmt(selector):
            return sum(source[(selector >> (4 * i)) & 7] << (8 * i) for i in range(4))
        return prmt(0x5140) & 0x3c3c3c3c, prmt(0x7362) & 0x3c3c3c3c
    for shift in range(16):
        codes = [(i + shift) % 16 for i in range(8)]
        lo, hi = spread(pack(codes)[0])
        actual = [(lo >> (8 * i)) & 255 for i in range(4)] + [(hi >> (8 * i)) & 255 for i in range(4)]
        assert actual == [code << 2 for code in codes]
    assert fp4(0) == fp4(8) == 0 and fp4(7) == 6 and fp4(15) == -6
    assert fp8(0x38) == 1 and fp8(0xb8) == -1 and fp8(0x7e) == 448
    ownership = Counter()
    for lane in range(32):
        g, c = lane // 4, lane % 4
        for row in (g, g + 8):
            for token in (2 * c, 2 * c + 1):
                ownership[row, token] += 1
    assert len(ownership) == 128 and set(ownership.values()) == {1}
    cases = 0
    for k in (32, 64, 128):
        for valid in range(9):
            for generation in range(2):
                for pattern in ("zero", "signed", "cancellation", "onehot"):
                    *_, ref = data(k, valid, generation, pattern)
                    if pattern in ("zero", "cancellation"):
                        assert all(value == 0 for row in ref for value in row)
                    cases += 1
    print(json.dumps({"passed": True, "cpu_cases": cases, "d_map_bijection": True,
                      "gpu_run": False, "compile_run": False}))


if __name__ == "__main__":
    main()
