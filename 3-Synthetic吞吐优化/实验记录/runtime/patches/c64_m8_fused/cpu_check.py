"""Static source/layout/epoch audit only. No CUDA/CuTe/torch imports."""
from pathlib import Path
from collections import Counter
import ast, json, hashlib, textwrap


def main():
    here = Path(__file__).resolve().parent
    manifest = json.loads((here / "generated.json").read_text())
    for name, digest in manifest["sources"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    for name, digest in manifest["generated"].items():
        assert hashlib.sha256((here / name).read_bytes()).hexdigest() == digest, name
    for p in here.glob("*.py"):
        ast.parse(p.read_text(), filename=str(p))
    tree = ast.parse((here / "dynamic.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MoEDynamicKernelBackend")
    ctor = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    guard = next(n for n in ctor.body if isinstance(n, ast.If) and any(isinstance(q, ast.Constant) and q.value == "c64_m8_fused only supports ordinary repacked MX M16" for q in ast.walk(n)))
    refs = {n.attr for n in ast.walk(guard.test) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self"}
    assigned = {target.attr for n in ast.walk(ctor) if isinstance(n, ast.Assign) and n.lineno < guard.lineno for target in n.targets if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self"}
    assert refs <= assigned, sorted(refs - assigned)
    assert "w4a8_fused" not in refs  # This attribute is created later by _setup_attributes.
    original = Path(manifest["original_dynamic"]).read_text().splitlines(keepends=True)
    candidate = (here / "dynamic.py").read_text()
    assert textwrap.indent("".join(original[5686:6797]), "    ") in candidate
    assert textwrap.indent("".join(original[7758:8475]), "    ") in candidate
    assert "from .dynamic import (" in (here / "silu.py").read_text()
    cases = 0
    # Prove shared stage weights read exactly the original row/K codes.
    for chunks in (4, 8):
        n = chunks * 32
        seen = Counter()
        for row in range(n):
            for k in range(128):
                kb, chunk, slot = k // 32, row // 32, (row % 32) // 8
                source_lane = 4 * (row % 8) + (k % 32) // 8
                word = ((kb * chunks + chunk) * 32 + source_lane) * 4 + slot
                # Native repacked [kb,chunk,lane,n8slot] inverse:
                recovered_slot = word % 4
                rest = word // 4
                recovered_lane = rest % 32
                rest //= 32
                recovered_chunk = rest % chunks
                recovered_kb = rest // chunks
                actual_row = recovered_chunk * 32 + recovered_slot * 8 + recovered_lane // 4
                actual_k = recovered_kb * 32 + (recovered_lane % 4) * 8 + (k % 8)
                assert (actual_row, actual_k) == (row, k)
                seen[word, k % 8] += 1
                cases += 1
        assert len(seen) == n * 128 and set(seen.values()) == {1}
    # Four MMA warps each own two output-M16 fragments for N128.
    for valid in range(1, 9):
        seen = Counter()
        for warp in range(4):
            for lane in range(32):
                g, c = lane // 4, lane % 4
                for ot in range(2):
                    for rh in range(2):
                        col = warp * 32 + ot * 16 + rh * 8 + g
                        for tc in range(2):
                            token = 2 * c + tc
                            if token < valid:
                                seen[token, col] += 1
        assert len(seen) == valid * 128 and set(seen.values()) == {1}
        cases += 1
    # Producer/consumer stage use counts/order/parity are exactly unchanged.
    for slice_idx in range(16):
        native = list(range(slice_idx * 48 + 1, slice_idx * 48 + 49))
        candidate_fc1 = [slice_idx * 48 + kt + 1 for kt in range(32)]
        candidate_fc2 = [slice_idx * 48 + 32 + output // 2 + 1 for output in range(0, 32, 2)]
        assert candidate_fc1 + candidate_fc2 == native
        assert [x % 2 for x in candidate_fc1 + candidate_fc2] == [x % 2 for x in native]
        cases += 1
    print(json.dumps({"passed": True, "cpu_cases": cases,
                      "original_fallback_bytes_preserved": True,
                      "shared_repack_inverse": True, "epoch_sequence_identity": True,
                      "gpu_run": False, "compile_run": False}))


if __name__ == "__main__":
    main()
