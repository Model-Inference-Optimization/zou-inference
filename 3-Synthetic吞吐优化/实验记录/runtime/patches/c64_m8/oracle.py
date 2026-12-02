"""Independent scalar codebooks and dense FP64 oracle; no CUDA imports."""
import math

FP4_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def fp4(code):
    value = FP4_MAGNITUDES[code & 7]
    return -value if code & 8 else value


def fp8(code):
    exponent = (code >> 3) & 15
    mantissa = code & 7
    if exponent == 15 and mantissa == 7:
        return float("nan")
    value = math.ldexp(mantissa / 8.0, -6) if exponent == 0 else math.ldexp(1 + mantissa / 8.0, exponent - 7)
    return -value if code & 128 else value


def pack(codes):
    words = []
    for j in range(0, len(codes), 8):
        word = sum((codes[j + i] & 15) << (4 * i) for i in range(8))
        words.append(word if word < 2 ** 31 else word - 2 ** 32)
    return words


def unpack(words):
    return [((word & 0xffffffff) >> (4 * i)) & 15 for word in words for i in range(8)]


def data(k, valid, generation, pattern):
    w = [[(row * 7 + col * 3 + generation * 5) % 16 for col in range(k)] for row in range(16)]
    x = [[((row * 13 + col * 7 + generation * 11) % 104 + 8) | (128 if (col + row + generation) % 3 == 0 else 0) for col in range(k)] for row in range(8)]
    if pattern == "zero":
        x = [[0] * k for _ in range(8)]
    elif pattern == "cancellation":
        # Every adjacent pair is an exact opposite product, independently of scales.
        w = [[(row * 3 + col // 2 + generation) % 8 for col in range(k)] for row in range(16)]
        x = [[(32 + ((row * 5 + col // 2 + generation) % 72)) | (128 if col % 2 else 0) for col in range(k)] for row in range(8)]
    elif pattern == "onehot":
        x = [[0 if col != (row * 11 + generation * 7) % k else 0x38 for col in range(k)] for row in range(8)]
    elif pattern != "signed":
        raise ValueError(pattern)
    ws = [[125 + ((row * 3 + block * 5 + generation) % 5) for block in range(k // 32)] for row in range(16)]
    xs = [[125 + ((row * 7 + block * 3 + generation) % 5) for block in range(k // 32)] for row in range(8)]
    # Invalid activations/scales are deliberate NaN encodings: the kernel must not read them.
    for token in range(valid, 8):
        x[token] = [0x7f] * k
        xs[token] = [255] * (k // 32)
    packed = [pack(row) for row in w]
    assert all(unpack(row) == codes for row, codes in zip(packed, w))
    expected = [[sum(fp4(w[row][col]) * fp8(x[token][col]) * math.ldexp(1.0, ws[row][col // 32] - 127 + xs[token][col // 32] - 127) for col in range(k)) for token in range(valid)] for row in range(16)]
    return packed, x, ws, xs, expected
