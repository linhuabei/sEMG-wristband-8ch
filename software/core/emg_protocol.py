"""固件发上来的 EMG 帧：AA 55 + seq + 8 通道数据 + xor，24bit 时一帧 28 字节。"""
import re

import numpy as np

EMG_MAGIC = b"\xAA\x55"
EMG_CFG_RE = re.compile(r"^EMG_CFG:\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)")

CHANNELS = 8
BITS_24 = 24
BITS_16 = 16
RAW_FULL_SCALE = 1 << 23  # 归一化用的满量程


def frame_length(bits):
    if bits == BITS_24:
        return 2 + 1 + CHANNELS * 3 + 1
    if bits == BITS_16:
        return 2 + 1 + CHANNELS * 2 + 1
    raise ValueError(f"不支持的位深: {bits}")


def _xor_checksum(payload):
    x = 0
    for b in payload:
        x ^= b
    return x


def build_frame(samples, seq, bits=BITS_24):
    if bits == BITS_24:
        raw = [int(v) & 0xFFFFFF for v in samples]
        data = b"".join(v.to_bytes(3, "big", signed=False) for v in raw)
    elif bits == BITS_16:
        raw = [(int(v) >> 8) & 0xFFFF for v in samples]
        data = b"".join(v.to_bytes(2, "big", signed=False) for v in raw)
    else:
        raise ValueError(f"不支持的位深: {bits}")

    body = bytes([0xAA, 0x55, seq & 0xFF]) + data
    return body + bytes([_xor_checksum(body)])


def decode_frame(frame, bits=BITS_24):
    need = frame_length(bits)
    if len(frame) != need or frame[:2] != EMG_MAGIC:
        return None
    if _xor_checksum(frame[:-1]) != frame[-1]:
        return None

    values = np.empty(CHANNELS, dtype=np.int32)
    if bits == BITS_24:
        for i in range(CHANNELS):
            values[i] = int.from_bytes(frame[3 + i * 3: 3 + (i + 1) * 3],
                                       "big", signed=True)
    elif bits == BITS_16:
        for i in range(CHANNELS):
            v = int.from_bytes(frame[3 + i * 2: 3 + (i + 1) * 2], "big", signed=True)
            values[i] = v << 8  # 低 8 位是降采样扔掉的，左移对齐到 24bit 码值
    else:
        raise ValueError(f"不支持的位深: {bits}")
    return values


def normalize_raw(raw):
    return np.asarray(raw, dtype=np.float32) / float(RAW_FULL_SCALE)


def parse_cfg_line(text):
    m = EMG_CFG_RE.match(text.strip())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


class EmgStreamParser:
    """按字节流拆帧，帧头或校验对不上就丢一个字节重新找。"""

    def __init__(self, bits=BITS_24):
        self.bits = bits
        self.buffer = bytearray()

    @property
    def flen(self):
        return frame_length(self.bits)

    def reset(self, bits=None):
        if bits is not None:
            self.bits = bits
        self.buffer.clear()

    def feed(self, data):
        self.buffer.extend(data)
        out = []
        while len(self.buffer) >= self.flen:
            decoded = decode_frame(bytes(self.buffer[:self.flen]), self.bits)
            if decoded is None:
                del self.buffer[0]
                continue
            del self.buffer[:self.flen]
            out.append(decoded)
        return out


def self_test():
    """编码再解回来，顺便试试丢包和尾部截断能不能自己重新对齐。"""
    rng = np.random.default_rng(20260906)
    seq = 0
    ok = True

    for bits in (BITS_24, BITS_16):
        flen = frame_length(bits)
        parser = EmgStreamParser(bits)
        payload = bytearray()
        n_frames = 100
        original = []
        for _ in range(n_frames):
            samples = rng.integers(-(1 << 22), (1 << 22), size=8)
            payload.extend(build_frame(samples, seq, bits))
            original.append(samples)
            seq = (seq + 1) & 0xFF

        # 正常流
        decoded = parser.feed(bytes(payload))
        if len(decoded) != n_frames:
            print(f"  [错误] {bits}bit 正常流帧数不符: {len(decoded)} != {n_frames}")
            ok = False
        else:
            expected_first = original[0] if bits == BITS_24 else \
                ((np.asarray(original[0]) >> 8) << 8)
            expected_last = original[-1] if bits == BITS_24 else \
                ((np.asarray(original[-1]) >> 8) << 8)
            if not np.array_equal(decoded[0], expected_first) or \
                    not np.array_equal(decoded[-1], expected_last):
                print(f"  [错误] {bits}bit 正常流首尾帧内容不符")
                ok = False

        # 对齐地丢掉一整帧，模拟 BLE 丢包（后面的帧还是对齐的）
        cut_at = 3 * flen
        dropped = bytes(payload[:cut_at]) + bytes(payload[cut_at + flen:])
        decoded2 = parser.feed(dropped)
        if len(decoded2) != n_frames - 1:
            print(f"  [错误] {bits}bit 丢包后帧数异常: {len(decoded2)}")
            ok = False
        else:
            expected_last = original[-1] if bits == BITS_24 else \
                ((np.asarray(original[-1]) >> 8) << 8)
            if not np.array_equal(decoded2[-1], expected_last):
                print(f"  [错误] {bits}bit 丢包后尾帧内容不符")
                ok = False

        # notify 尾巴上截断半帧，下一段从整帧开头来，应该能接上
        parser.reset(bits)
        torn = bytes(payload[:flen + 7])
        decoded3 = parser.feed(torn)
        decoded3.extend(parser.feed(bytes(payload[2 * flen:])))
        if len(decoded3) != n_frames - 1:
            print(f"  [错误] {bits}bit 尾部截断后帧数异常: {len(decoded3)}")
            ok = False

    cfg = parse_cfg_line("EMG_CFG:1000,24,8")
    if cfg != (1000, 24, 8):
        print(f"  [错误] EMG_CFG 解析失败: {cfg}")
        ok = False
    if parse_cfg_line("EMG_STOPPED") is not None:
        print("  [错误] 非配置文本被误判为 EMG_CFG")
        ok = False
    return ok


if __name__ == "__main__":
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print("EMG 协议自检:", "通过" if self_test() else "失败")
