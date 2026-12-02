#!/usr/bin/env python3
"""Read scalar GGUF metadata without loading model weights."""
import json
from pathlib import Path
import struct


def scalars(path):
    with Path(path).open('rb') as f:
        def number(fmt):
            return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]

        def string(keep=True):
            n = number('Q')
            if keep:
                return f.read(n).decode('utf-8')
            f.seek(n, 1)

        types = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i',
                 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}

        def value(typ, keep=True):
            if typ == 8:
                return string(keep)
            if typ == 9:
                subtype, n = number('I'), number('Q')
                if subtype in types:
                    f.seek(n * struct.calcsize('<' + types[subtype]), 1)
                else:
                    for _ in range(n):
                        value(subtype, False)
                return {'array_type': subtype, 'array_length': n}
            return number(types[typ])

        if f.read(4) != b'GGUF':
            raise ValueError('Not a GGUF file')
        version, tensors, count = number('I'), number('Q'), number('Q')
        result = {'gguf_version': version, 'tensor_count': tensors}
        for _ in range(count):
            key, typ = string(), number('I')
            v = value(typ)
            if typ != 9 and not key.startswith('tokenizer.'):
                result[key] = v
        return result


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    result = scalars(root / 'models/qwen2.5-1.5b-instruct-q4_k_m.gguf')
    (root / 'data/gguf_metadata.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
