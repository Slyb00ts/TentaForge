#!/usr/bin/env python3
"""Independent known answers for ADR-0035's chunk-tree hashes (Python hashlib only)."""
import hashlib
import struct

L = 1024 * 1024


def leaves(data):
    return [hashlib.sha256(data[i:i + L]).digest() for i in range(0, len(data), L)]


def node(domain, length, digests):
    assert len(digests) == -(-length // L)
    h = hashlib.sha256()
    h.update(domain)
    h.update(struct.pack("<QQQ", length, L, len(digests)))
    for d in digests:
        h.update(d)
    return h.digest()


data = bytes((i * 7 % 251) for i in range(2 * L + L // 2))
ls = leaves(data)
print("leaf2", ls[2].hex())
print("tensor", node(b"tentaforge-model-tensor/2\0", len(data), ls).hex())
print("write", node(b"tentaforge-model-chunk/2\0", len(data), ls).hex())
