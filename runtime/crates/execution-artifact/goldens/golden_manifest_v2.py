#!/usr/bin/env python3
"""Independent encoder for one ADR-0035 manifest-v2 golden (Python hashlib and struct only).

Writes golden-manifest-v2.bin and prints its content address. It shares no code with the Rust codec.
"""
import hashlib
import struct

L = 1024 * 1024


def u16(v): return struct.pack("<H", v)
def u32(v): return struct.pack("<I", v)
def u64(v): return struct.pack("<Q", v)


def hash_repr(digest, name, version):
    raw = name.encode()
    assert len(raw) <= 32 and len(digest) == 32
    return digest + raw + b"\0" * (32 - len(raw)) + u32(version) + u32(len(raw))


def text16(s):
    raw = s.encode()
    return u16(len(raw)) + raw


def node(domain, length, leaves):
    assert len(leaves) == -(-length // L)
    h = hashlib.sha256(domain + u64(length) + u64(L) + u64(len(leaves)))
    for leaf in leaves:
        h.update(leaf)
    return h.digest()


seven = bytes([7]) * 32
tensor_bytes = bytes((i * 13 % 239) for i in range(L + L // 2))
leaves = [hashlib.sha256(tensor_bytes[i:i + L]).digest() for i in range(0, len(tensor_bytes), L)]
tensor_hash = hash_repr(node(b"tentaforge-model-tensor/2\0", len(tensor_bytes), leaves),
                        "tentaforge-model-tensor", 2)
section_hash = hash_repr(hashlib.sha256(b"meta").digest(), "tentaforge-model-section", 1)
span_length = 3 * L
tensor_offset = L
section_offset, section_length = 0, 4
span = hashlib.sha256(
    b"tentaforge-model-span/2\0" + u32(0) + u64(span_length) + u64(2)
    + u64(section_offset) + u64(section_length) + section_hash
    + u64(tensor_offset) + u64(len(tensor_bytes)) + tensor_hash
).digest()
span_hash = hash_repr(span, "tentaforge-model-span", 2)
region = hashlib.sha256(
    b"tentaforge-execution-region/1" + u32(0) + u32(0) + u32(0) + u32(1) + u32(0) + section_hash
).digest()
region_hash = hash_repr(region, "tentaforge-execution-region", 1)
schedule = hashlib.sha256(b"tentaforge-execution-schedule/1" + u32(0) + region_hash).digest()
schedule_hash = hash_repr(schedule, "tentaforge-execution-schedule", 1)

body = b"tentaforge-execution-manifest/2" + b"TFA-MAN2" + u32(2)
body += b"decoder" + b"\0" * 25 + u32(7) + u32(1)
body += hash_repr(seven, "profile-body", 1) + hash_repr(seven, "profile-schema", 1)
body += hash_repr(seven, "model-snapshot", 1)
body += text16("binding") + u32(1) + hash_repr(seven, "binding-schema", 1)
body += u32(0) + schedule_hash
body += u32(1) + u32(1) + u32(1) + u32(1)
body += u32(0) + u32(0) + u64(0) + u64(span_length) + u64(4) + span_hash
body += u32(0) + text16("weight") + u16(1) + u64(len(tensor_bytes) // 4)
body += u32(0) + u32(0) + u64(tensor_offset) + u64(len(tensor_bytes)) + u64(4)
body += u32(len(leaves)) + b"".join(leaves) + tensor_hash + text16("fixture")
body += u32(0) + u32(0) + u64(section_offset) + u64(section_length) + u64(4) + section_hash
body += u32(0) + u32(0) + u32(0) + u32(1) + u32(0) + region_hash

with open("golden-manifest-v2.bin", "wb") as out:
    out.write(body)
print("length", len(body))
print("content_address", hashlib.sha256(body).hexdigest())
print("tensor_hash", node(b"tentaforge-model-tensor/2\0", len(tensor_bytes), leaves).hex())
print("span_hash", span.hex())
