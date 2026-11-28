#!/usr/bin/env python3
# =============================================================================
# File: generate_goldens.py
# Description: Independently regenerates resident metadata golden fixtures from JSON inputs.
# Example: python3 generate_goldens.py --write
# =============================================================================

"""Regenerate resident metadata fixtures from their adjacent JSON descriptions.

The encoder is deliberately independent of the Rust codec. It follows ADR-0016's little-endian
wire grammar and preserves the synthetic source identities, shapes, and layout values in JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

DEFAULT_DOMAIN = "model-snapshot"
DOMAIN_VERSION = 1
METADATA_DOMAIN = b"tentaforge-model-metadata/1"
FIXTURES = ("dense-7b", "dense-11b", "mixed-qwen38")


def hash_bytes(value: dict[str, object]) -> bytes:
    digest = bytes.fromhex(str(value["digest"]))
    if len(digest) != 32:
        raise ValueError("hash digest must contain 32 bytes")
    name = str(value["schema"])
    encoded = name.encode("utf-8")
    if len(encoded) > 32:
        raise ValueError("hash schema name exceeds 32 bytes")
    return digest + encoded.ljust(32, b"\0") + struct.pack("<II", int(value["version"]), len(encoded))


def string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<H", len(encoded)) + encoded


def encode_fixture(data: dict[str, object], snapshot_domain: str) -> bytes:
    shape = data["shape"]
    assert isinstance(shape, dict)
    recurrence = data["recurrence"]
    output = bytearray(METADATA_DOMAIN)
    output += struct.pack("<I", 1)
    snapshot = dict(data["snapshot"])
    snapshot["schema"] = snapshot_domain
    snapshot["version"] = DOMAIN_VERSION
    output += hash_bytes(snapshot)
    output += string(str(data["architecture_name"]))
    output += struct.pack(
        "<8I Q 3I",
        int(shape["layers"]),
        int(shape["hidden"]),
        int(shape["feed_forward"]),
        int(shape["query_heads"]),
        int(shape["kv_heads"]),
        int(shape["head_dim"]),
        int(shape["kv_elements"]),
        int(shape["rotary_dim"]),
        int(shape["context"]),
        int(shape["vocabulary"]),
        int(data["rope_base_bits"]),
        int(data["rms_epsilon_bits"]),
    )
    if recurrence is None:
        output.append(0)
    else:
        output.append(1)
        assert isinstance(recurrence, dict)
        output += struct.pack(
            "<5I",
            int(recurrence["state"]),
            int(recurrence["key_heads"]),
            int(recurrence["value_heads"]),
            int(recurrence["conv_kernel"]),
            int(recurrence["full_attention_interval"]),
        )
    sources = data["sources"]
    assert isinstance(sources, list)
    output += struct.pack("<I", len(sources))
    for source in sources:
        assert isinstance(source, dict)
        output += string(str(source["name"]))
        output += hash_bytes(source["source_artifact_hash"])
        output += struct.pack("<QQH", int(source["source_byte_offset"]), int(source["source_byte_length"]), len(source["source_dimensions"]))
        output += struct.pack("<{}Q".format(len(source["source_dimensions"])), *map(int, source["source_dimensions"]))
        output += struct.pack("<I", int(source["source_encoding"]))
        output += hash_bytes(source["source_content_hash"])
        output += struct.pack(
            "<IQQIIIIIIIQ",
            int(source["destination_span"]),
            int(source["destination_offset"]),
            int(source["destination_length"]),
            int(source["destination_rows"]),
            int(source["destination_columns"]),
            int(source["destination_groups"]),
            int(source["destination_encoding"]),
            int(source["destination_group_shift"]),
            int(source["destination_row_padding"]),
            int(source["destination_block_bytes"]),
            int(source["destination_alignment"]),
        )
    layers = data["layers"]
    assert isinstance(layers, list)
    output += struct.pack("<I", len(layers))
    for layer in layers:
        assert isinstance(layer, dict)
        planes = layer["planes"]
        norms = layer["norms"]
        assert isinstance(planes, list) and isinstance(norms, list)
        output += struct.pack("<III", int(layer["ordinal"]), int(layer["kind"]), len(planes))
        for plane in planes:
            assert isinstance(plane, dict)
            output += struct.pack("<II", int(plane["role"]), int(plane["source_index"]))
        output += struct.pack("<I", len(norms))
        for norm in norms:
            assert isinstance(norm, dict)
            output += struct.pack(
                "<IIQQ",
                int(norm["role"]),
                int(norm["source_index"]),
                int(norm["destination_offset"]),
                int(norm["destination_length"]),
            )
    output += struct.pack(
        "<4I",
        int(data["head_source_index"]),
        int(data["output_norm_source_index"]),
        int(data["embedding_source_index"]),
        int(data["schedule_class"]),
    )
    regions = data["regions"]
    assert isinstance(regions, list)
    output += struct.pack("<I", len(regions))
    for region in regions:
        assert isinstance(region, dict)
        output += struct.pack(
            "<5I",
            int(region["ordinal"]),
            int(region["kind"]),
            int(region["state_role"]),
            int(region["layer_start"]),
            int(region["layer_count"]),
        )
    return bytes(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", default=DEFAULT_DOMAIN)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    results = []
    for label in FIXTURES:
        json_path = root / f"{label}.json"
        binary_path = root / f"{label}.bin"
        data = json.loads(json_path.read_text())
        encoded = encode_fixture(data, args.domain)
        digest = hashlib.sha256(encoded).hexdigest()
        if not args.write:
            expected = binary_path.read_bytes()
            if encoded != expected:
                raise SystemExit(f"{label}: regenerated bytes differ from {binary_path}")
        else:
            binary_path.write_bytes(encoded)
            data["metadata_sha256"] = digest
            data["metadata_bytes"] = len(encoded)
            data["snapshot"]["schema"] = args.domain
            data["snapshot"]["version"] = DOMAIN_VERSION
            json_path.write_text(json.dumps(data, indent=2) + "\n")
        results.append((label, len(encoded), digest, len(data["sources"]), int(data["shape"]["layers"])))
    if args.write:
        summary_path = root / "summary.json"
        summary = json.loads(summary_path.read_text())
        summary["snapshot_schema"] = f"{args.domain}/{DOMAIN_VERSION}"
        for fixture in summary["fixtures"]:
            result = next(item for item in results if item[0] == fixture["label"])
            fixture["bytes"] = result[1]
            fixture["sha256"] = result[2]
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    for result in results:
        print(*result)


if __name__ == "__main__":
    main()
