#!/usr/bin/env python3
# =============================================================================
# File: pack_profile_bodies.py
# Description: Packs the fixed ADR-0016 resident profile bodies, the Gemma attention extension, the Whisper speech block, the Piper voice block, the vision tower block, the routed block, the Qwen3-ASR audio block, the qwen4-exp stream block, the post-norm encoder block, the Gemma 4 text block, the VoxCPM2 block, the Muse Glimmer text block and the NemoChonk Nano vision tower block from profile-bodies.json, independently of the Rust codec, and checks or writes the golden files.
# Example: python3 pack_profile_bodies.py --write
# =============================================================================

"""Pack every resident profile body in profile-bodies.json from its format rows.

The packer follows ADR-0016's little-endian body grammar and calls no Rust code. Without
--write it checks that every row's packed body equals the recorded body_hex, body_bytes and
body_sha256 and the golden file beside it. With --write it fills those fields for a profile
that has none yet, then writes every golden file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

DOMAIN = b"tentaforge-amd-resident-profile/1"
PROFILE_KINDS = {
    "amd-dense-native": 0,
    "amd-qwen38-mixed": 1,
    "amd-qwen36-nvfp4": 2,
    "amd-qwen3-dense": 3,
    "amd-llama-bidirectional": 4,
    "qwen35-hybrid": 5,
    "amd-gemma-embedding2": 6,
    "amd-qwen38-mxfp4": 7,
    "whisper-encoder-decoder": 8,
    "piper-vits": 9,
    "qwen3vl-vision-tower": 10,
    "routed-experts": 11,
    "qwen3-asr": 12,
    "qwen4-exp": 14,
    "post-norm-encoder": 15,
    "gemma4-text": 16,
    "voxcpm2": 17,
    "muse-glimmer-text": 18,
    "nemochonk-vision-tower": 20,
}

MASK64 = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15


def splitmix64(value: int) -> int:
    z = (value + GAMMA) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


def is_prime(value: int) -> bool:
    if value < 2:
        return False
    divisor = 2
    while divisor * divisor <= value:
        if value % divisor == 0:
            return False
        divisor += 1
    return True


def tile_plane(rows: int, columns: int) -> int:
    """Bytes of an MXFP4 plane in the mxfp4-unit-r16 tile: 272 bytes a 16-row group and 32-column block."""
    assert rows % 16 == 0 and columns % 32 == 0
    return rows // 16 * (columns // 32) * 272


def stream_block(stream: dict) -> bytes:
    """The fixed part of metadata version 8's stream block, from the model's facts."""
    block = struct.pack("<11I", *stream["router_before_scale"])
    block += struct.pack("<f", stream["routed_scale"])
    block += struct.pack("<8I", *stream["router_after_scale"])
    block += struct.pack("<14Q", *stream["stream"])
    hidden, width = stream["hidden"], stream["expert_width"]
    gate_up = tile_plane(2 * width, hidden)
    down = tile_plane(hidden, width)
    payload = gate_up + down
    unit = -(-payload // 4096) * 4096
    block += struct.pack("<6I", unit, payload, 16, 272, gate_up, down)
    table = stream["table"]
    block += struct.pack("<IIQIQII", table["order"], table["heads_per_order"], table["base"],
                         table["divisor"], table["seed"], table["parts"], table["eos"])
    prime, sizes = table["base"] - 1, []
    while len(sizes) < table["heads"]:
        prime += 1
        if is_prime(prime):
            sizes.append(prime)
    offsets, total = [], 0
    for size in sizes:
        offsets.append(total)
        total += size
    assert -(-total // table["divisor"]) * table["divisor"] == stream["stream"][8]
    half = max((((1 << 63) - 1) // stream["vocabulary"]) // 2, 1)
    multipliers = [2 * (splitmix64((table["seed"] + GAMMA * (index + 1)) & MASK64) % half) + 1
                   for index in range(table["order"])]
    block += struct.pack(f"<{len(sizes)}Q", *sizes)
    block += struct.pack(f"<{len(offsets)}Q", *offsets)
    block += struct.pack(f"<{len(multipliers)}Q", *multipliers)
    return block


def f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def bf16_rounded(value: float) -> float:
    """The float32 value nearest `value` rounded to bfloat16, ties to even."""
    bits = f32_bits(value)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def gemma4_block(gemma: dict) -> bytes:
    """Metadata version 10's Gemma 4 text block, the per-layer table derived from the file's keys.

    A layer is sliding where the pattern says so, else full; the first `layers - shared` layers own their keys and
    values, and each later layer reads the last owning layer of its own attention kind. Each layer carries its kind's
    key/value heads and value road (0 its own projection, 1 read from its keys).
    """
    hidden, layers = gemma["hidden"], len(gemma["sliding_pattern"])
    owning = layers - gemma["shared_kv_layers"]
    scale = bf16_rounded(math.sqrt(hidden))
    assert scale == gemma["embedding_scale"]
    block = struct.pack(
        "<7I",
        hidden,
        layers,
        gemma["query_heads"],
        gemma["vocabulary"],
        gemma["context"],
        gemma["sliding_window"],
        gemma["per_layer_input"],
    )
    block += struct.pack(
        "<5f",
        gemma["sliding_rope_base"],
        gemma["full_rope_base"],
        gemma["soft_cap"],
        scale,
        gemma["epsilon"],
    )
    for layer, sliding in enumerate(gemma["sliding_pattern"]):
        if layer < owning:
            producer = layer
        else:
            producer = max(
                earlier for earlier in range(owning) if gemma["sliding_pattern"][earlier] == sliding
            )
        kind = "sliding" if sliding else "full"
        width = gemma["head_width_" + kind]
        heads = gemma["kv_heads_" + kind]
        values = 1 if gemma["values_from_keys_" + kind] else 0
        block += struct.pack(
            "<6I", 0 if sliding else 1, producer, gemma["feed_forward"][layer], width, heads, values
        )
    return block


def vox_block(vox: dict) -> bytes:
    """Metadata version 12's VoxCPM2 block: four stacks of eight words, the model's scalars (three as `f32` bits), the
    VAE (its widths, the depthwise flag, then each rate list behind its count), the two sample rates, the rate
    condition's boundaries behind their count, the four special tokens, and the rotation's short factors as `f32` bits
    behind their count."""
    block = b""
    for stack in vox["stacks"]:
        block += struct.pack("<8I", *stack)
    vocab, frames, width, fsq, fsq_scale, max_length, theta, cfg = vox["scalars"]
    block += struct.pack("<4I", vocab, frames, width, fsq)
    block += struct.pack("<I", f32_bits(fsq_scale))
    block += struct.pack("<I", max_length)
    block += struct.pack("<2I", f32_bits(theta), f32_bits(cfg))
    vae = vox["vae"]
    block += struct.pack(
        "<4I", vae["latent_dim"], vae["decoder_dim"], vae["depthwise"], vae["encoder_dim"]
    )
    for rates in (vae["decoder_rates"], vae["encoder_rates"]):
        block += struct.pack("<I", len(rates)) + struct.pack(f"<{len(rates)}I", *rates)
    block += struct.pack("<2I", *vox["rates"])
    boundaries = vox["sr_boundaries"]
    block += struct.pack("<I", len(boundaries)) + struct.pack(f"<{len(boundaries)}I", *boundaries)
    block += struct.pack("<4I", *vox["special"])
    factors = vox["rope_short_factors"]
    block += struct.pack("<I", len(factors)) + b"".join(struct.pack("<I", f32_bits(v)) for v in factors)
    return block


def muse_glimmer_block(muse: dict) -> bytes:
    """Metadata version 13's Muse Glimmer text block: nine width words, the rotary pair order (0 interleaved, the GGUF's),
    the rotary base, the RMS epsilon, the post-norms' epsilon, the head's multiplier and the soft cap as `f32` bits;
    then per layer its attention (0 sliding, 1 full) and whether it rotates, derived from the file's pattern: a sliding
    layer rotates and a full one does not (llama.cpp's `rope_pattern = is_swa`)."""
    pattern = muse["sliding_pattern"]
    block = struct.pack(
        "<10I",
        muse["hidden"],
        len(pattern),
        muse["query_heads"],
        muse["kv_heads"],
        muse["head_width"],
        muse["feed_forward"],
        muse["vocabulary"],
        muse["context"],
        muse["sliding_window"],
        muse["rotary_pairs"],
    )
    block += struct.pack(
        "<5I",
        f32_bits(muse["rope_base"]),
        f32_bits(muse["epsilon"]),
        f32_bits(muse["post_epsilon"]),
        f32_bits(muse["logit_scale"]),
        f32_bits(muse["soft_cap"]),
    )
    for sliding in pattern:
        block += struct.pack("<2I", 0 if sliding else 1, 1 if sliding else 0)
    return block


def pack(profile: dict[str, object]) -> bytes:
    kind = PROFILE_KINDS[str(profile["name"])]
    schema = str(profile["body_schema_name"]).encode("utf-8")
    rows = profile["format_rows"]
    assert isinstance(rows, list)
    output = bytearray(DOMAIN)
    output += struct.pack("<II", 1, kind)
    output += struct.pack("<H", len(schema)) + schema
    output += struct.pack("<II", int(profile["body_schema_version"]), 1)
    # One recipe, whose kind equals the profile kind, then its rows, then zero flags.
    output += struct.pack("<II", kind, len(rows))
    for row in rows:
        source, destination, elements, block, interleave, padding, prefix, values, byte, shift = row
        output += struct.pack(
            "<8I", source, destination, elements, block, interleave, padding, prefix, values
        )
        output += struct.pack("<B", byte)
        output += struct.pack("<I", shift)
    output += struct.pack("<I", 0)
    return bytes(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    arguments = parser.parse_args()
    here = Path(__file__).resolve().parent
    path = here / "profile-bodies.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for profile in data["profiles"]:
        body = pack(profile)
        digest = hashlib.sha256(body).hexdigest()
        golden = here / f"{profile['name']}-v{profile['version']}.bin"
        if "body_hex" not in profile:
            if not arguments.write:
                raise SystemExit(f"{profile['name']} has no recorded body; run with --write")
            profile["name_len"] = len(str(profile["name"]))
            profile["body_bytes"] = len(body)
            profile["body_sha256"] = digest
            profile["body_hex"] = body.hex()
        if body.hex() != profile["body_hex"] or len(body) != profile["body_bytes"] or digest != profile["body_sha256"]:
            raise SystemExit(f"{profile['name']}: the packed body differs from the recorded one")
        if arguments.write:
            golden.write_bytes(body)
        elif golden.read_bytes() != body:
            raise SystemExit(f"{golden.name} differs from the packed body")
        print(f"{profile['name']} bytes={len(body)} sha256={digest}")
    geometry = data["gemma_attention_v2"]
    rows = geometry["attention_kinds"]
    attention = struct.pack("<I", len(rows))
    for row in rows:
        attention += struct.pack("<9I", *row)
    attention += struct.pack("<2I", geometry["embedding_scale_bits"], geometry["per_layer_input"])
    digest = hashlib.sha256(attention).hexdigest()
    if len(attention) != geometry["body_bytes"] or digest != geometry["body_sha256"]:
        raise SystemExit("the Gemma attention extension differs from the recorded one")
    golden = here / "gemma-attention-v2.bin"
    if arguments.write:
        golden.write_bytes(attention)
    elif golden.read_bytes() != attention:
        raise SystemExit("gemma-attention-v2.bin differs from the packed extension")
    print(f"gemma-attention-v2 bytes={len(attention)} sha256={digest}")
    speech = data["whisper_speech_v3"]
    block = struct.pack("<10I", *speech["fields"]) + struct.pack("<B", speech["weight_form"])
    entries = [bytes.fromhex(entry) for entry in speech["vocabulary_hex"]]
    block += struct.pack("<I", len(entries))
    for entry in entries:
        block += struct.pack("<H", len(entry)) + entry
    digest = hashlib.sha256(block).hexdigest()
    if "body_sha256" not in speech:
        if not arguments.write:
            raise SystemExit("the Whisper speech block has no recorded digest; run with --write")
        speech["body_bytes"] = len(block)
        speech["body_sha256"] = digest
    if len(block) != speech["body_bytes"] or digest != speech["body_sha256"]:
        raise SystemExit("the Whisper speech block differs from the recorded one")
    golden = here / "whisper-speech-v3.bin"
    if arguments.write:
        golden.write_bytes(block)
    elif golden.read_bytes() != block:
        raise SystemExit("whisper-speech-v3.bin differs from the packed block")
    print(f"whisper-speech-v3 bytes={len(block)} sha256={digest}")
    voice = data["piper_voice_v4"]
    block = struct.pack("<5I", *voice["fields"])
    block += struct.pack("<3I", *[struct.unpack("<I", struct.pack("<f", value))[0] for value in voice["scales"]])
    for text in (voice["language"], voice["license"]):
        block += struct.pack("<B", len(text)) + text.encode("ascii")
    block += struct.pack("<I", len(voice["phonemes"]))
    for scalar, ids in voice["phonemes"]:
        block += struct.pack("<IB", scalar, len(ids)) + struct.pack(f"<{len(ids)}I", *ids)
    block += struct.pack("<I", len(voice["convs"]))
    for scope, weight, bias, dilation, pad, stride, groups, transposed in voice["convs"]:
        for text in (scope, weight, bias):
            block += struct.pack("<H", len(text)) + text.encode("ascii")
        block += struct.pack("<4IB", dilation, pad, stride, groups, transposed)
    digest = hashlib.sha256(block).hexdigest()
    if "body_sha256" not in voice:
        if not arguments.write:
            raise SystemExit("the Piper voice block has no recorded digest; run with --write")
        voice["body_bytes"] = len(block)
        voice["body_sha256"] = digest
    if len(block) != voice["body_bytes"] or digest != voice["body_sha256"]:
        raise SystemExit("the Piper voice block differs from the recorded one")
    golden = here / "piper-voice-v4.bin"
    if arguments.write:
        golden.write_bytes(block)
    elif golden.read_bytes() != block:
        raise SystemExit("piper-voice-v4.bin differs from the packed block")
    print(f"piper-voice-v4 bytes={len(block)} sha256={digest}")
    vision = data["qwen_vision_v5"]
    block = struct.pack("<11I", *vision["fields"])
    block += struct.pack("<8f", *vision["floats"])
    digest = hashlib.sha256(block).hexdigest()
    if "body_sha256" not in vision:
        if not arguments.write:
            raise SystemExit("the vision tower block has no recorded digest; run with --write")
        vision["body_bytes"] = len(block)
        vision["body_sha256"] = digest
    if len(block) != vision["body_bytes"] or digest != vision["body_sha256"]:
        raise SystemExit("the vision tower block differs from the recorded one")
    golden = here / "qwen-vision-v5.bin"
    if arguments.write:
        golden.write_bytes(block)
    elif golden.read_bytes() != block:
        raise SystemExit("qwen-vision-v5.bin differs from the packed block")
    print(f"qwen-vision-v5 bytes={len(block)} sha256={digest}")
    tower = data["nemochonk_vision_v15"]
    block = struct.pack("<11I", *tower["fields"])
    block += struct.pack("<8f", *tower["floats"])
    digest = hashlib.sha256(block).hexdigest()
    if "body_sha256" not in tower:
        if not arguments.write:
            raise SystemExit("the Nano vision tower block has no recorded digest; run with --write")
        tower["body_bytes"] = len(block)
        tower["body_sha256"] = digest
    if len(block) != tower["body_bytes"] or digest != tower["body_sha256"]:
        raise SystemExit("the Nano vision tower block differs from the recorded one")
    golden = here / "nemochonk-vision-v15.bin"
    if arguments.write:
        golden.write_bytes(block)
    elif golden.read_bytes() != block:
        raise SystemExit("nemochonk-vision-v15.bin differs from the packed block")
    print(f"nemochonk-vision-v15 bytes={len(block)} sha256={digest}")
    routed = data["routed_moe_v6"]
    block = struct.pack("<11I", *routed["words_before_scale"])
    block += struct.pack("<f", routed["routed_scale"])
    block += struct.pack("<8I", *routed["words_after_scale"])
    digest = hashlib.sha256(block).hexdigest()
    if "body_sha256" not in routed:
        if not arguments.write:
            raise SystemExit("the routed block has no recorded digest; run with --write")
        routed["body_bytes"] = len(block)
        routed["body_sha256"] = digest
    if len(block) != routed["body_bytes"] or digest != routed["body_sha256"]:
        raise SystemExit("the routed block differs from the recorded one")
    golden = here / "olmoe-routed-v6.bin"
    if arguments.write:
        golden.write_bytes(block)
    elif golden.read_bytes() != block:
        raise SystemExit("olmoe-routed-v6.bin differs from the packed block")
    print(f"olmoe-routed-v6 bytes={len(block)} sha256={digest}")
    audio = data["qwen3_asr_v7"]
    block = struct.pack("<13I", *audio["fields"])
    block += struct.pack("<f", audio["floats"][0])
    digest = hashlib.sha256(block).hexdigest()
    if "body_sha256" not in audio:
        if not arguments.write:
            raise SystemExit("the Qwen3-ASR audio block has no recorded digest; run with --write")
        audio["body_bytes"] = len(block)
        audio["body_sha256"] = digest
    if len(block) != audio["body_bytes"] or digest != audio["body_sha256"]:
        raise SystemExit("the Qwen3-ASR audio block differs from the recorded one")
    golden = here / "qwen3-asr-audio-v7.bin"
    if arguments.write:
        golden.write_bytes(block)
    elif golden.read_bytes() != block:
        raise SystemExit("qwen3-asr-audio-v7.bin differs from the packed block")
    print(f"qwen3-asr-audio-v7 bytes={len(block)} sha256={digest}")
    stream = data["qwen4_exp_stream_v8"]
    block = stream_block(stream)
    digest = hashlib.sha256(block).hexdigest()
    if "body_sha256" not in stream:
        if not arguments.write:
            raise SystemExit("the qwen4-exp stream block has no recorded digest; run with --write")
        stream["body_bytes"] = len(block)
        stream["body_sha256"] = digest
    if len(block) != stream["body_bytes"] or digest != stream["body_sha256"]:
        raise SystemExit("the qwen4-exp stream block differs from the recorded one")
    golden = here / "qwen4-exp-stream-v8.bin"
    if arguments.write:
        golden.write_bytes(block)
    elif golden.read_bytes() != block:
        raise SystemExit("qwen4-exp-stream-v8.bin differs from the packed block")
    print(f"qwen4-exp-stream-v8 bytes={len(block)} sha256={digest}")
    post_norm = data["post_norm_v9"]
    block = struct.pack("<6I", *post_norm["fields"])
    block += struct.pack("<f", post_norm["epsilon"])
    block += struct.pack("<I", post_norm["classes"])
    digest = hashlib.sha256(block).hexdigest()
    if "body_sha256" not in post_norm:
        if not arguments.write:
            raise SystemExit("the post-norm block has no recorded digest; run with --write")
        post_norm["body_bytes"] = len(block)
        post_norm["body_sha256"] = digest
    if len(block) != post_norm["body_bytes"] or digest != post_norm["body_sha256"]:
        raise SystemExit("the post-norm block differs from the recorded one")
    golden = here / "post-norm-v9.bin"
    if arguments.write:
        golden.write_bytes(block)
    elif golden.read_bytes() != block:
        raise SystemExit("post-norm-v9.bin differs from the packed block")
    print(f"post-norm-v9 bytes={len(block)} sha256={digest}")
    gemma = data["gemma4_text_v10"]
    block = gemma4_block(gemma)
    digest = hashlib.sha256(block).hexdigest()
    if "body_sha256" not in gemma:
        if not arguments.write:
            raise SystemExit("the Gemma 4 text block has no recorded digest; run with --write")
        gemma["body_bytes"] = len(block)
        gemma["body_sha256"] = digest
    if len(block) != gemma["body_bytes"] or digest != gemma["body_sha256"]:
        raise SystemExit("the Gemma 4 text block differs from the recorded one")
    golden = here / "gemma4-text-v10.bin"
    if arguments.write:
        golden.write_bytes(block)
    elif golden.read_bytes() != block:
        raise SystemExit("gemma4-text-v10.bin differs from the packed block")
    print(f"gemma4-text-v10 bytes={len(block)} sha256={digest}")
    vox = data["voxcpm2_v12"]
    block = vox_block(vox)
    digest = hashlib.sha256(block).hexdigest()
    if "body_sha256" not in vox:
        if not arguments.write:
            raise SystemExit("the VoxCPM2 block has no recorded digest; run with --write")
        vox["body_bytes"] = len(block)
        vox["body_sha256"] = digest
    if len(block) != vox["body_bytes"] or digest != vox["body_sha256"]:
        raise SystemExit("the VoxCPM2 block differs from the recorded one")
    golden = here / "voxcpm2-v12.bin"
    if arguments.write:
        golden.write_bytes(block)
    elif golden.read_bytes() != block:
        raise SystemExit("voxcpm2-v12.bin differs from the packed block")
    print(f"voxcpm2-v12 bytes={len(block)} sha256={digest}")
    muse = data["muse_glimmer_text_v13"]
    block = muse_glimmer_block(muse)
    digest = hashlib.sha256(block).hexdigest()
    if "body_sha256" not in muse:
        if not arguments.write:
            raise SystemExit("the Muse Glimmer text block has no recorded digest; run with --write")
        muse["body_bytes"] = len(block)
        muse["body_sha256"] = digest
    if len(block) != muse["body_bytes"] or digest != muse["body_sha256"]:
        raise SystemExit("the Muse Glimmer text block differs from the recorded one")
    golden = here / "muse-glimmer-text-v13.bin"
    if arguments.write:
        golden.write_bytes(block)
    elif golden.read_bytes() != block:
        raise SystemExit("muse-glimmer-text-v13.bin differs from the packed block")
    print(f"muse-glimmer-text-v13 bytes={len(block)} sha256={digest}")
    if arguments.write:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
