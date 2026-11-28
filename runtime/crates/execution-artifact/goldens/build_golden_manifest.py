# =============================================================================
# File: build_golden_manifest.py
# Description: Builds an ADR-0012 golden manifest without using the Rust codec.
# Example: python3 build_golden_manifest.py
# =============================================================================

"""Build the ADR-0012 golden manifest without using the Rust codec."""

from hashlib import sha256
from pathlib import Path
from struct import pack

HERE = Path(__file__).resolve().parent
TRANSCRIPT_DOMAIN = b"tentaforge-execution-manifest/1"
REGION_DOMAIN = b"tentaforge-execution-region/1"
SCHEDULE_DOMAIN = b"tentaforge-execution-schedule/1"


def hash_repr(schema: str, digest: bytes, version: int = 1) -> bytes:
    name = schema.encode("ascii")
    assert len(name) <= 32 and len(digest) == 32
    return digest + name.ljust(32, b"\0") + pack("<II", version, len(name))


def labeled_hash(schema: str, label: bytes) -> bytes:
    return hash_repr(schema, sha256(label).digest())


def text16(value: str) -> bytes:
    data = value.encode("utf-8")
    return pack("<H", len(data)) + data


profile_name = b"dense-v1"
profile = profile_name.ljust(32, b"\0") + pack("<II", len(profile_name), 1)
profile += labeled_hash("profile-body", b"profile-body")
profile += labeled_hash("profile-schema", b"profile-schema")

span_hash = labeled_hash("tentaforge-model-span", b"ABCDEFGH")
tensor_hash = labeled_hash("tentaforge-model-tensor", b"ABCD")
section_hash = labeled_hash("tentaforge-model-section", b"EFGH")

span = pack("<IIQQQ", 0, 0, 0, 8, 4) + span_hash
tensor = pack("<I", 0) + text16("weight") + pack("<H", 1) + pack("<Q", 1)
tensor += pack("<IIQQQ", 0, 0, 0, 4, 4) + tensor_hash + text16("golden")
section = pack("<IIQQQ", 0, 0, 4, 4, 4) + section_hash

region_fields = pack("<IIIII", 0, 0, 0, 1, 0)
region_digest = sha256(REGION_DOMAIN + region_fields + section_hash).digest()
region_hash = hash_repr("tentaforge-execution-region", region_digest)
region = region_fields + region_hash

schedule_fields = pack("<I", 0)
schedule_digest = sha256(SCHEDULE_DOMAIN + schedule_fields + region_hash).digest()
schedule_hash = hash_repr("tentaforge-execution-schedule", schedule_digest)

body = TRANSCRIPT_DOMAIN + b"TFA-MAN1" + pack("<I", 1) + profile
body += labeled_hash("model-snapshot", b"model-snapshot")
body += text16("binding") + pack("<I", 1)
body += labeled_hash("binding-schema", b"binding-schema")
body += schedule_fields + schedule_hash + pack("<IIII", 1, 1, 1, 1)
body += span + tensor + section + region

(HERE / "golden-manifest-v1.bin").write_bytes(body)
(HERE / "golden-manifest-v1.hex").write_text(body.hex() + "\n", encoding="ascii")
(HERE / "golden-manifest-v1.hashes.txt").write_text(
    "region_sha256=" + region_digest.hex() + "\n"
    "schedule_sha256=" + schedule_digest.hex() + "\n"
    "manifest_sha256=" + sha256(body).hexdigest() + "\n"
    "manifest_bytes=" + str(len(body)) + "\n",
    encoding="ascii",
)
