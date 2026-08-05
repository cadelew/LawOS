#!/usr/bin/env python3
"""Build and benchmark Q4_K Metal occupancy variants in the real runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


EXPECTED_SYS_VERSION = "0.1.153"
DEFAULT_VARIANTS = "baseline,q4_r1_s2,q4_r1_s4,q4_r2_s4,q4_r4_s2"


@dataclass(frozen=True)
class Variant:
    name: str
    q4_rows_per_simdgroup: int
    q4_simdgroups_per_threadgroup: int
    kernel_patch: str = "occupancy"


@dataclass(frozen=True)
class GeneratedCandidate:
    variant: Variant
    metal_impl_path: Path
    metal_impl_sha256: str


VARIANTS = {
    variant.name: variant
    for variant in (
        Variant("baseline", 2, 2),
        Variant("q4_r1_s2", 1, 2),
        Variant("q4_r1_s4", 1, 4),
        Variant("q4_r2_s1", 2, 1),
        Variant("q4_r2_s4", 2, 4),
        Variant("q4_r4_s1", 4, 1),
        Variant("q4_r4_s2", 4, 2),
        Variant("q4_vector_unpack", 2, 2, "vector_unpack"),
        Variant("q4_packed_scalar", 4, 1, "packed_scalar"),
        Variant("q4_forced_row_unroll", 4, 1, "row_unroll"),
        Variant("q4_q_load_cache", 4, 1, "q_load_cache"),
        Variant("q4_direct_scales", 4, 1, "direct_scales"),
        Variant("q4_row_unroll_q_load", 4, 1, "row_unroll_q_load"),
        Variant("q4_row_unroll_direct_scales", 4, 1, "row_unroll_direct_scales"),
        Variant("q4_repacked_scales", 2, 2, "repacked_scales"),
        Variant("q4_contiguous_repack", 2, 2, "contiguous_repack"),
        Variant("q4_contiguous_aligned", 2, 2, "contiguous_aligned"),
    )
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--variants", default=DEFAULT_VARIANTS)
    parser.add_argument("--prompt-tokens", type=int, default=64)
    parser.add_argument("--decode-tokens", type=int, default=32)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument(
        "--pairs",
        type=int,
        default=10,
        help="measured AB/BA pairs in --paired-candidate mode",
    )
    parser.add_argument("--verification-tokens", type=int, default=8)
    parser.add_argument("--run-name", default="sweep")
    parser.add_argument(
        "--paired-candidate",
        help="build baseline and this candidate into one AB/BA comparison binary",
    )
    parser.add_argument(
        "--paired-candidate-spec",
        type=Path,
        help="JSON Variant spec for a controller-generated paired candidate",
    )
    parser.add_argument(
        "--paired-generated-candidate-spec",
        type=Path,
        help="constrained JSON spec containing a generated Metal implementation",
    )
    parser.add_argument("--skip-model-hash", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def run(command: list[str], *, cwd: Path, log: Path | None = None) -> None:
    printable = " ".join(command)
    print(f"+ {printable}", flush=True)
    if log is None:
        subprocess.run(command, cwd=cwd, check=True)
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as output:
        subprocess.run(command, cwd=cwd, check=True, stdout=output, stderr=subprocess.STDOUT)


def cargo_metadata(repo: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [
            "cargo",
            "metadata",
            "--format-version",
            "1",
            "--locked",
            "--offline",
            "--filter-platform",
            "aarch64-apple-darwin",
        ],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout)


def sys_source(metadata: dict[str, Any]) -> Path:
    matches = [
        package
        for package in metadata["packages"]
        if package["name"] == "llama-cpp-sys-2"
        and package["version"] == EXPECTED_SYS_VERSION
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"expected one llama-cpp-sys-2 {EXPECTED_SYS_VERSION} package, got {len(matches)}"
        )
    return Path(matches[0]["manifest_path"]).resolve().parent


def replace_define(text: str, name: str, value: int) -> str:
    pattern = re.compile(rf"^#define {re.escape(name)} \d+$", re.MULTILINE)
    changed, count = pattern.subn(f"#define {name} {value}", text)
    if count != 1:
        raise RuntimeError(f"expected exactly one {name} definition, found {count}")
    return changed


def patch_variant(header: Path, pristine: str, variant: Variant) -> tuple[str, bool]:
    text = pristine
    text = replace_define(text, "N_R0_Q4_K", variant.q4_rows_per_simdgroup)
    text = replace_define(
        text,
        "N_SG_Q4_K",
        variant.q4_simdgroups_per_threadgroup,
    )
    changed = not header.exists() or header.read_text(encoding="utf-8") != text
    if changed:
        header.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode()).hexdigest(), changed


def replace_once(text: str, old: str, new: str, *, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"expected exactly one {label}, found {count}")
    return text.replace(old, new, 1)


def load_candidate_spec(path: Path) -> Variant:
    """Load a constrained candidate emitted by the optimizer controller."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "name",
        "q4_rows_per_simdgroup",
        "q4_simdgroups_per_threadgroup",
        "kernel_patch",
    }
    if set(payload) != expected:
        raise ValueError(
            "candidate spec keys must be exactly: " + ", ".join(sorted(expected))
        )
    variant = Variant(**payload)
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", variant.name):
        raise ValueError("candidate name must contain only lowercase letters, digits, _ or -")
    if variant.name == "baseline":
        raise ValueError("candidate name must not be baseline")
    if variant.q4_rows_per_simdgroup not in (1, 2, 4):
        raise ValueError("candidate rows per SIMD group must be 1, 2, or 4")
    if variant.q4_simdgroups_per_threadgroup not in (1, 2, 4):
        raise ValueError("candidate SIMD groups must be 1, 2, or 4")
    allowed_patches = {item.kernel_patch for item in VARIANTS.values()}
    if variant.kernel_patch not in allowed_patches:
        raise ValueError(f"unsupported kernel patch: {variant.kernel_patch}")
    return variant


def validate_generated_impl(text: str) -> None:
    """Reject generated Metal that escapes the candidate helper boundary."""
    if not text or len(text.encode("utf-8")) > 64 * 1024:
        raise ValueError("generated Metal implementation must be 1 to 65536 bytes")
    expected_prefix = """template<int nr0, typename args_t>
void kernel_mul_mv_q4_K_f32_generated_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
"""
    if not text.startswith(expected_prefix):
        raise ValueError("generated Metal must use the exact candidate helper signature")
    if text.count("kernel_mul_mv_q4_K_f32_generated_impl") != 1:
        raise ValueError("generated Metal must define exactly one candidate helper")
    forbidden = (
        "[[host_name",
        "kernel void",
        "#include",
        "#define",
        "#pragma",
        "extern ",
        "__asm",
        "asm(",
        "while (",
        "while(",
        "goto ",
        "return;",
        "discard_fragment",
        "threadgroup_barrier",
        "simdgroup_barrier",
        "atomic_",
        "for (;;)",
        "for(;;)",
    )
    found = [token for token in forbidden if token in text]
    if found:
        raise ValueError("generated Metal contains forbidden tokens: " + ", ".join(found))
    depth = 0
    for character in text:
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth < 0:
                raise ValueError("generated Metal has unbalanced braces")
    if depth != 0 or not text.rstrip().endswith("}"):
        raise ValueError("generated Metal has unbalanced braces")
    required_anchors = (
        "const int first_row = (r0 * NSG + sgitg) * nr0;",
        "device const block_q4_K * x = (device const block_q4_K *) (src0 + offset0);",
        "device const float      * y = (device const float      *) (src1 + offset1);",
        "device float * dst_f32 = (device float *) dst + (int64_t)im*args.ne0*args.ne1 + (int64_t)r1*args.ne0;",
        "for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row)",
        "dst_f32[first_row + row] = sum_all;",
    )
    missing = [anchor for anchor in required_anchors if text.count(anchor) != 1]
    if missing:
        raise ValueError("generated Metal changed required output or bounds anchors")
    if len(re.findall(r"\bdst\b", text)) != 2 or text.count("dst_f32") != 2:
        raise ValueError("generated Metal may only use the canonical bounded output pointer")


def load_generated_candidate_spec(path: Path, repo: Path) -> GeneratedCandidate:
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "name",
        "q4_rows_per_simdgroup",
        "q4_simdgroups_per_threadgroup",
        "kernel_patch",
        "metal_impl_path",
        "metal_impl_sha256",
    }
    if set(payload) != expected:
        raise ValueError(
            "generated candidate spec keys must be exactly: "
            + ", ".join(sorted(expected))
        )
    if payload["kernel_patch"] != "generated":
        raise ValueError("generated candidate kernel_patch must be generated")
    variant = Variant(
        str(payload["name"]),
        int(payload["q4_rows_per_simdgroup"]),
        int(payload["q4_simdgroups_per_threadgroup"]),
        "generated",
    )
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", variant.name):
        raise ValueError("generated candidate name is invalid")
    if variant.name == "baseline":
        raise ValueError("generated candidate name must not be baseline")
    if variant.q4_rows_per_simdgroup not in (1, 2, 4):
        raise ValueError("generated candidate rows must be 1, 2, or 4")
    if variant.q4_simdgroups_per_threadgroup not in (1, 2, 4):
        raise ValueError("generated candidate SIMD groups must be 1, 2, or 4")
    impl_path = Path(str(payload["metal_impl_path"]))
    if not impl_path.is_absolute():
        impl_path = repo / impl_path
    impl_path = impl_path.resolve()
    allowed_root = (repo / "artifacts/build/q4-k-gemv/evolution").resolve()
    if allowed_root not in impl_path.parents:
        raise ValueError("generated Metal path must remain inside the evolution build root")
    text = impl_path.read_text(encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if digest != payload["metal_impl_sha256"]:
        raise ValueError("generated Metal SHA-256 does not match the candidate spec")
    validate_generated_impl(text)
    return GeneratedCandidate(variant, impl_path, digest)


def expand_q4_k_scales(packed: bytes) -> bytes:
    """Expand the 12-byte Q4_K scale/min field into the Metal access order."""
    if len(packed) != 12:
        raise ValueError(f"Q4_K scale field must be 12 bytes, got {len(packed)}")

    scales: list[int] = []
    mins: list[int] = []
    for index in range(8):
        if index < 4:
            scales.append(packed[index] & 0x3F)
            mins.append(packed[index + 4] & 0x3F)
        else:
            scales.append(
                (packed[index + 4] & 0x0F)
                | ((packed[index - 4] & 0xC0) >> 2)
            )
            mins.append(
                (packed[index + 4] >> 4) | ((packed[index] & 0xC0) >> 2)
            )

    expanded = bytearray()
    for iq in range(2):
        low = 2 * iq
        high = low + 4
        expanded.extend(
            (
                scales[low],
                scales[low + 1],
                mins[low],
                mins[low + 1],
                scales[high],
                scales[high + 1],
                mins[high],
                mins[high + 1],
            )
        )
    return bytes(expanded)


def repack_q4_k_block(block: bytes) -> bytes:
    """Convert one pinned 144-byte Q4_K block to the contiguous 148-byte form."""
    if len(block) != 144:
        raise ValueError(f"Q4_K block must be 144 bytes, got {len(block)}")
    return block[:4] + expand_q4_k_scales(block[4:16]) + block[16:]


def repack_q4_k_grouped(data: bytes) -> bytes:
    """Pack Q4_K blocks in aligned groups of four metadata and weight regions."""
    if len(data) % 144 != 0:
        raise ValueError("grouped Q4_K input must contain complete 144-byte blocks")
    nblocks = len(data) // 144
    output = bytearray(((nblocks + 3) // 4) * 592)
    for index in range(nblocks):
        block = repack_q4_k_block(data[index * 144 : (index + 1) * 144])
        group = index // 4
        lane = index % 4
        output[group * 592 + lane * 20 : group * 592 + (lane + 1) * 20] = block[:20]
        weights = group * 592 + 80 + lane * 128
        output[weights : weights + 128] = block[20:]
    return bytes(output)


def patch_repacked_q4_support(
    source: Path,
    sys_copy: Path,
    *,
    layout: str,
) -> None:
    """Add a lazy Q4_K repack cache and candidate-only Metal binding."""
    if layout not in ("sidecar", "contiguous", "grouped"):
        raise ValueError(f"unknown Q4_K repack layout: {layout}")
    relative_header = "llama.cpp/ggml/src/ggml-metal/ggml-metal-device.h"
    header = (source / relative_header).read_text(encoding="utf-8")
    header = replace_once(
        header,
        "struct ggml_metal_buffer_id ggml_metal_buffer_get_id(ggml_metal_buffer_t buf, const struct ggml_tensor * t);\n",
        "struct ggml_metal_buffer_id ggml_metal_buffer_get_id(ggml_metal_buffer_t buf, const struct ggml_tensor * t);\n"
        "struct ggml_metal_buffer_id ggml_metal_buffer_get_q4_k_repacked(ggml_metal_buffer_t buf, const struct ggml_tensor * t);\n",
        label="Metal buffer-id declaration",
    )
    (sys_copy / relative_header).write_text(header, encoding="utf-8")

    relative_device = "llama.cpp/ggml/src/ggml-metal/ggml-metal-device.m"
    device = (source / relative_device).read_text(encoding="utf-8")
    cache_struct = """struct lawos_q4_k_repacked_buffer {
    const void * tensor_data;
    size_t tensor_size;
    id<MTLBuffer> metal;
    struct lawos_q4_k_repacked_buffer * next;
};

"""
    device = replace_once(
        device,
        "struct ggml_metal_buffer {\n",
        cache_struct + "struct ggml_metal_buffer {\n",
        label="Metal buffer struct",
    )
    device = replace_once(
        device,
        "    struct ggml_metal_buffer_wrapper buffers[GGML_METAL_MAX_BUFFERS];\n",
        "    struct ggml_metal_buffer_wrapper buffers[GGML_METAL_MAX_BUFFERS];\n\n"
        "    struct lawos_q4_k_repacked_buffer * lawos_q4_k_repacked;\n",
        label="Metal buffer wrappers field",
    )
    free_anchor = """    for (int i = 0; i < buf->n_buffers; i++) {
        [buf->buffers[i].metal release];
    }

"""
    free_cache = free_anchor + """    struct lawos_q4_k_repacked_buffer * repacked = buf->lawos_q4_k_repacked;
    while (repacked != NULL) {
        struct lawos_q4_k_repacked_buffer * next = repacked->next;
        [repacked->metal release];
        free(repacked);
        repacked = next;
    }

"""
    device = replace_once(
        device,
        free_anchor,
        free_cache,
        label="Metal buffer release loop",
    )
    cache_function = r'''struct ggml_metal_buffer_id ggml_metal_buffer_get_q4_k_repacked(ggml_metal_buffer_t buf, const struct ggml_tensor * t) {
    struct ggml_metal_buffer_id res = { nil, 0 };

    GGML_ASSERT(t->type == GGML_TYPE_Q4_K);
    GGML_ASSERT(buf->is_shared);

    const size_t tensor_size = ggml_nbytes(t);
    for (struct lawos_q4_k_repacked_buffer * cached = buf->lawos_q4_k_repacked;
         cached != NULL;
         cached = cached->next) {
        if (cached->tensor_data == t->data && cached->tensor_size == tensor_size) {
            res.metal = cached->metal;
            return res;
        }
    }

    // Pinned llama.cpp Q4_K source layout: fp16 d/dmin, 12 packed
    // scale/min bytes, then 128 nibble bytes.
    const size_t block_size = ggml_type_size(GGML_TYPE_Q4_K);
    GGML_ASSERT(block_size == 144);
    GGML_ASSERT(tensor_size % block_size == 0);
    const size_t nblocks = tensor_size / block_size;
    const bool full_blocks = LAWOS_FULL_BLOCKS;
    const bool grouped_blocks = LAWOS_GROUPED_BLOCKS;
    const size_t repacked_block_size = full_blocks ? 148 : 16;
    const size_t repacked_size = grouped_blocks
        ? ((nblocks + 3) / 4) * 592
        : nblocks * repacked_block_size;

    id<MTLBuffer> metal = [buf->dev->mtl_device newBufferWithLength:repacked_size
                                                            options:MTLResourceStorageModeShared];
    GGML_ASSERT(metal != nil);

    const uint8_t * src = (const uint8_t *) t->data;
    uint8_t * dst = (uint8_t *) [metal contents];
    for (size_t block = 0; block < nblocks; ++block) {
        const uint8_t * src_block = src + block * block_size;
        const size_t group = block / 4;
        const size_t lane = block % 4;
        uint8_t * dst_block = grouped_blocks
            ? dst + group * 592 + lane * 20
            : dst + block * repacked_block_size;
        if (full_blocks) {
            memcpy(dst_block, src_block, 4);
        }
        if (grouped_blocks) {
            memcpy(dst_block, src_block, 4);
        }

        const uint8_t * packed = src_block + 4;
        uint8_t scales[8];
        uint8_t mins[8];
        for (int index = 0; index < 8; ++index) {
            if (index < 4) {
                scales[index] = packed[index] & 0x3f;
                mins[index] = packed[index + 4] & 0x3f;
            } else {
                scales[index] = (packed[index + 4] & 0x0f) | ((packed[index - 4] & 0xc0) >> 2);
                mins[index] = (packed[index + 4] >> 4) | ((packed[index] & 0xc0) >> 2);
            }
        }
        uint8_t * expanded = dst_block + ((full_blocks || grouped_blocks) ? 4 : 0);
        for (int iq = 0; iq < 2; ++iq) {
            const int low = 2 * iq;
            const int high = low + 4;
            uint8_t * out = expanded + iq * 8;
            out[0] = scales[low + 0];
            out[1] = scales[low + 1];
            out[2] = mins[low + 0];
            out[3] = mins[low + 1];
            out[4] = scales[high + 0];
            out[5] = scales[high + 1];
            out[6] = mins[high + 0];
            out[7] = mins[high + 1];
        }
        if (full_blocks) {
            memcpy(dst_block + 20, src_block + 16, 128);
        }
        if (grouped_blocks) {
            memcpy(dst + group * 592 + 80 + lane * 128, src_block + 16, 128);
        }
    }

    struct lawos_q4_k_repacked_buffer * cached = calloc(1, sizeof(*cached));
    GGML_ASSERT(cached != NULL);
    cached->tensor_data = t->data;
    cached->tensor_size = tensor_size;
    cached->metal = metal;
    cached->next = buf->lawos_q4_k_repacked;
    buf->lawos_q4_k_repacked = cached;

    if (buf->rset != nil) {
        [buf->rset addAllocation:metal];
        [buf->rset commit];
        [buf->rset requestResidency];
    }

    res.metal = metal;
    return res;
}

'''
    cache_function = cache_function.replace(
        "LAWOS_FULL_BLOCKS",
        "true" if layout == "contiguous" else "false",
    ).replace(
        "LAWOS_GROUPED_BLOCKS",
        "true" if layout == "grouped" else "false",
    )
    device = replace_once(
        device,
        "struct ggml_metal_buffer_id ggml_metal_buffer_get_id(ggml_metal_buffer_t buf, const struct ggml_tensor * t) {\n",
        cache_function
        + "struct ggml_metal_buffer_id ggml_metal_buffer_get_id(ggml_metal_buffer_t buf, const struct ggml_tensor * t) {\n",
        label="Metal buffer-id implementation",
    )
    (sys_copy / relative_device).write_text(device, encoding="utf-8")

    relative_ops = "llama.cpp/ggml/src/ggml-metal/ggml-metal-ops.cpp"
    ops = (source / relative_ops).read_text(encoding="utf-8")
    ops = replace_once(
        ops,
        "#include <cmath>\n",
        "#include <cmath>\n\n"
        'extern "C" bool lawos_q4_k_experiment_candidate_enabled();\n',
        label="Metal ops includes",
    )
    scale_helper = """static ggml_metal_buffer_id lawos_q4_k_get_repacked(const ggml_tensor * t) {
    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t) buffer->context;
    return ggml_metal_buffer_get_q4_k_repacked(ctx, t);
}

"""
    ops = replace_once(
        ops,
        "struct ggml_metal_op {\n",
        scale_helper + "struct ggml_metal_op {\n",
        label="Metal op struct",
    )
    binding_anchor = """        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
"""
    candidate_binding = """        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);
        if (op->src[0]->type == GGML_TYPE_Q4_K && lawos_q4_k_experiment_candidate_enabled()) {
            ggml_metal_encoder_set_buffer(enc, lawos_q4_k_get_repacked(op->src[0]), 4);
        }

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
"""
    function_start = ops.index("int ggml_metal_op_mul_mat(")
    function_end = ops.index(
        "size_t ggml_metal_op_mul_mat_id_extra_tpe(",
        function_start,
    )
    mul_mat = ops[function_start:function_end]
    binding_count = mul_mat.count(binding_anchor)
    if binding_count < 1 or binding_count > 2:
        raise RuntimeError(
            "expected one or two compatible buffer bindings in mul_mat, "
            f"found {binding_count}"
        )
    binding_position = mul_mat.rfind(binding_anchor)
    mul_mat = (
        mul_mat[:binding_position]
        + candidate_binding
        + mul_mat[binding_position + len(binding_anchor) :]
    )
    ops = ops[:function_start] + mul_mat + ops[function_end:]
    (sys_copy / relative_ops).write_text(ops, encoding="utf-8")


def patch_paired_variant(
    source: Path,
    sys_copy: Path,
    variant: Variant,
    generated_impl: str | None = None,
) -> None:
    """Embed baseline and candidate Q4_K entry points with runtime dispatch."""
    source_metal = source / "llama.cpp/ggml/src/ggml-metal/ggml-metal.metal"
    target_metal = sys_copy / "llama.cpp/ggml/src/ggml-metal/ggml-metal.metal"
    metal = source_metal.read_text(encoding="utf-8")
    entry_pattern = re.compile(
        r'\[\[host_name\("kernel_mul_mv_q4_K_f32"\)\]\]\n'
        r"kernel void kernel_mul_mv_q4_K_f32\(.*?\n}\n",
        re.DOTALL,
    )
    matches = entry_pattern.findall(metal)
    if len(matches) != 1:
        raise RuntimeError(
            f"expected one Q4_K Metal entry point, found {len(matches)}"
        )
    baseline_entry = matches[0]
    candidate_impl_name = "kernel_mul_mv_q4_K_f32_impl"
    if variant.kernel_patch in (
        "generated",
        "vector_unpack",
        "packed_scalar",
        "row_unroll",
        "q_load_cache",
        "direct_scales",
        "row_unroll_q_load",
        "row_unroll_direct_scales",
        "repacked_scales",
        "contiguous_repack",
        "contiguous_aligned",
    ):
        impl_pattern = re.compile(
            r"template<int nr0, typename args_t>\n"
            r"void kernel_mul_mv_q4_K_f32_impl\(.*?(?="
            r'\[\[host_name\("kernel_mul_mv_q4_K_f32"\)\]\])',
            re.DOTALL,
        )
        impl_matches = impl_pattern.findall(metal)
        if len(impl_matches) != 1:
            raise RuntimeError(
                f"expected one Q4_K Metal implementation, found {len(impl_matches)}"
            )
        baseline_impl = impl_matches[0]
        candidate_impl_names = {
            "generated": "kernel_mul_mv_q4_K_f32_generated_impl",
            "vector_unpack": "kernel_mul_mv_q4_K_f32_vector_unpack_impl",
            "packed_scalar": "kernel_mul_mv_q4_K_f32_packed_scalar_impl",
            "row_unroll": "kernel_mul_mv_q4_K_f32_row_unroll_impl",
            "q_load_cache": "kernel_mul_mv_q4_K_f32_q_load_cache_impl",
            "direct_scales": "kernel_mul_mv_q4_K_f32_direct_scales_impl",
            "row_unroll_q_load": "kernel_mul_mv_q4_K_f32_row_unroll_q_load_impl",
            "row_unroll_direct_scales": "kernel_mul_mv_q4_K_f32_row_unroll_direct_scales_impl",
            "repacked_scales": "kernel_mul_mv_q4_K_f32_repacked_scales_impl",
            "contiguous_repack": "kernel_mul_mv_q4_K_f32_contiguous_repack_impl",
            "contiguous_aligned": "kernel_mul_mv_q4_K_f32_contiguous_aligned_impl",
        }
        candidate_impl_name = candidate_impl_names[variant.kernel_patch]
        if variant.kernel_patch == "generated":
            if generated_impl is None:
                raise ValueError("generated kernel patch requires a Metal implementation")
            validate_generated_impl(generated_impl)
            vector_impl = generated_impl.rstrip() + "\n\n"
        else:
            if generated_impl is not None:
                raise ValueError("generated Metal is only valid for the generated patch")
            vector_impl = baseline_impl.replace(
                "kernel_mul_mv_q4_K_f32_impl(",
                f"{candidate_impl_name}(",
                1,
            )
        scalar_accumulation = """            FOR_UNROLL (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2*i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2*i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2*i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2*i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2*i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2*i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2*i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2*i + 9] * (q2[i] & 0xF000);
            }
"""
        vector_accumulation = """            const ushort4 packed1 = *((device const ushort4 *)q1);
            const ushort4 packed2 = *((device const ushort4 *)q2);

            acc1[0] = dot(float4(yl[0], yl[2], yl[4], yl[6]),
                          float4(packed1 & ushort4(0x000F)));
            acc1[1] = dot(float4(yl[1], yl[3], yl[5], yl[7]),
                          float4(packed1 & ushort4(0x0F00)));
            acc1[2] = dot(float4(yl[8], yl[10], yl[12], yl[14]),
                          float4(packed1 & ushort4(0x00F0)));
            acc1[3] = dot(float4(yl[9], yl[11], yl[13], yl[15]),
                          float4(packed1 & ushort4(0xF000)));
            acc2[0] = dot(float4(yh[0], yh[2], yh[4], yh[6]),
                          float4(packed2 & ushort4(0x000F)));
            acc2[1] = dot(float4(yh[1], yh[3], yh[5], yh[7]),
                          float4(packed2 & ushort4(0x0F00)));
            acc2[2] = dot(float4(yh[8], yh[10], yh[12], yh[14]),
                          float4(packed2 & ushort4(0x00F0)));
            acc2[3] = dot(float4(yh[9], yh[11], yh[13], yh[15]),
                          float4(packed2 & ushort4(0xF000)));
"""
        packed_scalar_accumulation = """            device const uchar * qbytes1 = (device const uchar *)q1;
            device const uchar * qbytes2 = (device const uchar *)q2;

            FOR_UNROLL (short i = 0; i < 4; ++i) {
                const uchar2 packed1 = *((device const uchar2 *)(qbytes1 + 2*i));
                const uchar2 packed2 = *((device const uchar2 *)(qbytes2 + 2*i));
                const uchar2 low1 = packed1 & uchar2(0x0F);
                const uchar2 high1 = packed1 >> 4;
                const uchar2 low2 = packed2 & uchar2(0x0F);
                const uchar2 high2 = packed2 >> 4;

                acc1[0] += yl[2*i + 0] * float(low1[0]);
                acc1[1] += yl[2*i + 1] * float(low1[1]);
                acc1[2] += yl[2*i + 8] * float(high1[0]);
                acc1[3] += yl[2*i + 9] * float(high1[1]);
                acc2[0] += yh[2*i + 0] * float(low2[0]);
                acc2[1] += yh[2*i + 1] * float(low2[1]);
                acc2[2] += yh[2*i + 8] * float(high2[0]);
                acc2[3] += yh[2*i + 9] * float(high2[1]);
            }
"""
        cached_q_accumulation = """            FOR_UNROLL (short i = 0; i < 4; ++i) {
                const uint16_t packed1 = q1[i];
                const uint16_t packed2 = q2[i];
                acc1[0] += yl[2*i + 0] * (packed1 & 0x000F);
                acc1[1] += yl[2*i + 1] * (packed1 & 0x0F00);
                acc1[2] += yl[2*i + 8] * (packed1 & 0x00F0);
                acc1[3] += yl[2*i + 9] * (packed1 & 0xF000);
                acc2[0] += yh[2*i + 0] * (packed2 & 0x000F);
                acc2[1] += yh[2*i + 1] * (packed2 & 0x0F00);
                acc2[2] += yh[2*i + 8] * (packed2 & 0x00F0);
                acc2[3] += yh[2*i + 9] * (packed2 & 0xF000);
            }
"""
        scaled_accumulation = """            sumf[row] += dh[0] * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                                  (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                                  (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                                  (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
"""
        nibble_accumulation = """            sumf[row] += dh[0] * ((acc1[0] + acc1[1]) * sc8[0] +
                                  (acc1[2] + acc1[3]) * sc8[1] +
                                  (acc2[0] + acc2[1]) * sc8[4] +
                                  (acc2[2] + acc2[3]) * sc8[5]) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
"""
        scale_scratch = """    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

"""
        packed_scale_unpack = """            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

"""
        direct_scale_unpack = """            const uint16_t packed_scales0 = sc[0];
            const uint16_t packed_mins0 = sc[2];
            const uint16_t packed_high = sc[4];
            const uint8_t dscale0 = uint8_t(packed_scales0 & 0x003F);
            const uint8_t dscale1 = uint8_t((packed_scales0 >> 8) & 0x003F);
            const uint8_t dmin0 = uint8_t(packed_mins0 & 0x003F);
            const uint8_t dmin1 = uint8_t((packed_mins0 >> 8) & 0x003F);
            const uint8_t dscale2 = uint8_t((packed_high & 0x000F) | ((packed_scales0 & 0x00C0) >> 2));
            const uint8_t dscale3 = uint8_t(((packed_high >> 8) & 0x000F) | ((packed_scales0 >> 10) & 0x0030));
            const uint8_t dmin2 = uint8_t(((packed_high >> 4) & 0x000F) | ((packed_mins0 & 0x00C0) >> 2));
            const uint8_t dmin3 = uint8_t(((packed_high >> 12) & 0x000F) | ((packed_mins0 >> 10) & 0x0030));

"""
        direct_scale_accumulation = """            sumf[row] += dh[0] * ((acc1[0] + 1.f/256.f * acc1[1]) * dscale0 +
                                  (acc1[2] + 1.f/256.f * acc1[3]) * dscale1 * 1.f/16.f +
                                  (acc2[0] + 1.f/256.f * acc2[1]) * dscale2 +
                                  (acc2[2] + 1.f/256.f * acc2[3]) * dscale3 * 1.f/16.f) -
                         dh[1] * (sumy[0] * dmin0 + sumy[1] * dmin1 + sumy[2] * dmin2 + sumy[3] * dmin3);
"""
        if variant.kernel_patch == "generated":
            pass
        elif variant.kernel_patch == "vector_unpack":
            vector_impl = replace_once(
                vector_impl,
                scalar_accumulation,
                vector_accumulation,
                label="Q4_K scalar accumulation loop",
            )
        elif variant.kernel_patch == "packed_scalar":
            vector_impl = replace_once(
                vector_impl,
                scalar_accumulation,
                packed_scalar_accumulation,
                label="Q4_K scalar accumulation loop",
            )
            vector_impl = replace_once(
                vector_impl,
                scaled_accumulation,
                nibble_accumulation,
                label="Q4_K packed-word post-scaling",
            )
        elif variant.kernel_patch in (
            "row_unroll",
            "q_load_cache",
            "direct_scales",
            "row_unroll_q_load",
            "row_unroll_direct_scales",
        ):
            if variant.kernel_patch in (
                "row_unroll",
                "row_unroll_q_load",
                "row_unroll_direct_scales",
            ):
                vector_impl = replace_once(
                    vector_impl,
                    "        for (short row = 0; row < nr0; row++) {\n",
                    "        FOR_UNROLL (short row = 0; row < nr0; row++) {\n",
                    label="Q4_K output-row loop",
                )
            if variant.kernel_patch in ("q_load_cache", "row_unroll_q_load"):
                vector_impl = replace_once(
                    vector_impl,
                    scalar_accumulation,
                    cached_q_accumulation,
                    label="Q4_K cached packed-word loads",
                )
            if variant.kernel_patch in (
                "direct_scales",
                "row_unroll_direct_scales",
            ):
                vector_impl = replace_once(
                    vector_impl,
                    scale_scratch,
                    "",
                    label="Q4_K scale scratch alias",
                )
                vector_impl = replace_once(
                    vector_impl,
                    packed_scale_unpack,
                    direct_scale_unpack,
                    label="Q4_K direct scale extraction",
                )
                vector_impl = replace_once(
                    vector_impl,
                    scaled_accumulation,
                    direct_scale_accumulation,
                    label="Q4_K direct scale accumulation",
                )
        else:
            contiguous = variant.kernel_patch == "contiguous_repack"
            grouped = variant.kernel_patch == "contiguous_aligned"
            buffer_name = (
                "lawos_repacked_q4"
                if contiguous or grouped
                else "lawos_expanded_scales"
            )
            vector_impl = replace_once(
                vector_impl,
                "        device       char * dst,\n        threadgroup  char * shmem,\n",
                "        device       char * dst,\n"
                f"        device const uchar * {buffer_name},\n"
                "        threadgroup  char * shmem,\n",
                label="Q4_K implementation arguments",
            )
            vector_impl = replace_once(
                vector_impl,
                "    constexpr uint16_t kmask1 = 0x3f3f;\n"
                "    constexpr uint16_t kmask2 = 0x0f0f;\n"
                "    constexpr uint16_t kmask3 = 0xc0c0;\n\n",
                "",
                label="Q4_K scale masks",
            )
            vector_impl = replace_once(
                vector_impl,
                "    uint16_t sc16[4];\n"
                "    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;\n\n",
                "",
                label="Q4_K thread scale scratch",
            )
            if contiguous:
                repacked_struct = """typedef struct {
    half d;
    half dmin;
    uchar scales[16];
    uchar qs[QK_K/2];
} block_q4_K_lawos;
static_assert(sizeof(block_q4_K_lawos) == 148, "wrong repacked q4_K block size");

"""
                vector_impl = repacked_struct + vector_impl
                vector_impl = replace_once(
                    vector_impl,
                    "    device const block_q4_K * x = (device const block_q4_K *) (src0 + offset0);\n",
                    "    const uint64_t repacked_offset0 =\n"
                    "        (offset0 / sizeof(block_q4_K)) * sizeof(block_q4_K_lawos);\n"
                    "    const uint64_t repacked_nb01 =\n"
                    "        (args.nb01 / sizeof(block_q4_K)) * sizeof(block_q4_K_lawos);\n"
                    "    device const block_q4_K_lawos * x =\n"
                    "        (device const block_q4_K_lawos *) (lawos_repacked_q4 + repacked_offset0);\n",
                    label="Q4_K source block pointer",
                )
                vector_impl = replace_once(
                    vector_impl,
                    "        device const uint16_t * sc = (device const uint16_t *)x[ib].scales + iq;\n",
                    "        device const uchar * sc8 = x[ib].scales + iq * 8;\n",
                    label="Q4_K packed scale pointer",
                )
            elif grouped:
                vector_impl = replace_once(
                    vector_impl,
                    "    device const block_q4_K * x = (device const block_q4_K *) (src0 + offset0);\n",
                    "    const uint64_t first_block = offset0 / sizeof(block_q4_K);\n"
                    "    const uint64_t row_blocks = args.nb01 / sizeof(block_q4_K);\n",
                    label="Q4_K grouped source pointer",
                )
                vector_impl = replace_once(
                    vector_impl,
                    "        device const uint16_t * sc = (device const uint16_t *)x[ib].scales + iq;\n"
                    "        device const uint16_t * q1 = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;\n"
                    "        device const half     * dh = &x[ib].d;\n\n",
                    "",
                    label="Q4_K grouped block pointers",
                )
                grouped_row_pointers = """        for (short row = 0; row < nr0; row++) {
            const uint64_t block_index = first_block + row * row_blocks + ib;
            const uint64_t group_offset = (block_index / 4) * 592;
            const uint64_t lane = block_index % 4;
            device const uchar * metadata = lawos_repacked_q4 + group_offset + lane * 20;
            device const uint16_t * q1 = (device const uint16_t *)
                (lawos_repacked_q4 + group_offset + 80 + lane * 128) + 16 * iq + 4 * ir;
            device const uchar * sc8 = metadata + 4 + iq * 8;
            device const half * dh = (device const half *)metadata;
"""
                vector_impl = replace_once(
                    vector_impl,
                    "        for (short row = 0; row < nr0; row++) {\n",
                    grouped_row_pointers,
                    label="Q4_K grouped row loop",
                )
            else:
                vector_impl = replace_once(
                    vector_impl,
                    "        device const uint16_t * sc = (device const uint16_t *)x[ib].scales + iq;\n",
                    "        device const uchar * sc8 = lawos_expanded_scales +\n"
                    "            ((offset0 / sizeof(block_q4_K) + ib) * 16) + iq * 8;\n",
                    label="Q4_K packed scale pointer",
                )
            vector_impl = replace_once(
                vector_impl,
                "            sc16[0] = sc[0] & kmask1;\n"
                "            sc16[1] = sc[2] & kmask1;\n"
                "            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);\n"
                "            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);\n\n",
                "",
                label="Q4_K scale unpack",
            )
            if contiguous:
                vector_impl = replace_once(
                    vector_impl,
                    "            q1 += args.nb01/2;\n"
                    "            sc += args.nb01/2;\n"
                    "            dh += args.nb01/2;\n",
                    "            q1 += repacked_nb01/2;\n"
                    "            sc8 += repacked_nb01;\n"
                    "            dh += repacked_nb01/2;\n",
                    label="Q4_K repacked row strides",
                )
            elif grouped:
                vector_impl = replace_once(
                    vector_impl,
                    "            q1 += args.nb01/2;\n"
                    "            sc += args.nb01/2;\n"
                    "            dh += args.nb01/2;\n",
                    "",
                    label="Q4_K grouped pointer strides",
                )
            else:
                vector_impl = replace_once(
                    vector_impl,
                    "            sc += args.nb01/2;\n",
                    "            sc8 += (args.nb01 / sizeof(block_q4_K)) * 16;\n",
                    label="Q4_K scale row stride",
                )
        metal = impl_pattern.sub(
            lambda _: baseline_impl + vector_impl,
            metal,
            count=1,
        )
    elif variant.kernel_patch != "occupancy":
        raise ValueError(f"unknown kernel patch: {variant.kernel_patch}")

    candidate_entry = baseline_entry.replace(
        'host_name("kernel_mul_mv_q4_K_f32")',
        'host_name("kernel_mul_mv_q4_K_f32_lawos_candidate")',
    ).replace(
        "kernel void kernel_mul_mv_q4_K_f32(",
        "kernel void kernel_mul_mv_q4_K_f32_lawos_candidate(",
    ).replace(
        "kernel_mul_mv_q4_K_f32_impl<N_R0_Q4_K,",
        f"{candidate_impl_name}<{variant.q4_rows_per_simdgroup},",
    )
    if variant.kernel_patch in (
        "repacked_scales",
        "contiguous_repack",
        "contiguous_aligned",
    ):
        contiguous = variant.kernel_patch == "contiguous_repack"
        grouped = variant.kernel_patch == "contiguous_aligned"
        buffer_name = (
            "lawos_repacked_q4"
            if contiguous or grouped
            else "lawos_expanded_scales"
        )
        candidate_entry = replace_once(
            candidate_entry,
            "        device       char * dst,\n        uint3  tgpig",
            "        device       char * dst,\n"
            f"        device const uchar * {buffer_name},\n"
            "        uint3  tgpig",
            label="Q4_K candidate entry arguments",
        )
        candidate_entry = replace_once(
            candidate_entry,
            "(args, src0, src1, dst, nullptr,",
            f"(args, src0, src1, dst, {buffer_name}, nullptr,",
            label="Q4_K candidate implementation call",
        )
    metal = entry_pattern.sub(baseline_entry + "\n" + candidate_entry, metal, count=1)
    target_metal.write_text(metal, encoding="utf-8")

    source_device = source / "llama.cpp/ggml/src/ggml-metal/ggml-metal-device.cpp"
    target_device = sys_copy / "llama.cpp/ggml/src/ggml-metal/ggml-metal-device.cpp"
    device = source_device.read_text(encoding="utf-8")
    device = replace_once(
        device,
        "#include <cassert>\n",
        "#include <atomic>\n#include <cassert>\n",
        label="cassert include",
    )
    experiment_switch = (
        "static std::atomic<int> lawos_q4_k_experiment_variant{0};\n\n"
        'extern "C" void lawos_q4_k_set_experiment_variant(int candidate) {\n'
        "    lawos_q4_k_experiment_variant.store(candidate != 0, "
        "std::memory_order_relaxed);\n"
        "}\n\n"
        'extern "C" bool lawos_q4_k_experiment_candidate_enabled() {\n'
        "    return lawos_q4_k_experiment_variant.load("
        "std::memory_order_relaxed) != 0;\n"
        "}\n\n"
    )
    device = replace_once(
        device,
        "struct ggml_metal_device_deleter {\n",
        experiment_switch + "struct ggml_metal_device_deleter {\n",
        label="Metal device declaration",
    )

    function_start = device.index(
        "ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv("
    )
    function_end = device.index(
        "ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_id_map0("
    )
    function = device[function_start:function_end]
    baseline_case = (
        "        case GGML_TYPE_Q4_K:\n"
        "            {\n"
        "                nsg = N_SG_Q4_K;\n"
        "                nr0 = N_R0_Q4_K;\n"
        "            } break;"
    )
    paired_case = (
        "        case GGML_TYPE_Q4_K:\n"
        "            {\n"
        "                if (lawos_q4_k_experiment_variant.load("
        "std::memory_order_relaxed) != 0) {\n"
        f"                    nsg = {variant.q4_simdgroups_per_threadgroup};\n"
        f"                    nr0 = {variant.q4_rows_per_simdgroup};\n"
        '                    suffix = "_lawos_candidate";\n'
        "                } else {\n"
        "                    nsg = N_SG_Q4_K;\n"
        "                    nr0 = N_R0_Q4_K;\n"
        "                }\n"
        "            } break;"
    )
    function = replace_once(
        function,
        baseline_case,
        paired_case,
        label="Q4_K mul_mv dispatch case",
    )
    device = device[:function_start] + function + device[function_end:]
    target_device.write_text(device, encoding="utf-8")

    if variant.kernel_patch in (
        "repacked_scales",
        "contiguous_repack",
        "contiguous_aligned",
    ):
        layout = {
            "repacked_scales": "sidecar",
            "contiguous_repack": "contiguous",
            "contiguous_aligned": "grouped",
        }[variant.kernel_patch]
        patch_repacked_q4_support(
            source,
            sys_copy,
            layout=layout,
        )

    source_header = source / "llama.cpp/ggml/src/ggml-metal/ggml-metal-impl.h"
    target_header = sys_copy / "llama.cpp/ggml/src/ggml-metal/ggml-metal-impl.h"
    baseline = VARIANTS["baseline"]
    patch_variant(
        target_header,
        source_header.read_text(encoding="utf-8"),
        baseline,
    )


def restore_runtime_sources(source: Path, sys_copy: Path) -> bool:
    """Remove paired-harness patches before an ordinary compiled sweep."""
    changed = False
    for relative in (
        "llama.cpp/ggml/src/ggml-metal/ggml-metal.metal",
        "llama.cpp/ggml/src/ggml-metal/ggml-metal-device.cpp",
        "llama.cpp/ggml/src/ggml-metal/ggml-metal-device.h",
        "llama.cpp/ggml/src/ggml-metal/ggml-metal-device.m",
        "llama.cpp/ggml/src/ggml-metal/ggml-metal-ops.cpp",
    ):
        pristine = (source / relative).read_bytes()
        target = sys_copy / relative
        if not target.exists() or target.read_bytes() != pristine:
            target.write_bytes(pristine)
            changed = True
    return changed


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_harness(path: Path, repo: Path, sys_copy: Path) -> Path:
    source_dir = path / "src/bin"
    source_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo / "crates/lawrt-mac/src/bin/profile.rs", source_dir / "profile.rs")
    shutil.copy2(
        repo / "crates/lawrt-mac/src/bin/verify-kernel.rs",
        source_dir / "verify-kernel.rs",
    )
    shutil.copy2(
        repo / "experiments/kernels/q4_k_gemv/compare-kernel.rs",
        source_dir / "compare-kernel.rs",
    )
    manifest = path / "Cargo.toml"
    manifest.write_text(
        "[workspace]\n"
        "\n"
        "[package]\n"
        'name = "lawos-q4-k-gemv-harness"\n'
        'version = "0.1.0"\n'
        'edition = "2024"\n'
        "publish = false\n"
        "\n"
        "[dependencies]\n"
        'anyhow = "1"\n'
        'clap = { version = "4", features = ["derive"] }\n'
        f'lawrt-mac = {{ path = "{repo / "crates/lawrt-mac"}" }}\n'
        'serde = { version = "1", features = ["derive"] }\n'
        'serde_json = "1"\n'
        'sha2 = "0.10"\n'
        "\n"
        "[patch.crates-io]\n"
        f'llama-cpp-sys-2 = {{ path = "{sys_copy}" }}\n',
        encoding="utf-8",
    )
    return manifest


def build_variant(
    repo: Path,
    manifest: Path,
    target: Path,
    binary_dir: Path,
    variant: Variant,
) -> tuple[Path, Path]:
    run(
        [
            "cargo",
            "build",
            "--manifest-path",
            str(manifest),
            "--release",
            "--offline",
            "--bin",
            "profile",
            "--bin",
            "verify-kernel",
        ],
        cwd=repo,
    )
    binary_dir.mkdir(parents=True, exist_ok=True)
    profile = binary_dir / f"profile-{variant.name}"
    verify = binary_dir / f"verify-kernel-{variant.name}"
    shutil.copy2(target / "release/profile", profile)
    shutil.copy2(target / "release/verify-kernel", verify)
    return profile, verify


def build_paired_harness(
    repo: Path,
    manifest: Path,
    target: Path,
    binary_dir: Path,
    variant: Variant,
) -> Path:
    run(
        [
            "cargo",
            "build",
            "--manifest-path",
            str(manifest),
            "--release",
            "--offline",
            "--bin",
            "compare-kernel",
        ],
        cwd=repo,
    )
    binary_dir.mkdir(parents=True, exist_ok=True)
    binary = binary_dir / f"compare-kernel-{variant.name}"
    shutil.copy2(target / "release/compare-kernel", binary)
    return binary


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    args = parse_args()
    repo = Path(__file__).resolve().parents[3]
    model = args.model if args.model.is_absolute() else (repo / args.model)
    model = model.resolve()
    if not model.is_file():
        raise FileNotFoundError(model)
    if min(
        args.prompt_tokens,
        args.decode_tokens,
        args.rounds,
        args.verification_tokens,
    ) <= 0:
        raise ValueError("token counts and rounds must be positive")
    if args.prompt_tokens <= 1:
        raise ValueError("--prompt-tokens must exceed one")
    if args.warmups < 0:
        raise ValueError("--warmups cannot be negative")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.run_name):
        raise ValueError("--run-name must contain only lowercase letters, digits, _ or -")

    paired_modes = (
        args.paired_candidate,
        args.paired_candidate_spec,
        args.paired_generated_candidate_spec,
    )
    if sum(mode is not None for mode in paired_modes) > 1:
        raise ValueError("choose exactly one paired candidate mode")

    paired_candidate: Variant | None = None
    generated_candidate: GeneratedCandidate | None = None
    if args.paired_candidate_spec is not None:
        spec_path = (
            args.paired_candidate_spec
            if args.paired_candidate_spec.is_absolute()
            else repo / args.paired_candidate_spec
        )
        paired_candidate = load_candidate_spec(spec_path.resolve())
    elif args.paired_generated_candidate_spec is not None:
        spec_path = (
            args.paired_generated_candidate_spec
            if args.paired_generated_candidate_spec.is_absolute()
            else repo / args.paired_generated_candidate_spec
        )
        generated_candidate = load_generated_candidate_spec(spec_path.resolve(), repo)
        paired_candidate = generated_candidate.variant
    elif args.paired_candidate is not None:
        if args.paired_candidate not in VARIANTS:
            raise ValueError(f"unknown paired candidate: {args.paired_candidate}")
        if args.paired_candidate == "baseline":
            raise ValueError("--paired-candidate must not be baseline")
        paired_candidate = VARIANTS[args.paired_candidate]

    if paired_candidate is not None:
        if args.pairs < 4 or args.pairs % 2 != 0:
            raise ValueError("paired mode requires an even --pairs value of at least four")
        variants = [VARIANTS["baseline"], paired_candidate]
    else:
        names = [name.strip() for name in args.variants.split(",") if name.strip()]
        unknown = sorted(set(names) - VARIANTS.keys())
        if unknown:
            raise ValueError(f"unknown variants: {', '.join(unknown)}")
        if "baseline" not in names:
            raise ValueError("--variants must include baseline for correctness and speedup")
        variants = [VARIANTS[name] for name in names]

    metadata = cargo_metadata(repo)
    source = sys_source(metadata)
    work = repo / "artifacts/build/q4-k-gemv"
    sys_copy = work / "llama-cpp-sys-2"
    binaries = work / "binaries"
    harness = work / "harness"
    target = harness / "target"
    result_dir = repo / "artifacts/benchmarks/q4-k-gemv"

    print(f"pinned source: {source}")
    print(f"work tree:     {sys_copy}")
    for variant in variants:
        print(
            f"variant:       {variant.name} "
            f"N_R0_Q4_K={variant.q4_rows_per_simdgroup} "
            f"N_SG_Q4_K={variant.q4_simdgroups_per_threadgroup}"
        )
    if args.dry_run:
        return 0

    work.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    if not sys_copy.exists():
        shutil.copytree(source, sys_copy)
    header = sys_copy / "llama.cpp/ggml/src/ggml-metal/ggml-metal-impl.h"
    source_header = source / "llama.cpp/ggml/src/ggml-metal/ggml-metal-impl.h"
    pristine_header = source_header.read_text(encoding="utf-8")

    if paired_candidate is not None:
        generated_impl = (
            generated_candidate.metal_impl_path.read_text(encoding="utf-8")
            if generated_candidate is not None
            else None
        )
        patch_paired_variant(source, sys_copy, paired_candidate, generated_impl)
        (sys_copy / "build.rs").touch()
        manifest = write_harness(harness, repo, sys_copy)
        binary = build_paired_harness(
            repo,
            manifest,
            target,
            binaries,
            paired_candidate,
        )
        comparison_path = result_dir / (
            f"paired-{args.run_name}-{paired_candidate.name}.json"
        )
        command = [
            str(binary),
            "--model",
            str(model),
            "--candidate-name",
            paired_candidate.name,
            "--candidate-rows",
            str(paired_candidate.q4_rows_per_simdgroup),
            "--candidate-simdgroups",
            str(paired_candidate.q4_simdgroups_per_threadgroup),
            "--prompt-tokens",
            str(args.prompt_tokens),
            "--decode-tokens",
            str(args.decode_tokens),
            "--warmup-pairs",
            str(args.warmups),
            "--pairs",
            str(args.pairs),
            "--verification-tokens",
            str(args.verification_tokens),
            "--output",
            str(comparison_path),
        ]
        if args.skip_model_hash:
            command.append("--skip-model-hash")
        run(
            command,
            cwd=repo,
            log=result_dir / f"paired-{args.run_name}-{paired_candidate.name}.log",
        )
        comparison = load_json(comparison_path)
        paired = comparison["summary"]["paired_candidate_speedup_percent"][
            "median"
        ]
        print(f"paired median speedup: {paired:.3f}%")
        print(f"conclusion: {comparison['summary']['conclusion']}")
        return 0

    if restore_runtime_sources(source, sys_copy):
        (sys_copy / "build.rs").touch()
    manifest = write_harness(harness, repo, sys_copy)

    built: dict[str, tuple[Path, Path, str]] = {}
    for variant in variants:
        header_hash, changed = patch_variant(header, pristine_header, variant)
        # Cargo tracks path-dependency sources, but touching build.rs makes the
        # native/Metal rebuild boundary explicit even on coarse filesystems.
        if changed:
            (sys_copy / "build.rs").touch()
        profile, verify = build_variant(repo, manifest, target, binaries, variant)
        built[variant.name] = (profile, verify, header_hash)

    verifications: dict[str, tuple[Path, dict[str, Any]]] = {}
    for variant in variants:
        _, verify_binary, _ = built[variant.name]
        verification_path = result_dir / f"verify-{args.run_name}-{variant.name}.json"
        run(
            [
                str(verify_binary),
                "--model",
                str(model),
                "--max-tokens",
                str(args.verification_tokens),
                "--output",
                str(verification_path),
            ],
            cwd=repo,
            log=result_dir / f"verify-{args.run_name}-{variant.name}.log",
        )
        verification = load_json(verification_path)
        verifications[variant.name] = (verification_path, verification)

    baseline_ids = verifications["baseline"][1]["generated_ids"]
    results: list[dict[str, Any]] = []
    for variant in variants:
        profile_binary, _, header_hash = built[variant.name]
        verification_path, verification = verifications[variant.name]
        ids = verification["generated_ids"]
        exact_match = ids == baseline_ids
        profile_path = result_dir / f"profile-{args.run_name}-{variant.name}.json"

        run(
            [
                str(profile_binary),
                "--model",
                str(model),
                "--prompt-lengths",
                str(args.prompt_tokens),
                "--decode-tokens",
                str(args.decode_tokens),
                "--warmups",
                str(args.warmups),
                "--rounds",
                str(args.rounds),
                "--skip-model-hash",
                "--output",
                str(profile_path),
            ],
            cwd=repo,
            log=result_dir / f"profile-{args.run_name}-{variant.name}.log",
        )
        profile = load_json(profile_path)
        shape = profile["shapes"][0]
        results.append(
            {
                **asdict(variant),
                "header_sha256": header_hash,
                "verification_exact_match": exact_match,
                "generated_ids": ids,
                "decode_ms_per_token_median": shape["summary"][
                    "decode_ms_per_token"
                ]["median"],
                "decode_ms_per_token_p95": shape["summary"]["decode_ms_per_token"][
                    "p95"
                ],
                "profile": str(profile_path.relative_to(repo)),
                "verification": str(verification_path.relative_to(repo)),
            }
        )

    baseline_ms = next(
        result["decode_ms_per_token_median"]
        for result in results
        if result["name"] == "baseline"
    )
    for result in results:
        result["speedup_vs_baseline"] = baseline_ms / result[
            "decode_ms_per_token_median"
        ]
        result["eligible"] = (
            result["verification_exact_match"]
            and result["speedup_vs_baseline"] >= 1.03
        )

    eligible = [result for result in results if result["eligible"]]
    winner = (
        min(eligible, key=lambda result: result["decode_ms_per_token_median"])["name"]
        if eligible
        else None
    )
    summary = {
        "schema_version": 1,
        "generated_unix_seconds": int(time.time()),
        "llama_cpp_sys_version": EXPECTED_SYS_VERSION,
        "llama_cpp_sys_source": str(source),
        "model": str(model),
        "model_sha256": None if args.skip_model_hash else sha256(model),
        "settings": {
            "prompt_tokens": args.prompt_tokens,
            "decode_tokens": args.decode_tokens,
            "warmups": args.warmups,
            "rounds": args.rounds,
            "verification_tokens": args.verification_tokens,
            "promotion_speedup": 1.03,
        },
        "results": results,
        "provisional_winner": winner,
        "conclusion": "retune" if winner is not None else "stop occupancy sweep",
    }
    summary_path = result_dir / f"summary-{args.run_name}.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {summary_path}")
    if winner is None:
        print("no correctness-passing variant cleared the 3% provisional gate")
    else:
        print(f"provisional winner: {winner}; long-context confirmation still required")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
