import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from autotune import (
    VARIANTS,
    expand_q4_k_scales,
    load_candidate_spec,
    load_generated_candidate_spec,
    patch_paired_variant,
    repack_q4_k_block,
    repack_q4_k_grouped,
    restore_runtime_sources,
    validate_generated_impl,
)


HEADER = """#define N_R0_Q4_K 2
#define N_SG_Q4_K 2
"""

METAL = """template<int nr0, typename args_t>
void kernel_mul_mv_q4_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    device const block_q4_K * x = (device const block_q4_K *) (src0 + offset0);

        device const uint16_t * sc = (device const uint16_t *)x[ib].scales + iq;
        device const uint16_t * q1 = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh = &x[ib].d;

        for (short row = 0; row < nr0; row++) {
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

            FOR_UNROLL (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2*i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2*i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2*i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2*i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2*i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2*i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2*i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2*i + 9] * (q2[i] & 0xF000);
            }

            sumf[row] += dh[0] * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                                  (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                                  (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                                  (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01/2;
            sc += args.nb01/2;
            dh += args.nb01/2;
        }
}

[[host_name("kernel_mul_mv_q4_K_f32")]]
kernel void kernel_mul_mv_q4_K_f32(
        constant int & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig) {
    kernel_mul_mv_q4_K_f32_impl<N_R0_Q4_K, constant int &>(args, src0, src1, dst, nullptr, tgpig);
}
"""


def generated_impl() -> str:
    return """template<int nr0, typename args_t>
void kernel_mul_mv_q4_K_f32_generated_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const int first_row = (r0 * NSG + sgitg) * nr0;
    const uint64_t offset0 = 0;
    const uint64_t offset1 = 0;
    device const block_q4_K * x = (device const block_q4_K *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);
    float sumf[nr0] = {0.f};
    device float * dst_f32 = (device float *) dst + (int64_t)im*args.ne0*args.ne1 + (int64_t)r1*args.ne0;
    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]) + float(x != nullptr) * y[0] * 0.f;
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}
"""

DEVICE = """#include <cassert>

struct ggml_metal_device_deleter {
};

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv(int op) {
    const char * suffix = "";
    int nsg = 0;
    int nr0 = 0;
    switch (op) {
        case GGML_TYPE_Q4_K:
            {
                nsg = N_SG_Q4_K;
                nr0 = N_R0_Q4_K;
            } break;
    }
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_id_map0(int op) {
}
"""

DEVICE_HEADER = """struct ggml_metal_buffer_id ggml_metal_buffer_get_id(ggml_metal_buffer_t buf, const struct ggml_tensor * t);
"""

DEVICE_M = """struct ggml_metal_buffer_wrapper {
};

struct ggml_metal_buffer {
    bool is_shared;
    struct ggml_metal_buffer_wrapper buffers[GGML_METAL_MAX_BUFFERS];
};

void ggml_metal_buffer_free(ggml_metal_buffer_t buf) {
    for (int i = 0; i < buf->n_buffers; i++) {
        [buf->buffers[i].metal release];
    }

}

struct ggml_metal_buffer_id ggml_metal_buffer_get_id(ggml_metal_buffer_t buf, const struct ggml_tensor * t) {
}
"""

BUFFER_BINDINGS = """        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
"""

OPS = """#include <cmath>

struct ggml_metal_op {
};

int ggml_metal_op_mul_mat(int op) {
MATRIX_BINDINGS
MATRIX_VECTOR_BINDINGS
}

size_t ggml_metal_op_mul_mat_id_extra_tpe(int op) {
}
""".replace("MATRIX_BINDINGS", BUFFER_BINDINGS).replace(
    "MATRIX_VECTOR_BINDINGS", BUFFER_BINDINGS
)


class PairedPatchTests(unittest.TestCase):
    def make_tree(self, root: Path) -> None:
        metal_dir = root / "llama.cpp/ggml/src/ggml-metal"
        metal_dir.mkdir(parents=True)
        (metal_dir / "ggml-metal-impl.h").write_text(HEADER, encoding="utf-8")
        (metal_dir / "ggml-metal.metal").write_text(METAL, encoding="utf-8")
        (metal_dir / "ggml-metal-device.cpp").write_text(DEVICE, encoding="utf-8")
        (metal_dir / "ggml-metal-device.h").write_text(
            DEVICE_HEADER,
            encoding="utf-8",
        )
        (metal_dir / "ggml-metal-device.m").write_text(DEVICE_M, encoding="utf-8")
        (metal_dir / "ggml-metal-ops.cpp").write_text(OPS, encoding="utf-8")

    def test_paired_patch_embeds_candidate_and_runtime_switch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            target = root / "target"
            self.make_tree(source)
            self.make_tree(target)

            patch_paired_variant(source, target, VARIANTS["q4_r4_s2"])

            metal = (
                target / "llama.cpp/ggml/src/ggml-metal/ggml-metal.metal"
            ).read_text(encoding="utf-8")
            device = (
                target / "llama.cpp/ggml/src/ggml-metal/ggml-metal-device.cpp"
            ).read_text(encoding="utf-8")
            self.assertIn("kernel_mul_mv_q4_K_f32_lawos_candidate", metal)
            self.assertIn("kernel_mul_mv_q4_K_f32_impl<4,", metal)
            self.assertIn("lawos_q4_k_set_experiment_variant", device)
            self.assertIn("nsg = 2;", device)
            self.assertIn("nr0 = 4;", device)
            self.assertIn('suffix = "_lawos_candidate";', device)

    def test_dynamic_candidate_spec_is_constrained(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "candidate.json"
            path.write_text(
                """{
  "name": "bandit_vec_r4_s1",
  "q4_rows_per_simdgroup": 4,
  "q4_simdgroups_per_threadgroup": 1,
  "kernel_patch": "vector_unpack"
}
""",
                encoding="utf-8",
            )
            variant = load_candidate_spec(path)
            self.assertEqual(variant.name, "bandit_vec_r4_s1")
            self.assertEqual(variant.kernel_patch, "vector_unpack")

            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["kernel_patch"] = "arbitrary_shader"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_candidate_spec(path)

    def test_generated_candidate_is_hash_bound_and_helper_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            evolution = repo / "artifacts/build/q4-k-gemv/evolution/candidates"
            evolution.mkdir(parents=True)
            impl = generated_impl()
            validate_generated_impl(impl)
            impl_path = evolution / "candidate.metal"
            impl_path.write_text(impl, encoding="utf-8")
            digest = hashlib.sha256(impl.encode()).hexdigest()
            spec_path = evolution / "candidate.json"
            spec_path.write_text(
                json.dumps(
                    {
                        "name": "evo_g001_c001",
                        "q4_rows_per_simdgroup": 4,
                        "q4_simdgroups_per_threadgroup": 1,
                        "kernel_patch": "generated",
                        "metal_impl_path": str(impl_path),
                        "metal_impl_sha256": digest,
                    }
                ),
                encoding="utf-8",
            )
            generated = load_generated_candidate_spec(spec_path, repo)
            self.assertEqual(generated.variant.kernel_patch, "generated")

            source = repo / "source"
            target = repo / "target"
            self.make_tree(source)
            self.make_tree(target)
            patch_paired_variant(
                source,
                target,
                generated.variant,
                impl,
            )
            metal = (
                target / "llama.cpp/ggml/src/ggml-metal/ggml-metal.metal"
            ).read_text(encoding="utf-8")
            self.assertIn("kernel_mul_mv_q4_K_f32_generated_impl<4,", metal)

            impl_path.write_text(impl + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_generated_candidate_spec(spec_path, repo)

    def test_generated_candidate_rejects_host_entry_points(self) -> None:
        impl = generated_impl()
        with self.assertRaises(ValueError):
            validate_generated_impl(impl + '\n[[host_name("escape")]]\n')

    def test_restore_removes_paired_runtime_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            target = root / "target"
            self.make_tree(source)
            self.make_tree(target)
            patch_paired_variant(source, target, VARIANTS["q4_r4_s2"])

            self.assertTrue(restore_runtime_sources(source, target))
            self.assertEqual(
                (source / "llama.cpp/ggml/src/ggml-metal/ggml-metal.metal").read_bytes(),
                (target / "llama.cpp/ggml/src/ggml-metal/ggml-metal.metal").read_bytes(),
            )
            self.assertFalse(restore_runtime_sources(source, target))

    def test_vector_unpack_patch_keeps_occupancy_and_adds_vector_loads(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            target = root / "target"
            self.make_tree(source)
            self.make_tree(target)

            patch_paired_variant(source, target, VARIANTS["q4_vector_unpack"])

            metal = (
                target / "llama.cpp/ggml/src/ggml-metal/ggml-metal.metal"
            ).read_text(encoding="utf-8")
            device = (
                target / "llama.cpp/ggml/src/ggml-metal/ggml-metal-device.cpp"
            ).read_text(encoding="utf-8")
            self.assertIn("kernel_mul_mv_q4_K_f32_vector_unpack_impl", metal)
            self.assertIn("const ushort4 packed1", metal)
            self.assertIn("nsg = 2;", device)
            self.assertIn("nr0 = 2;", device)

    def test_packed_scalar_patch_uses_byte_nibbles_and_r4_s1(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            target = root / "target"
            self.make_tree(source)
            self.make_tree(target)

            patch_paired_variant(source, target, VARIANTS["q4_packed_scalar"])

            metal = (
                target / "llama.cpp/ggml/src/ggml-metal/ggml-metal.metal"
            ).read_text(encoding="utf-8")
            device = (
                target / "llama.cpp/ggml/src/ggml-metal/ggml-metal-device.cpp"
            ).read_text(encoding="utf-8")
            self.assertIn("kernel_mul_mv_q4_K_f32_packed_scalar_impl", metal)
            self.assertIn("const uchar2 low1", metal)
            self.assertIn("(acc1[0] + acc1[1]) * sc8[0]", metal)
            self.assertNotIn("1.f/256.f * acc1[1]", metal.split(
                "kernel_mul_mv_q4_K_f32_packed_scalar_impl", 1
            )[1])
            self.assertIn("nsg = 1;", device)
            self.assertIn("nr0 = 4;", device)

    def test_row_unroll_patch_preserves_math_and_forces_output_unroll(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            target = root / "target"
            self.make_tree(source)
            self.make_tree(target)

            patch_paired_variant(source, target, VARIANTS["q4_forced_row_unroll"])

            metal = (
                target / "llama.cpp/ggml/src/ggml-metal/ggml-metal.metal"
            ).read_text(encoding="utf-8")
            candidate = metal.split(
                "kernel_mul_mv_q4_K_f32_row_unroll_impl", 1
            )[1]
            self.assertIn(
                "FOR_UNROLL (short row = 0; row < nr0; row++)",
                candidate,
            )
            self.assertIn("(q1[i] & 0x000F)", candidate)
            self.assertIn("1.f/256.f * acc1[1]", candidate)
            self.assertNotIn("const uchar2 low1", candidate)

    def test_q_load_cache_reads_each_packed_word_once(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            target = root / "target"
            self.make_tree(source)
            self.make_tree(target)
            patch_paired_variant(source, target, VARIANTS["q4_q_load_cache"])
            metal = (
                target / "llama.cpp/ggml/src/ggml-metal/ggml-metal.metal"
            ).read_text(encoding="utf-8")
            candidate = metal.split("kernel_mul_mv_q4_K_f32_q_load_cache_impl", 1)[1]
            self.assertIn("const uint16_t packed1 = q1[i];", candidate)
            self.assertIn("(packed1 & 0xF000)", candidate)
            self.assertNotIn("(q1[i] & 0xF000)", candidate)

    def test_direct_scales_removes_alias_scratch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            target = root / "target"
            self.make_tree(source)
            self.make_tree(target)
            patch_paired_variant(source, target, VARIANTS["q4_direct_scales"])
            metal = (
                target / "llama.cpp/ggml/src/ggml-metal/ggml-metal.metal"
            ).read_text(encoding="utf-8")
            candidate = metal.split("kernel_mul_mv_q4_K_f32_direct_scales_impl", 1)[1]
            self.assertIn("const uint8_t dscale0", candidate)
            self.assertIn("sumy[3] * dmin3", candidate)
            self.assertNotIn("thread const uint8_t * sc8", candidate)

    def test_combined_graph_node_composes_unroll_and_direct_scales(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            target = root / "target"
            self.make_tree(source)
            self.make_tree(target)
            patch_paired_variant(
                source,
                target,
                VARIANTS["q4_row_unroll_direct_scales"],
            )
            metal = (
                target / "llama.cpp/ggml/src/ggml-metal/ggml-metal.metal"
            ).read_text(encoding="utf-8")
            candidate = metal.split(
                "kernel_mul_mv_q4_K_f32_row_unroll_direct_scales_impl", 1
            )[1]
            self.assertIn("FOR_UNROLL (short row = 0; row < nr0", candidate)
            self.assertIn("const uint8_t dscale3", candidate)

    def test_repacked_scale_layout_matches_kernel_access_order(self) -> None:
        self.assertEqual(
            expand_q4_k_scales(bytes(range(12))),
            bytes((0, 1, 4, 5, 8, 9, 0, 0, 2, 3, 6, 7, 10, 11, 0, 0)),
        )
        self.assertEqual(
            expand_q4_k_scales(bytes([0xFF] * 12)),
            bytes([63] * 16),
        )
        with self.assertRaises(ValueError):
            expand_q4_k_scales(bytes(11))

    def test_repacked_scales_patch_adds_sidecar_and_candidate_binding(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            target = root / "target"
            self.make_tree(source)
            self.make_tree(target)

            patch_paired_variant(source, target, VARIANTS["q4_repacked_scales"])

            metal_dir = target / "llama.cpp/ggml/src/ggml-metal"
            metal = (metal_dir / "ggml-metal.metal").read_text(encoding="utf-8")
            device_m = (metal_dir / "ggml-metal-device.m").read_text(encoding="utf-8")
            ops = (metal_dir / "ggml-metal-ops.cpp").read_text(encoding="utf-8")
            self.assertIn("kernel_mul_mv_q4_K_f32_repacked_scales_impl", metal)
            self.assertIn("device const uchar * lawos_expanded_scales", metal)
            candidate_impl = metal.split("repacked_scales_impl", 1)[1]
            self.assertNotIn("sc16[0] = sc[0] & kmask1", candidate_impl)
            self.assertIn("struct lawos_q4_k_repacked_buffer", device_m)
            self.assertIn("const bool full_blocks = false", device_m)
            self.assertIn("newBufferWithLength:repacked_size", device_m)
            self.assertIn("lawos_q4_k_get_repacked", ops)
            self.assertEqual(
                ops.count("lawos_q4_k_get_repacked(op->src[0])"),
                1,
            )

    def test_contiguous_block_layout_and_patch(self) -> None:
        source_block = bytes(range(144))
        repacked = repack_q4_k_block(source_block)
        self.assertEqual(len(repacked), 148)
        self.assertEqual(repacked[:4], source_block[:4])
        self.assertEqual(repacked[4:20], expand_q4_k_scales(source_block[4:16]))
        self.assertEqual(repacked[20:], source_block[16:])
        with self.assertRaises(ValueError):
            repack_q4_k_block(bytes(143))

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            target = root / "target"
            self.make_tree(source)
            self.make_tree(target)

            patch_paired_variant(source, target, VARIANTS["q4_contiguous_repack"])

            metal_dir = target / "llama.cpp/ggml/src/ggml-metal"
            metal = (metal_dir / "ggml-metal.metal").read_text(encoding="utf-8")
            device_m = (metal_dir / "ggml-metal-device.m").read_text(encoding="utf-8")
            self.assertIn("block_q4_K_lawos", metal)
            self.assertIn("sizeof(block_q4_K_lawos) == 148", metal)
            self.assertIn("lawos_repacked_q4 + repacked_offset0", metal)
            self.assertIn("q1 += repacked_nb01/2", metal)
            self.assertIn("sc8 += repacked_nb01", metal)
            self.assertIn("dh += repacked_nb01/2", metal)
            self.assertIn("const bool full_blocks = true", device_m)
            self.assertIn("memcpy(dst_block + 20, src_block + 16, 128)", device_m)

    def test_grouped_contiguous_layout_preserves_weight_alignment(self) -> None:
        source = bytes((index % 256 for index in range(5 * 144)))
        grouped = repack_q4_k_grouped(source)
        self.assertEqual(len(grouped), 2 * 592)
        for index in range(5):
            source_block = source[index * 144 : (index + 1) * 144]
            expected = repack_q4_k_block(source_block)
            group = index // 4
            lane = index % 4
            metadata = group * 592 + lane * 20
            weights = group * 592 + 80 + lane * 128
            self.assertEqual(weights % 16, 0)
            self.assertEqual(grouped[metadata : metadata + 20], expected[:20])
            self.assertEqual(grouped[weights : weights + 128], expected[20:])

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_tree = root / "source"
            target = root / "target"
            self.make_tree(source_tree)
            self.make_tree(target)
            patch_paired_variant(
                source_tree,
                target,
                VARIANTS["q4_contiguous_aligned"],
            )

            metal_dir = target / "llama.cpp/ggml/src/ggml-metal"
            metal = (metal_dir / "ggml-metal.metal").read_text(encoding="utf-8")
            device_m = (metal_dir / "ggml-metal-device.m").read_text(encoding="utf-8")
            self.assertIn("kernel_mul_mv_q4_K_f32_contiguous_aligned_impl", metal)
            self.assertIn("group_offset + 80 + lane * 128", metal)
            self.assertIn("metadata + 4 + iq * 8", metal)
            self.assertIn("const bool grouped_blocks = true", device_m)
            self.assertIn("((nblocks + 3) / 4) * 592", device_m)


if __name__ == "__main__":
    unittest.main()
