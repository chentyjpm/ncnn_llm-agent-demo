"""Static CI coverage guards; these do not compile ncnn or run inference."""
from pathlib import Path
import re
import shlex
import unittest


ROOT = Path(__file__).resolve().parents[1]


class NcnnCoreWorkflowTests(unittest.TestCase):
    def setUp(self):
        workflow = (ROOT / '.github/workflows/ncnn-core.yml').read_text(encoding='utf-8')
        self.cpu = workflow.split('  core:', 1)[1].split('  vulkan-lavapipe:', 1)[0]
        self.cmake = (ROOT / 'model-tests/ncnn-core/CMakeLists.txt').read_text(encoding='utf-8')

    def test_floor_mod_is_required_on_cpu_arm_dispatch_and_vulkan(self):
        workflow = (ROOT / '.github/workflows/ncnn-core.yml').read_text()
        for directory, targets in {
            'ncnn-core': ('test_binaryop', 'test_binaryop_floor_mod'),
            'ncnn-x86-dispatch': ('test_binaryop',),
            'ncnn-arm': ('test_binaryop', 'test_binaryop_floor_mod'),
            'ncnn-vulkan': ('test_binaryop', 'test_vulkan_binaryop_floor_mod'),
        }.items():
            builds = [shlex.split(line.strip().removeprefix('run: '))
                      for line in workflow.splitlines()
                      if f'cmake --build build/{directory} ' in line and '--target' in line]
            runs = [shlex.split(line.strip().removeprefix('run: '))
                    for line in workflow.splitlines()
                    if f'ctest --test-dir build/{directory} ' in line and '-R' in line]
            for target in targets:
                with self.subTest(directory=directory, target=target):
                    self.assertTrue(any(target in build[build.index('--target') + 1:] for build in builds))
                    self.assertTrue(any('--no-tests=error' in run and re.fullmatch(run[run.index('-R') + 1], target)
                                        for run in runs))
        source = (ROOT / 'model-tests/ncnn-core/test_binaryop_floor_mod.cpp').read_text()
        self.assertIn('std::floor(lhs / rhs)', source)
        self.assertIn('pending_dispatch_total()', source)
        self.assertIn('cmd.submit_and_wait()', source)
        self.assertIn('NUMERICAL_MISMATCH', source)
        self.assertIn('test_vulkan_binaryop_floor_mod test_vulkan_normalize_fp16; do', workflow)

    def test_changed_operator_targets_are_built_and_selected(self):
        build = next(line.strip()[5:] for line in self.cpu.splitlines()
                     if line.strip().startswith('run: cmake --build'))
        ctest = next(line.strip()[5:] for line in self.cpu.splitlines()
                     if line.strip().startswith('run: ctest'))
        build_args, test_args = shlex.split(build), shlex.split(ctest)
        pattern = re.compile(test_args[test_args.index('-R') + 1])
        for target in ('test_relu', 'test_sigmoid', 'test_tanh', 'test_elu', 'test_swish', 'test_hardsigmoid', 'test_hardswish', 'test_selu', 'test_shufflechannel', 'test_convolutiondepthwise_5x5_smoke', 'test_packing', 'test_convolutiondepthwise_int8_smoke'):
            with self.subTest(target=target):
                self.assertIn(target, build_args[build_args.index('--target') + 1:])
                self.assertIsNotNone(pattern.fullmatch(target))
        self.assertIn('--no-tests=error', test_args)

    def test_attention_cache_regressions_are_required(self):
        workflow = (ROOT / '.github/workflows/ncnn-core.yml').read_text(encoding='utf-8')
        for directory in ('ncnn-core', 'ncnn-x86-dispatch', 'ncnn-vulkan'):
            builds = [shlex.split(line.strip().removeprefix('run: '))
                      for line in workflow.splitlines()
                      if f'cmake --build build/{directory} ' in line and '--target' in line]
            runs = [shlex.split(line.strip().removeprefix('run: '))
                    for line in workflow.splitlines()
                    if f'ctest --test-dir build/{directory} ' in line and '-R' in line]
            for target in ('test_sdpa', 'test_sdpa_kvcache', 'test_sdpa_kvcache_session',
                           'test_sdpa_oom', 'test_multiheadattention_kvcache',
                           'test_multiheadattention_kvcache_allocator', 'test_multiheadattention_block_quant'):
                with self.subTest(directory=directory, target=target):
                    self.assertTrue(any(target in build[build.index('--target') + 1:] for build in builds))
                    self.assertTrue(any('--no-tests=error' in run and re.fullmatch(run[run.index('-R') + 1], target)
                                        for run in runs))

    def test_vulkan_attention_suite_has_bounded_job_and_test_timeouts(self):
        workflow = (ROOT / '.github/workflows/ncnn-core.yml').read_text(encoding='utf-8')
        vulkan = workflow.split('  vulkan-lavapipe:', 1)[1].split('  arm-fp16-depthwise:', 1)[0]
        self.assertIn('timeout-minutes: 120', vulkan)
        upstream = next(line for line in vulkan.splitlines() if 'tee build/ncnn-vulkan/upstream-tests.txt' in line)
        long = next(line for line in vulkan.splitlines() if 'tee build/ncnn-vulkan/upstream-long-convolution-tests.txt' in line)
        self.assertIn('--no-tests=error --timeout 600', upstream)
        self.assertIn('--no-tests=error --timeout 1800', long)
        self.assertIn('|| status=1', upstream)
        self.assertIn('|| status=1', long)
        self.assertIn('exit "$status"', vulkan)
        normal_pattern = re.compile(shlex.split(upstream)[shlex.split(upstream).index('-R') + 1])
        long_pattern = re.compile(shlex.split(long)[shlex.split(long).index('-R') + 1])
        ordinary = ('layernorm', 'rmsnorm', 'groupnorm', 'instancenorm', 'normalize', 'unaryop', 'net',
                    'memorydata', 'convolution_int8_smoke', 'priorbox', 'gemm', 'softmax',
                    'swiglu', 'convolution1d', 'deconvolution1d', 'rotaryembed', 'reduction',
                    'permute', 'sdpa', 'sdpa_kvcache', 'sdpa_kvcache_session', 'sdpa_oom',
                    'multiheadattention_kvcache', 'multiheadattention_kvcache_allocator',
                    'multiheadattention_block_quant')
        heavy = ('convolution3d', 'convolutiondepthwise1d')
        for name in ordinary + heavy:
            target = 'test_' + name
            self.assertEqual(bool(normal_pattern.fullmatch(target)), name in ordinary)
            self.assertEqual(bool(long_pattern.fullmatch(target)), name in heavy)

    def test_depthwise_smoke_is_registered_with_upstream_testutil(self):
        target = 'test_convolutiondepthwise_5x5_smoke'
        self.assertIn(f'add_executable({target} {target}.cpp)', self.cmake)
        self.assertIn(f'target_link_libraries({target} PRIVATE ncnntestutil ncnn)', self.cmake)
        self.assertIn(f'add_test(NAME {target} COMMAND {target})', self.cmake)
        source = (ROOT / f'model-tests/ncnn-core/{target}.cpp').read_text(encoding='utf-8')
        self.assertIn('#include "test_convolutiondepthwise.cpp"', source)
        self.assertIn('test_convolutiondepthwise(w, h, c, c, 5, 1, stride, 0, bias, c, 0)', source)

    def test_int8_shader_regression_is_built_and_required(self):
        workflow = (ROOT / '.github/workflows/ncnn-core.yml').read_text(encoding='utf-8')
        vulkan = workflow.split('  vulkan-lavapipe:', 1)[1]
        self.assertIn('test_vulkan_int8_storage', self.cmake)
        self.assertIn('--target test_vulkan_required test_vulkan_matrix_required test_vulkan_int8_storage', vulkan)
        self.assertIn("--no-tests=error --timeout 120 -R '^test_vulkan_int8_storage$'", vulkan)

    def test_norm_probe_requires_pipeline_identity_dispatch_and_numeric_comparison(self):
        source = (ROOT / 'model-tests/ncnn-core/test_vulkan_required.cpp').read_text(encoding='utf-8')
        workflow = (ROOT / '.github/workflows/ncnn-core.yml').read_text(encoding='utf-8')
        self.assertIn('test_vulkan_required', self.cmake)
        self.assertIn('for target in test_vulkan_required', workflow)
        for check in ('create_layer_vulkan(name)', 'op->support_vulkan',
                      'expected.pipeline() == actual->pipeline()',
                      'dispatches != expected_dispatches',
                      'cmd.submit_and_wait()', 'CompareMat(expected, output',
                      'requested && subgroup', '131073', 'AGENT_REQUIRE_LAVAPIPE'):
            with self.subTest(check=check):
                self.assertIn(check, source)
        for name in ('GroupNorm', 'InstanceNorm', 'LayerNorm', 'RMSNorm'):
            self.assertIn('"' + name + '"', source)
        self.assertNotIn('pipeline_groupnorm_reduce_subgroup', source)

    def test_sdpa_matrix_probe_requires_fused_softmax_and_both_cross_products(self):
        source = (ROOT / 'model-tests/ncnn-core/test_vulkan_matrix_required.cpp').read_text(encoding='utf-8')
        for check in ('softmax->axis != -1', 'pipeline_softmax_short', 'row_lanes', 'softmax_groups',
                      'workgroups(op.pipeline_sdpa_qk_cross', 'workgroups(op.pipeline_sdpa_qkv_cross',
                      'actual != required', 'cmd.submit_and_wait()', 'compare_download(expected, downloaded'):
            self.assertIn(check, source)
        self.assertNotIn('pipeline_softmax_reduce_max', source)

    def test_reduction_current_routes_and_old_matched_host_shader_still_required(self):
        source = (ROOT / 'model-tests/ncnn-core/test_vulkan_stability.cpp').read_text(encoding='utf-8')
        workflow = (ROOT / '.github/workflows/ncnn-core.yml').read_text(encoding='utf-8')
        for check in ('pipeline_reduction_contiguous', 'pipeline_reduction_partial',
                      'pipeline_reduction_finish', 'pipeline_reduction_channel', 'pipeline_reduction_spatial',
                      'dispatches != required', 'readback(name', 'legacy-generic'):
            self.assertIn(check, source)
        self.assertIn("'^test_vulkan_(stability|required|matrix_required)$'", workflow)
        self.assertIn('pair=(src/layer/vulkan/reduction_vulkan.cpp src/layer/vulkan/shader/reduction.comp)', workflow)
        self.assertIn('paths=(src/layer/vulkan/reduction_vulkan.cpp src/layer/vulkan/shader/reduction.comp)', workflow)
        self.assertIn('test "$result" = 2', workflow)
        self.assertIn('NUMERICAL_MISMATCH', workflow)

    def test_int8_depthwise_is_bounded_and_fails_without_int8(self):
        target = 'test_convolutiondepthwise_int8_smoke'
        self.assertIn(f'add_test(NAME {target} COMMAND {target})', self.cmake)
        source = (ROOT / f'model-tests/ncnn-core/{target}.cpp').read_text(encoding='utf-8')
        self.assertIn('#include "test_convolutiondepthwise_1.cpp"', source)
        self.assertIn('{7, 8, 31, 32, 33, 64}', source)
        self.assertIn('requires NCNN_INT8', source)
        self.assertIn('test_convolutiondepthwise_int8(', source)

    def test_interp_coordinates_are_required_and_negative_controlled(self):
        workflow = (ROOT / '.github/workflows/ncnn-core.yml').read_text(encoding='utf-8')
        vulkan = workflow.split('  vulkan-lavapipe:', 1)[1]
        target = 'test_vulkan_interp_coordinates'
        self.assertIn(target, self.cmake)
        self.assertIn('test_vulkan_int8_storage ' + target, vulkan)
        self.assertIn("--no-tests=error --timeout 300 -R '^" + target + "$'", vulkan)
        self.assertIn('interp.comp interp_pack4.comp interp_bicubic_coeffs.comp', vulkan)
        self.assertIn('test "$result" = 2', vulkan)
        self.assertIn('git -C .ci-src/ncnn diff --exit-code', vulkan)
        self.assertIn('interp-restored.txt', vulkan)

    def test_fp16_normalization_regressions_are_mandatory(self):
        workflow = (ROOT / '.github/workflows/ncnn-core.yml').read_text(encoding='utf-8')
        for directory, targets in {
            'ncnn-core': ('test_normalize',),
            'ncnn-vulkan': ('test_normalize', 'test_vulkan_normalize_fp16'),
            'ncnn-arm': ('test_instancenorm', 'test_arm_fp16_instancenorm'),
        }.items():
            builds = [shlex.split(line.strip().removeprefix('run: '))
                      for line in workflow.splitlines()
                      if f'cmake --build build/{directory} ' in line and '--target' in line]
            runs = [shlex.split(line.strip().removeprefix('run: '))
                    for line in workflow.splitlines()
                    if f'ctest --test-dir build/{directory} ' in line and '-R' in line]
            for target in targets:
                with self.subTest(directory=directory, target=target):
                    self.assertTrue(any(target in build[build.index('--target') + 1:] for build in builds))
                    self.assertTrue(any('--no-tests=error' in run and re.fullmatch(run[run.index('-R') + 1], target)
                                        for run in runs))
        arm = (ROOT / 'model-tests/ncnn-core/test_arm_fp16_instancenorm.cpp').read_text()
        gpu = (ROOT / 'model-tests/ncnn-core/test_vulkan_normalize_fp16.cpp').read_text()
        for check in ('cpu_support_arm_asimdhp()', 'ncnn::InstanceNorm_arm', 'op.forward_inplace(half', 'NUMERICAL_MISMATCH'):
            self.assertIn(check, arm)
        for check in ('support_fp16_arithmetic()', 'ncnn::Normalize_vulkan', 'dispatches != required',
                      'cmd.submit_and_wait()', 'NUMERICAL_MISMATCH', 'std::isfinite'):
            self.assertIn(check, gpu)
        self.assertIn('test_vulkan_normalize_fp16; do', workflow)

    def test_bf16_and_architecture_scope_are_explicit(self):
        self.assertIn('set(NCNN_BF16 ON CACHE BOOL "" FORCE)', self.cmake)
        self.assertIn('not execution of the RISC-V kernels', self.cpu)


if __name__ == '__main__':
    unittest.main()
