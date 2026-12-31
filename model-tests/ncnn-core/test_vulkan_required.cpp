// A strict companion to the unchanged upstream tests: no device/233 skips and
// no Net CPU fallback. Vulkan on lavapipe is software execution, not hardware
// GPU validation or trained-model inference.
#include "testutil.h"
#include "command.h"
#include "gpu.h"
#include "pipeline.h"
#include "layer_shader_type.h"
#include "layernorm_vulkan.h"
#include "rmsnorm_vulkan.h"
#include "unaryop_vulkan.h"
#include "groupnorm_vulkan.h"
#include "instancenorm_vulkan.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if !NCNN_VULKAN
#error This regression must be built with NCNN_VULKAN enabled
#endif

static bool valid(const ncnn::Pipeline* p)
{
    return p && p->pipeline() != VK_NULL_HANDLE;
}

// The current Norm implementations share shader fields between subgroup and
// shared-memory variants. Verify the expected primary pipeline through its
// cache identity (the cache key includes the subgroup option), then check the
// actual fused/tiled/reduction dispatch count separately.
struct NormPipelines
{
    const ncnn::Pipeline* primary;
    const ncnn::Pipeline* reduce[3];
    const ncnn::Pipeline* tile[2];
    const ncnn::Pipeline* apply;
    const ncnn::Pipeline* apply_vec4;
    const ncnn::Pipeline* cached;
    int shader;
};

static NormPipelines norm_pipelines(ncnn::Layer* op, const char* name, int pack)
{
    NormPipelines p = {};
    const bool packed = pack == 4;
    if (std::strcmp(name, "GroupNorm") == 0)
    {
        const ncnn::GroupNorm_vulkan* n = static_cast<ncnn::GroupNorm_vulkan*>(op);
        p.primary = packed ? n->pipeline_groupnorm_pack4 : n->pipeline_groupnorm;
        p.shader = packed ? ncnn::LayerShaderType::groupnorm_pack4 : ncnn::LayerShaderType::groupnorm;
        for (int i = 0; i < 2; i++)
        {
            p.reduce[i] = packed ? n->pipeline_groupnorm_reduce_pack4[i] : n->pipeline_groupnorm_reduce[i];
            p.tile[i] = packed ? n->pipeline_groupnorm_tile_pack4[i] : 0;
        }
        p.apply = packed ? n->pipeline_groupnorm_apply_stats_pack4 : n->pipeline_groupnorm_apply_stats;
        p.apply_vec4 = n->pipeline_groupnorm_apply_stats_vec4;
    }
    else if (std::strcmp(name, "InstanceNorm") == 0)
    {
        const ncnn::InstanceNorm_vulkan* n = static_cast<ncnn::InstanceNorm_vulkan*>(op);
        p.primary = packed ? n->pipeline_instancenorm_pack4 : n->pipeline_instancenorm;
        p.shader = packed ? ncnn::LayerShaderType::instancenorm_pack4 : ncnn::LayerShaderType::instancenorm;
        for (int i = 0; i < 2; i++)
            p.reduce[i] = packed ? n->pipeline_instancenorm_reduce_pack4[i] : n->pipeline_instancenorm_reduce[i];
        p.apply = packed ? n->pipeline_instancenorm_apply_stats_pack4 : n->pipeline_instancenorm_apply_stats;
        p.apply_vec4 = n->pipeline_instancenorm_apply_stats_vec4;
    }
    else if (std::strcmp(name, "LayerNorm") == 0)
    {
        const ncnn::LayerNorm_vulkan* n = static_cast<ncnn::LayerNorm_vulkan*>(op);
        p.primary = packed ? n->pipeline_layernorm_pack4 : n->pipeline_layernorm;
        p.shader = packed ? ncnn::LayerShaderType::layernorm_pack4 : ncnn::LayerShaderType::layernorm;
        for (int i = 0; i < 3; i++)
            p.reduce[i] = packed ? n->pipeline_layernorm_reduce_pack4[i] : n->pipeline_layernorm_reduce[i];
    }
    else if (std::strcmp(name, "RMSNorm") == 0)
    {
        const ncnn::RMSNorm_vulkan* n = static_cast<ncnn::RMSNorm_vulkan*>(op);
        p.primary = packed ? n->pipeline_rmsnorm_pack4 : n->pipeline_rmsnorm;
        p.cached = packed ? n->pipeline_rmsnorm_cached_pack4 : n->pipeline_rmsnorm_cached;
        p.shader = packed ? ncnn::LayerShaderType::rmsnorm_pack4 : ncnn::LayerShaderType::rmsnorm;
        for (int i = 0; i < 3; i++)
            p.reduce[i] = packed ? n->pipeline_rmsnorm_reduce_pack4[i] : n->pipeline_rmsnorm_reduce[i];
    }
    return p;
}

static bool primary_pipeline_matches(ncnn::VulkanDevice* device, const NormPipelines& p,
                                     const char* name, ncnn::Option opt, bool subgroup,
                                     int pack, float eps, bool cached = false)
{
    const ncnn::Pipeline* actual = cached ? p.cached : p.primary;
    if (!valid(actual)) return false;
    // Pipeline::create retrieves the cached pipeline by shader, options,
    // specialization constants, local size and required subgroup size.
    // An independently constructed expected identity must match, not merely
    // a non-null shader. CI's lavapipe cache supports this check.
    opt.use_subgroup_ops = subgroup;
    ncnn::Pipeline expected(device);
    expected.set_local_size_xyz(actual->local_size_x(), actual->local_size_y(), actual->local_size_z());
    const bool layer = std::strcmp(name, "LayerNorm") == 0;
    const bool rms = std::strcmp(name, "RMSNorm") == 0;
    std::vector<ncnn::vk_specialization_type> specs(layer && subgroup ? (pack == 4 ? 5 : 4) : rms ? 4 : 3);
    if (layer || rms)
    {
        specs[0].i = 0; // affine disabled
        specs[1].f = eps;
        if (rms)
        {
            specs[2].i = cached ? 1 : 0;
            specs[3].i = actual->local_size_x();
            if (subgroup) expected.set_subgroup_size(device->info.subgroup_size());
        }
        else
        {
            specs[2].i = actual->local_size_x();
            if (subgroup)
            {
                const uint32_t max_subgroups = device->info.support_subgroup_size_control() ? device->info.max_compute_workgroup_subgroups() : 0;
                specs[3].i = max_subgroups ? std::min(max_subgroups, actual->local_size_x()) : actual->local_size_x();
                if (pack == 4) specs[4].i = device->info.prefer_shader_local_memory() ? 1 : 0;
            }
        }
    }
    else
    {
        specs[0].f = eps;
        specs[1].i = 0; // affine disabled
        specs[2].i = actual->local_size_x();
    }
    return expected.create(p.shader, opt, specs) == 0 && valid(&expected)
           && expected.pipeline() == actual->pipeline();
}

static uint64_t workgroups(const ncnn::Pipeline* p, int w, int h, int c)
{
    if (!valid(p)) return 0;
    return uint64_t((w + p->local_size_x() - 1) / p->local_size_x())
           * ((h + p->local_size_y() - 1) / p->local_size_y())
           * ((c + p->local_size_z() - 1) / p->local_size_z());
}

static int ceil_div(int n, int d)
{
    return (n - 1) / d + 1;
}

// Predict the complete dispatch count for the tested FP32 and native FP16
// layouts. Packed-word-only storage is intentionally outside this probe.
static uint64_t norm_dispatches(ncnn::Layer* op, const char* name, const ncnn::VkMat& a,
                               const ncnn::GpuInfo& info, int groups, int channels,
                               const char*& route)
{
    const bool groupnorm = std::strcmp(name, "GroupNorm") == 0;
    const bool instance = std::strcmp(name, "InstanceNorm") == 0;
    const bool spatial = groupnorm || instance;
    const bool rms = std::strcmp(name, "RMSNorm") == 0;
    const NormPipelines p = norm_pipelines(op, name, a.elempack);
    if (!valid(p.primary)) return 0;
    const int wave = std::max(2u, info.min_subgroup_size());
    if (!spatial)
    {
        // The existing Layer/RMS cases all have 3D input and affine_size=w.
        const int rows = a.h * a.d * a.c;
        const int size = a.w;
        if (!valid(p.reduce[0]) || !valid(p.reduce[1]) || !valid(p.reduce[2])) return 0;
        const int tiles = ceil_div(size, p.reduce[0]->local_size_x() * 8);
        if (tiles >= wave && rows < wave)
        {
            route = "split";
            return uint64_t(tiles) * rows * 2 + rows;
        }
        const bool cached = rms && size <= int(p.primary->local_size_x()) * 2;
        route = cached ? "cached" : "primary";
        return valid(cached ? p.cached : p.primary) ? rows : 0;
    }

    const int c = a.dims == 1 ? a.w : a.dims == 2 ? a.h : a.c;
    const int size = a.dims == 1 ? 1 : a.dims == 2 ? a.w : a.w * a.h * a.d;
    const int cstep = a.dims == 1 ? 1 : a.dims == 2 ? a.w : int(a.cstep);
    const int channels_g = groupnorm ? channels / groups : a.elempack;
    const int rows = groupnorm ? groups : c;
    // Require every reduction pipeline that the pinned implementation
    // promises to create. Missing handles must not quietly select a shorter
    // expected dispatch plan.
    if (instance)
    {
        if (!valid(p.reduce[0]) || !valid(p.reduce[1])) return 0;
    }
    else if (groups < int(info.min_subgroup_size()))
    {
        const bool aligned_tile = a.elempack == 4 && channels_g % 4 == 0;
        if (aligned_tile ? !valid(p.tile[0]) || !valid(p.tile[1])
                         : !valid(p.reduce[0]) || !valid(p.reduce[1])) return 0;
    }
    if (!valid(p.apply) || !valid(p.apply_vec4)) return 0;
    const int rt = p.reduce[0] ? ceil_div(size, p.reduce[0]->local_size_x() * 8) : 0;
    const bool split = p.reduce[0] && rows < wave
                       && (groupnorm ? rt > 1 && size_t(rt) * channels_g >= size_t(wave) : rt >= wave);
    const int ts = p.tile[0] ? p.tile[0]->local_size_x() * 8 : 1;
    const int tt = p.tile[0] ? ceil_div(size, ts) : 0;
    const bool tiled = p.tile[0] && tt > 1 && size_t(size) * (channels_g / 4) / ts > info.subgroup_size() / info.min_subgroup_size();
    const bool parallel_groups = groups >= int(info.min_subgroup_size());
    const bool wide = info.prefer_shader_local_memory() && info.subgroup_size() >= 64;
    const bool fused = !split && !tiled && (!groupnorm ||
                       ((channels_g == a.elempack || wide || parallel_groups) &&
                        (a.elempack == 1 || channels_g % 4 == 0)));
    route = split ? "split" : tiled ? "tiled" : fused ? "fused" : "stats+apply";
    uint64_t total = rows;
    if (split)
    {
        if (!valid(p.reduce[0]) || !valid(p.reduce[1])) return 0;
        total += uint64_t(rt) * c;
    }
    else if (tiled)
    {
        if (!valid(p.tile[0]) || !valid(p.tile[1])) return 0;
        total += uint64_t(tt) * c;
    }
    if (!fused)
    {
        const bool vec4 = split && a.elempack == 1 && cstep % 4 == 0 && size <= cstep;
        const int batch = !vec4 && (split || tiled) ? 8 : 1;
        const uint64_t apply = workgroups(vec4 ? p.apply_vec4 : p.apply, ceil_div(vec4 ? ceil_div(size, 4) : size, batch), 1, c);
        if (!apply) return 0;
        total += apply;
    }
    return total;
}

static int channel_count(const ncnn::Mat& a)
{
    return a.dims == 1 ? a.w : a.dims == 2 ? a.h : a.c;
}

// An independent centered, two-pass double reference avoids the serial-float
// CPU baseline losing the same small deviations that these shaders must retain.
static ncnn::Mat spatial_reference(const ncnn::Mat& a, int groups, float eps)
{
    const int channels_g = channel_count(a) / groups;
    const int size = a.dims == 1 ? 1 : a.dims == 2 ? a.w : a.w * a.h * a.d;
    ncnn::Mat expected = a.clone();
    for (int g = 0; g < groups; g++)
    {
        const float* first = a.dims < 3 ? (const float*)a + g * channels_g * size : a.channel(g * channels_g);
        const double center = first[0];
        double sum = 0.0;
        for (int q = g * channels_g; q < (g + 1) * channels_g; q++)
        {
            const float* ptr = a.dims < 3 ? (const float*)a + q * size : a.channel(q);
            for (int i = 0; i < size; i++) sum += double(ptr[i]) - center;
        }
        const double mean = center + sum / (channels_g * size);
        double squares = 0.0;
        for (int q = g * channels_g; q < (g + 1) * channels_g; q++)
        {
            const float* ptr = a.dims < 3 ? (const float*)a + q * size : a.channel(q);
            for (int i = 0; i < size; i++)
            {
                const double d = double(ptr[i]) - mean;
                squares += d * d;
            }
        }
        const double scale = 1.0 / std::sqrt(squares / (channels_g * size) + eps);
        for (int q = g * channels_g; q < (g + 1) * channels_g; q++)
        {
            const float* ptr = a.dims < 3 ? (const float*)a + q * size : a.channel(q);
            float* out = a.dims < 3 ? (float*)expected + q * size : expected.channel(q);
            for (int i = 0; i < size; i++) out[i] = float((double(ptr[i]) - mean) * scale);
        }
    }
    return expected;
}

static int run_case(ncnn::VulkanDevice* device, const char* name, const ncnn::Mat& input,
                    ncnn::Option opt, bool subgroup, int groups = 1,
                    const char* pattern = "baseline", float tolerance = 0.002f, bool direct_clone = false)
{
    const bool groupnorm = std::strcmp(name, "GroupNorm") == 0;
    const bool spatial = groupnorm || std::strcmp(name, "InstanceNorm") == 0;
    const int channels = channel_count(input);
    if (spatial && !groupnorm) groups = channels;
    const float eps = spatial ? 1.f / 1024 : 0.001f;
    const bool unary = std::strcmp(name, "UnaryOp") == 0;
    ncnn::ParamDict pd;
    pd.set(0, unary ? 18 : spatial ? (groupnorm ? groups : channels) : input.w);
    if (groupnorm)
    {
        pd.set(1, channels);
        pd.set(2, eps);
        pd.set(3, 0);
    }
    else if (!unary)
    {
        pd.set(1, eps);
        pd.set(2, 0); // no learned weights; upstream tests also cover affine cases
    }
    ncnn::Mat expected;
    if (unary)
    {
        expected = input.clone();
        const float rounded[] = {0.f, 2.f, 2.f, 4.f, 0.f, -2.f, -2.f, -4.f};
        for (int q = 0; q < input.c; q++)
        {
            float* p = expected.channel(q);
            for (int i = 0; i < input.w * input.h; i++) p[i] = rounded[i % 8];
        }
    }
    else if (spatial)
        expected = spatial_reference(input, groups, eps);
    else if (test_layer_naive(ncnn::layer_to_index(name), pd, std::vector<ncnn::Mat>(), input, expected, 0) != 0)
        return 1;

    ncnn::Layer* op = ncnn::create_layer_vulkan(name);
    if (!op || !op->support_vulkan)
    {
        delete op;
        return 1;
    }
    op->vkdev = device;
    opt.blob_vkallocator = device->acquire_blob_allocator();
    opt.workspace_vkallocator = opt.blob_vkallocator;
    opt.staging_vkallocator = device->acquire_staging_allocator();
    ncnn::ModelBinFromMatArray weights(0);
    int ret = op->load_param(pd);
    if (!ret) ret = op->load_model(weights);
    if (!ret) ret = op->create_pipeline(opt);
    const int pack = channels % 4 == 0 ? 4 : 1;
    if (!ret && unary && !valid(static_cast<ncnn::UnaryOp_vulkan*>(op)->pipeline_unaryop)) ret = 1;
    if (!ret && !unary)
    {
        const NormPipelines p = norm_pipelines(op, name, pack);
        if (!primary_pipeline_matches(device, p, name, opt, subgroup, pack, eps))
        {
            fprintf(stderr, "FAIL: %s expected primary pipeline identity, pack=%d subgroup=%d\n", name, pack, subgroup);
            ret = 1;
        }
        if (!ret && std::strcmp(name, "RMSNorm") == 0 &&
            !primary_pipeline_matches(device, p, name, opt, subgroup, pack, eps, true)) ret = 1;
    }
    ncnn::Mat output;
    uint64_t dispatches = 0;
    const char* route = unary ? "unary" : "not-run";
    if (!ret)
    {
        ncnn::VkCompute cmd(device);
        ncnn::VkMat gpu;
        // The >65535-channel InstanceNorm case must bypass the separate upload
        // packing shader's dispatch limit. Clone retains its FP32 pack1 layout.
        if (direct_clone) cmd.record_clone(input, gpu, opt);
        else cmd.record_upload(input, gpu, opt);
        // Verify packing and storage actually used, including native FP16 when
        // supported. The upstream general helper disables FP16 arithmetic.
        if (gpu.empty() || gpu.elempack != pack || gpu.elembits() != (opt.use_fp16_storage ? 16 : 32))
            ret = 1;
        const uint64_t before = cmd.pending_dispatch_total();
        if (!ret) ret = op->forward_inplace(gpu, cmd, opt);
        dispatches = cmd.pending_dispatch_total() - before;
        if (!ret && !dispatches) ret = 1;
        if (!ret && !unary)
        {
            const uint64_t expected_dispatches = norm_dispatches(op, name, gpu, device->info, groups, channels, route);
            if (!expected_dispatches || dispatches != expected_dispatches)
            {
                fprintf(stderr, "FAIL: %s workgroups expected=%llu actual=%llu\n", name,
                        static_cast<unsigned long long>(expected_dispatches), static_cast<unsigned long long>(dispatches));
                ret = 1;
            }
        }
        if (!ret)
        {
            if (direct_clone) cmd.record_clone(gpu, output, opt);
            else cmd.record_download(gpu, output, opt);
            ret = cmd.submit_and_wait();
        }
    }
    op->destroy_pipeline(opt);
    delete op;
    device->reclaim_blob_allocator(opt.blob_vkallocator);
    device->reclaim_staging_allocator(opt.staging_vkallocator);
    if (!ret) ret = CompareMat(expected, output, unary ? 0.f : tolerance);
    fprintf(stderr, "%s %s pattern=%s dims=%d width=%d rows=%d channels=%d groups=%d pack=%d fp16=%d requested_subgroup=%d primary_variant=%s route=%s dispatch_groups=%llu\n",
            ret ? "FAIL" : "PASS", name, pattern, input.dims, input.w, input.h, channels, spatial ? groups : 0, pack, opt.use_fp16_arithmetic,
            opt.use_subgroup_ops, unary ? "unary" : subgroup ? "subgroup" : "shared", route,
            static_cast<unsigned long long>(dispatches));
    return ret;
}

static ncnn::Mat spatial_input(int w, int h, int channels, int pattern, bool half)
{
    ncnn::Mat a(w, h, channels);
    for (int q = 0; q < channels; q++)
    {
        float* p = a.channel(q);
        for (int i = 0; i < w * h; i++)
        {
            if (pattern == 0)
                // FP32 stresses cancellation around a large common offset.
                // FP16 values are exact and leave room for half-stored coeffs.
                p[i] = half ? 64.f + q * 2.f + (i % 7 - 3) * 8.f
                            : 1024.f + q * 0.5f + (i % 7 - 3) * 0.125f;
            else if (pattern == 1)
                // Non-binary FP32 constant stresses long serial sums. The FP16
                // constant and eps give exact coefficients (32, -256).
                p[i] = half ? 8.f : 100.1f;
            else
                p[i] = ((i / 4) % 2 ? -1.f : 1.f) / 256;
        }
        if (pattern == 2)
        {
            // Initial large squares must not erase many later tiny squares.
            for (int i = 0; i < 4; i++) p[i] = 16.f;
            for (int i = 4; i < 8; i++) p[i] = -16.f;
        }
    }
    return a;
}

static int run_spatial_cases(ncnn::VulkanDevice* device, ncnn::Option opt,
                             bool subgroup, bool fp16, int subgroup_size, int& cases)
{
    const int widths[] = {subgroup_size - 1, subgroup_size, subgroup_size + 1, 4097, 257};
    const char* names[] = {"GroupNorm", "InstanceNorm"};
    for (int half = 0; half <= static_cast<int>(fp16); half++)
    {
        opt.use_fp16_packed = opt.use_fp16_storage = opt.use_fp16_arithmetic = half != 0;
        for (int requested = 0; requested < 2; requested++)
        {
            opt.use_subgroup_ops = requested != 0;
            for (int c = 1; c <= 4; c += 3)
            {
                for (int sample = 0; sample < 7; sample++)
                {
                    const int pattern = sample < 5 ? 0 : sample - 4;
                    const int w = sample < 5 ? widths[sample] : sample == 5 ? 256 : 1024;
                    const int h = sample < 4 ? 2 : sample == 4 ? 255 : sample == 5 ? 256 : 512;
                    const ncnn::Mat input = spatial_input(w, h, c, pattern, half != 0);
                    const char* label = pattern == 0 ? "high-offset" : pattern == 1 ? "constant" : "outlier-variance";
                    // Tight FP32 outlier tolerance detects lost small squares;
                    // FP16 includes the existing half coefficient/output error.
                    const float tolerance = half ? (pattern == 0 ? 0.01f : 0.002f)
                                                 : pattern == 2 ? 0.0001f : 0.005f;
                    for (int layer = 0; layer < 2; layer++)
                    {
                        if (run_case(device, names[layer], input, opt, requested && subgroup, 1, label, tolerance)) return 1;
                        cases++;
                    }
                }
            }
            // Group boundaries inside/across packed vec4 lanes: 6, 3, 2 and 1
            // channels per group, including a group that straddles two vec4s.
            const int groups[] = {2, 4, 6, 12};
            const ncnn::Mat mixed = spatial_input(17, 19, 12, 0, half != 0);
            for (int i = 0; i < 4; i++)
            {
                if (run_case(device, "GroupNorm", mixed, opt, requested && subgroup, groups[i],
                             "cross-pack-groups", half ? 0.01f : 0.005f)) return 1;
                cases++;
            }
        }
    }

    opt.use_fp16_packed = opt.use_fp16_storage = opt.use_fp16_arithmetic = false;
    for (int requested = 0; requested < 2; requested++)
    {
        opt.use_subgroup_ops = requested != 0;
        // Match the pinned upstream boundary regressions while making device,
        // selected pipelines and complete dispatch submission mandatory here.
        ncnn::Mat many_groups(65536);
        many_groups.fill(1.f);
        if (run_case(device, "GroupNorm", many_groups, opt, requested && subgroup,
                     65536, "large-group-dispatch")) return 1;
        cases++;
        ncnn::Mat many_channels(2, 1, 65537);
        for (int q = 0; q < many_channels.c; q++)
        {
            float* p = many_channels.channel(q);
            p[0] = -1.f;
            p[1] = 1.f;
        }
        if (run_case(device, "InstanceNorm", many_channels, opt, requested && subgroup,
                     1, "large-channel-dispatch", 0.002f, true)) return 1;
        cases++;
    }
    return 0;
}

int main()
{
    if (ncnn::create_gpu_instance() != 0 || ncnn::get_gpu_count() == 0)
    {
        fprintf(stderr, "FAIL: a working Vulkan device is required; CPU-only/skipped tests do not count\n");
        return 1;
    }
    ncnn::VulkanDevice* device = ncnn::get_gpu_device();
    if (!device) return 1;
    const ncnn::GpuInfo& info = device->info;
    const unsigned required = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    const bool subgroup = (info.support_subgroup_ops() & required) == required
                          && info.subgroup_size() >= 4 && info.subgroup_size() <= 128;
    const bool fp16 = info.support_fp16_storage() && info.support_fp16_arithmetic();
    fprintf(stderr, "Vulkan device=%s driver=%s type=%d subgroup_size=%u subgroup_ops=0x%x subgroup_eligible=%d fp16_storage_arithmetic=%d\n",
            info.device_name(), info.driver_name(), info.type(), info.subgroup_size(),
            info.support_subgroup_ops(), subgroup, fp16);
    if (std::getenv("AGENT_REQUIRE_LAVAPIPE")
        && (info.type() != 3 || (!std::strstr(info.device_name(), "llvmpipe") && !std::strstr(info.device_name(), "lavapipe"))))
    {
        fprintf(stderr, "FAIL: CI must select the Mesa lavapipe software Vulkan device\n");
        return 1;
    }
    if (std::getenv("AGENT_REQUIRE_LAVAPIPE") && (!subgroup || !fp16))
    {
        fprintf(stderr, "FAIL: CI requires subgroup and FP16 storage/arithmetic coverage\n");
        return 1;
    }
    if (!subgroup) fprintf(stderr, "UNSUPPORTED: subgroup path; requested-on will verify capability fallback\n");
    if (!fp16) fprintf(stderr, "UNSUPPORTED: FP16 storage/arithmetic; FP32 remains mandatory\n");

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = true;
    opt.use_packing_layout = true;
    opt.use_fp16_uniform = false;
    opt.use_int8_packed = opt.use_int8_storage = opt.use_int8_arithmetic = false;
    opt.use_bf16_packed = opt.use_bf16_storage = false;
    const int size = std::max(4, std::min(128, static_cast<int>(info.subgroup_size())));
    // A width exceeding 128 * 8 * 128 also exercises the new staged
    // reduction on subgroup-capable devices with few rows.
    const int widths[] = {size - 1, size, size + 1, 4097, 131073};
    const char* norms[] = {"LayerNorm", "RMSNorm"};
    int cases = 0;
    for (int half = 0; half <= static_cast<int>(fp16); half++)
    {
        opt.use_fp16_packed = opt.use_fp16_storage = opt.use_fp16_arithmetic = half != 0;
        for (int c = 1; c <= 4; c += 3)
        {
            ncnn::Mat ties(8, 2, c);
            const float halfway[] = {0.5f, 1.5f, 2.5f, 3.5f, -0.5f, -1.5f, -2.5f, -3.5f};
            for (int q = 0; q < c; q++)
            {
                float* p = ties.channel(q);
                for (int i = 0; i < ties.w * ties.h; i++) p[i] = halfway[i % 8];
            }
            if (run_case(device, "UnaryOp", ties, opt, false)) return 1;
            cases++;
            for (int requested = 0; requested < 2; requested++)
            {
                opt.use_subgroup_ops = requested != 0;
                for (int w = 0; w < int(sizeof(widths) / sizeof(widths[0])); w++)
                {
                    ncnn::Mat input(widths[w], 2, c);
                    for (int q = 0; q < c; q++)
                    {
                        float* p = input.channel(q);
                        for (int i = 0; i < input.w * input.h; i++)
                            p[i] = 8.f + (i % 7 - 3) * 8.f; // exact FP16; square sum exceeds FP16 range
                    }
                    for (int layer = 0; layer < 2; layer++)
                    {
                        if (run_case(device, norms[layer], input, opt, requested && subgroup)) return 1;
                        cases++;
                    }
                }
            }
        }
    }
    if (run_spatial_cases(device, opt, subgroup, fp16, size, cases)) return 1;
    fprintf(stderr, "PASS: %d direct Vulkan operator cases submitted and compared; physical GPU/RISC-V not established\n", cases);
    return 0;
}
