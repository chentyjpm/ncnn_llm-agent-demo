// Direct Vulkan Normalize FP16 arithmetic regression; no Net fallback or skip.
// Reference is independent double-precision L2 reduction on exactly representable inputs.
#include "allocator.h"
#include "command.h"
#include "gpu.h"
#include "pipeline.h"
#include "normalize_vulkan.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int infra(const char* stage)
{
    fprintf(stderr, "INFRASTRUCTURE_FAILURE Normalize: %s\n", stage);
    return 1;
}

static bool valid(const ncnn::Pipeline* p)
{
    return p && p->pipeline() != VK_NULL_HANDLE && p->local_size_x() && p->local_size_y() && p->local_size_z();
}

static uint64_t groups(const ncnn::Pipeline* p, int w, int h, int c)
{
    return uint64_t((w + p->local_size_x() - 1) / p->local_size_x())
        * ((h + p->local_size_y() - 1) / p->local_size_y())
        * ((c + p->local_size_z() - 1) / p->local_size_z());
}

struct Cleanup
{
    ncnn::Normalize_vulkan& op;
    const ncnn::Option& opt;
    ~Cleanup() { op.destroy_pipeline(opt); }
};

static int run_case(ncnn::VulkanDevice* device, int pack, int axes, int mode, bool shared, int pattern, bool half)
{
    const bool spatial = (axes & 1) != 0, channel = (axes & 2) != 0;
    const int w = spatial ? 257 : 3;
    const int c = channel ? (pack == 4 ? 512 : 257) : (pack == 4 ? 4 : 3);
    const float eps = mode == 0 ? 1e-10f : 1e-12f;
    fprintf(stderr, "RUN Normalize pack=%d axes=%d eps_mode=%d shared=%d pattern=%d fp16=%d shape=%dx%d\n",
            pack, axes, mode, shared, pattern, half, w, c);
    ncnn::Mat input(w, 1, c), expected(w, 1, c);
    ncnn::Mat weights[1] = {ncnn::Mat(shared ? 1 : c)};
    if (input.empty() || expected.empty() || weights[0].empty()) return infra("allocation");
    for (int q = 0; q < weights[0].w; q++) weights[0][q] = shared ? 20.f : 16.f + (q % 4);
    for (int q = 0; q < c; q++)
    {
        float* p = input.channel(q);
        for (int x = 0; x < w; x++)
        {
            const bool zero = (spatial && !channel && q == 0) || (!spatial && channel && x == 0) || (pattern == 2);
            p[x] = zero ? 0.f : (pattern == 0 ? 16.f : 0.000244140625f) * ((x + q) % 2 ? -1.f : 1.f);
        }
    }
    // Independent group sums computed once; FP64 avoids half overflow.
    const int groups_n = (spatial ? 1 : w) * (channel ? 1 : c);
    std::vector<double> sums(groups_n);
    for (int q = 0; q < c; q++)
    {
        const float* in = input.channel(q);
        for (int x = 0; x < w; x++)
        {
            const int g = (channel ? 0 : q) * (spatial ? 1 : w) + (spatial ? 0 : x);
            sums[g] += double(in[x]) * in[x];
        }
    }
    for (int q = 0; q < c; q++)
    {
        float* p = expected.channel(q);
        const float* in = input.channel(q);
        for (int x = 0; x < w; x++)
        {
            const int g = (channel ? 0 : q) * (spatial ? 1 : w) + (spatial ? 0 : x);
            const double sum = sums[g];
            const double denominator = mode == 0 ? std::sqrt(sum + eps) : mode == 1
                ? std::max(std::sqrt(sum), double(eps)) : std::sqrt(std::max(sum, double(eps)));
            p[x] = float(double(in[x]) * weights[0][shared ? 0 : q] / denominator);
        }
    }
    ncnn::VkBlobAllocator blob(device);
    ncnn::VkStagingAllocator staging(device);
    ncnn::VkWeightAllocator weight(device);
    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = true;
    opt.use_packing_layout = pack != 1;
    opt.use_fp16_uniform = opt.use_fp16_packed = false;
    opt.use_fp16_storage = opt.use_fp16_arithmetic = half;
    opt.use_bf16_packed = opt.use_bf16_storage = false;
    opt.use_int8_packed = opt.use_int8_storage = opt.use_int8_arithmetic = false;
    opt.use_subgroup_ops = opt.use_cooperative_matrix = false;
    opt.blob_vkallocator = opt.workspace_vkallocator = &blob;
    opt.staging_vkallocator = &staging;
    ncnn::ParamDict pd;
    pd.set(0, int(spatial)); pd.set(4, int(channel)); pd.set(1, int(shared));
    pd.set(2, eps); pd.set(9, mode); pd.set(3, weights[0].w);
    ncnn::ModelBinFromMatArray mb(weights);
    ncnn::Normalize_vulkan op;
    op.vkdev = device;
    Cleanup cleanup{op, opt};
    if (!op.support_vulkan || op.load_param(pd) || op.load_model(mb) || op.create_pipeline(opt)) return infra("pipeline creation");
    const ncnn::Pipeline* reduction = pack == 4 ? op.pipeline_normalize_reduce_sum4_fp16_to_fp32_pack4 : op.pipeline_normalize_reduce_sum4_fp16_to_fp32;
    ncnn::Pipeline* const* more = pack == 4 ? op.pipeline_normalize_reduce_sum4_fp32_pack4 : op.pipeline_normalize_reduce_sum4_fp32;
    const ncnn::Pipeline* coeff = pack == 4 ? op.pipeline_normalize_coeffs_pack4 : op.pipeline_normalize_coeffs;
    const ncnn::Pipeline* norm = pack == 4 ? op.pipeline_normalize_norm_pack4 : op.pipeline_normalize_norm;
    if (!valid(reduction) || !valid(more[0]) || !valid(more[1]) || !valid(coeff) || !valid(norm)) return infra("missing compute pipeline");
    if (!shared)
    {
        ncnn::Option wo = opt;
        wo.blob_vkallocator = &weight;
        ncnn::VkTransfer transfer(device);
        if (op.upload_model(transfer, wo) || !transfer.pending_upload_total() || transfer.submit_and_wait()) return infra("weight upload");
        if (op.scale_data_gpu.empty()) return infra("missing GPU scales");
    }
    // Pack and cast explicitly on host. Clone preserves exact physical layout.
    ncnn::Option co;
    co.num_threads = 1;
    ncnn::Mat packed, stored;
    ncnn::convert_packing(input, packed, pack, co);
    if (half) ncnn::cast_float32_to_float16(packed, stored, co); else stored = packed;
    const int bits = half ? 16 : 32;
    if (stored.empty() || stored.elempack != pack || stored.elembits() != bits || stored.c * pack != c) return infra("host packing");
    ncnn::Mat output;
    uint64_t dispatches;
    {
        ncnn::VkCompute cmd(device);
        ncnn::VkMat gpu;
        cmd.record_clone(stored, gpu, opt);
        if (gpu.empty() || gpu.elempack != pack || gpu.elembits() != bits || gpu.c * pack != c) return infra("GPU upload layout");
        const uint64_t before = cmd.pending_dispatch_total();
        if (op.forward_inplace(gpu, cmd, opt)) return infra("forward");
        dispatches = cmd.pending_dispatch_total() - before;
        int rw = w, rc = c / pack, i = 0;
        uint64_t required = 0;
        for (;;)
        {
            if (spatial && channel) { rw = (rw + 1) / 2; rc = (rc + 1) / 2; }
            else if (spatial) rw = (rw + 3) / 4;
            else rc = (rc + 3) / 4;
            required += groups(i == 0 ? reduction : more[(i - 1) % 2], rw, 1, rc);
            if ((!spatial || rw == 1) && (!channel || rc == 1)) break;
            ++i;
        }
        required += groups(coeff, rw * rc, 1, 1) + groups(norm, w, 1, c / pack);
        if (!dispatches || dispatches != required) return infra("unexpected dispatch count");
        cmd.record_clone(gpu, output, opt);
        if (cmd.pending_dispatch_total() - before != dispatches || cmd.submit_and_wait()) return infra("submit/readback");
    }
    if (output.empty() || output.elempack != pack || output.elembits() != bits || output.c * pack != c) return infra("readback layout");
    ncnn::Mat fp32, unpacked;
    if (half) ncnn::cast_float16_to_float32(output, fp32, co); else fp32 = output;
    ncnn::convert_packing(fp32, unpacked, 1, co);
    if (unpacked.empty() || unpacked.elempack != 1 || unpacked.elembits() != 32 || unpacked.c != c || unpacked.w != w)
        return infra("readback conversion");
    const float tolerance = half ? 0.0025f : 0.0001f;
    float maximum = 0.f;
    for (int q = 0; q < c; q++)
    {
        const float* a = unpacked.channel(q);
        const float* e = expected.channel(q);
        for (int x = 0; x < w; x++)
        {
            const float error = std::fabs(a[x] - e[x]);
            if (!std::isfinite(a[x]) || error > tolerance * std::max(1.f, std::fabs(e[x])))
            {
                fprintf(stderr, "NUMERICAL_MISMATCH Normalize q=%d x=%d expected=%.9g got=%.9g\n", q, x, e[x], a[x]);
                return 2;
            }
            maximum = std::max(maximum, error);
        }
    }
    fprintf(stderr, "PASS Normalize workgroups=%llu max_abs=%.9g\n", (unsigned long long)dispatches, maximum);
    return 0;
}

static int run(ncnn::VulkanDevice* device)
{
    if (!device) return infra("a working Vulkan device is required");
    const ncnn::GpuInfo& info = device->info;
    if (!info.support_fp16_storage() || !info.support_fp16_arithmetic()) return infra("mandatory FP16 storage and arithmetic");
    if (std::getenv("AGENT_REQUIRE_LAVAPIPE") && (info.type() != 3
        || (!std::strstr(info.device_name(), "llvmpipe") && !std::strstr(info.device_name(), "lavapipe"))))
        return infra("CI must select software Vulkan");
    int count = 0;
    for (int pack = 1; pack <= 4; pack += 3)
        for (int axes = 1; axes <= 3; axes++)
            for (int mode = 0; mode < 3; mode++)
                for (int pattern = 0; pattern < 3; pattern++)
                {
                    int ret = run_case(device, pack, axes, mode, mode != 0, pattern, true);
                    if (ret) return ret;
                    ++count;
                }
    fprintf(stderr, "PASS Normalize %d required FP16 cases\n", count);
    return 0;
}

int main()
{
    if (ncnn::create_gpu_instance() != 0) return infra("a working Vulkan device is required");
    const int result = ncnn::get_gpu_count() ? run(ncnn::get_gpu_device()) : infra("a working Vulkan device is required");
    ncnn::destroy_gpu_instance();
    return result;
}
