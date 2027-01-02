// Independent floor-mod oracle for the changed BinaryOp operations 17/18.
// The Vulkan build exercises the actual shaders, with no CPU fallback.
#include "binaryop.h"
#include "layer.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#if AGENT_REMAINDER_VULKAN
#include "allocator.h"
#include "binaryop_vulkan.h"
#include "command.h"
#include "gpu.h"
#include "pipeline.h"
#endif

static int infra(const char* why)
{
    std::fprintf(stderr, "INFRASTRUCTURE_FAILURE BinaryOp: %s\n", why);
    return 1;
}

static int check(const ncnn::Mat& actual, const ncnn::Mat& a, const ncnn::Mat& b, int type, bool scalar)
{
    if (actual.empty() || actual.dims != 2 || actual.w != a.w || actual.h != a.h || actual.elempack != 1 || actual.elembits() != 32)
        return infra("output shape/storage");
    for (int y = 0; y < a.h; ++y)
        for (int x = 0; x < a.w; ++x)
        {
            const double av = a.row(y)[x];
            const double bv = scalar ? -3.0 : b.row(b.h == 1 ? 0 : y)[b.w == 1 ? 0 : x];
            const double lhs = type == 18 ? bv : av, rhs = type == 18 ? av : bv;
            const double expected = lhs - std::floor(lhs / rhs) * rhs;
            const double got = actual.row(y)[x];
            if (!std::isfinite(got) || std::fabs(got - expected) > 1e-4)
            {
                std::fprintf(stderr, "NUMERICAL_MISMATCH BinaryOp type=%d x=%d y=%d lhs=%g rhs=%g expected=%g got=%g\n",
                             type, x, y, lhs, rhs, expected, got);
                return 2;
            }
        }
    return 0;
}

static void fill(ncnn::Mat& m, bool first)
{
    static const float values[] = {5.f, -5.f, 6.f, -6.f, 1.5f, -1.5f, 2.5f, -2.5f, 2.f, -2.f};
    static const float divisors[] = {3.f, 3.f, -3.f, -3.f, 2.f, -2.f, -2.5f, 2.5f, -1.f, 1.f};
    for (int y = 0; y < m.h; ++y)
        for (int x = 0; x < m.w; ++x)
            m.row(y)[x] = (first ? values : divisors)[(x + y * 3) % 10];
}

static ncnn::ParamDict params(int type, bool scalar)
{
    ncnn::ParamDict pd;
    pd.set(0, type); pd.set(1, int(scalar)); pd.set(2, -3.f);
    return pd;
}

#if !AGENT_REMAINDER_VULKAN
int main()
{
    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = opt.use_packing_layout = false;
    opt.use_fp16_storage = opt.use_fp16_packed = opt.use_fp16_arithmetic = false;
    opt.use_bf16_storage = opt.use_bf16_packed = false;
    int count = 0;
    for (int selected = 0; selected <= 1; ++selected)
        for (int type = 17; type <= 18; ++type)
            for (int mode = 0; mode < 4; ++mode)
            {
                ncnn::Mat a(29, 4), b(mode == 1 ? 1 : 29, mode == 2 ? 1 : 4);
                if (a.empty() || b.empty()) return infra("host allocation");
                fill(a, true); fill(b, false);
                const bool scalar = mode == 3;
                ncnn::Layer* op = selected ? ncnn::create_layer_cpu("BinaryOp") : new ncnn::BinaryOp;
                if (!op) return infra("layer allocation");
                int ret = op->load_param(params(type, scalar));
                if (!ret) ret = op->create_pipeline(opt);
                ncnn::Mat actual;
                if (!ret && scalar)
                {
                    actual = a.clone();
                    ret = actual.empty() ? -1 : op->forward_inplace(actual, opt);
                }
                else if (!ret)
                {
                    std::vector<ncnn::Mat> inputs{a, b}, outputs(1);
                    ret = op->forward(inputs, outputs, opt);
                    actual = outputs[0];
                }
                op->destroy_pipeline(opt);
                delete op;
                if (ret) return infra("CPU forward");
                ret = check(actual, a, b, type, scalar);
                if (ret) return ret;
                ++count;
            }
    std::fprintf(stderr, "PASS BinaryOp floor-mod %d CPU independent cases (generic/selected)\n", count);
    return count == 16 ? 0 : 1;
}
#else
static bool valid(const ncnn::Pipeline* p)
{
    return p && p->pipeline() != VK_NULL_HANDLE && p->local_size_x() && p->local_size_y() && p->local_size_z();
}
static int run_case(ncnn::VulkanDevice* device, int type, int pack, int mode, bool half)
{
    const bool scalar = mode == 3;
    ncnn::Mat a(29, 4), b(mode == 1 ? 1 : 29, mode == 2 ? 1 : 4);
    if (a.empty() || b.empty()) return infra("host allocation");
    fill(a, true); fill(b, false);
    ncnn::Option co;
    co.num_threads = 1;
    ncnn::Mat ap, bp, as, bs;
    ncnn::convert_packing(a, ap, pack, co);
    ncnn::convert_packing(b, bp, mode == 2 ? 1 : pack, co);
    if (half)
    {
        ncnn::cast_float32_to_float16(ap, as, co);
        ncnn::cast_float32_to_float16(bp, bs, co);
    }
    else { as = ap; bs = bp; }
    if (as.empty() || bs.empty() || as.elempack != pack || bs.elempack != (mode == 2 ? 1 : pack)
        || as.elembits() != (half ? 16 : 32) || bs.elembits() != as.elembits()) return infra("input packing");
    ncnn::VkBlobAllocator blob(device);
    ncnn::VkStagingAllocator staging(device);
    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = true;
    opt.use_packing_layout = pack != 1;
    opt.use_fp16_uniform = opt.use_fp16_packed = false;
    opt.use_fp16_storage = opt.use_fp16_arithmetic = half;
    opt.use_bf16_storage = opt.use_bf16_packed = false;
    opt.use_int8_storage = opt.use_int8_packed = opt.use_int8_arithmetic = false;
    opt.blob_vkallocator = opt.workspace_vkallocator = &blob;
    opt.staging_vkallocator = &staging;
    ncnn::BinaryOp_vulkan op;
    op.vkdev = device;
    if (!op.support_vulkan || op.load_param(params(type, scalar))) return infra("Vulkan load");
    struct Cleanup { ncnn::BinaryOp_vulkan& op; const ncnn::Option& opt; ~Cleanup() { op.destroy_pipeline(opt); } } cleanup{op,opt};
    if (op.create_pipeline(opt)) return infra("Vulkan pipeline creation");
    const ncnn::Pipeline* p = mode == 0 || scalar ? (pack == 1 ? op.pipeline_binaryop : op.pipeline_binaryop_pack4)
        : (pack == 1 ? op.pipeline_binaryop_broadcast[0] : mode == 2 ? op.pipeline_binaryop_broadcast_pack1to4[0] : op.pipeline_binaryop_broadcast_pack4[0]);
    if (!valid(p)) return infra("selected compute pipeline");
    ncnn::Mat readback;
    {
        ncnn::VkCompute cmd(device);
        ncnn::VkMat ga, gb, result;
        cmd.record_clone(as, ga, opt);
        if (!scalar) cmd.record_clone(bs, gb, opt);
        if (ga.empty() || ga.elempack != pack || ga.elembits() != as.elembits() || (!scalar && gb.empty())) return infra("Vulkan upload");
        const uint64_t before = cmd.pending_dispatch_total();
        int ret;
        if (scalar)
        {
            result = ga;
            ret = op.forward_inplace(result, cmd, opt);
        }
        else
        {
            std::vector<ncnn::VkMat> inputs{ga, gb}, outputs(1);
            ret = op.forward(inputs, outputs, cmd, opt);
            result = outputs[0];
        }
        if (ret || result.empty() || result.elempack != pack || result.elembits() != as.elembits()
            || cmd.pending_dispatch_total() <= before) return infra("Vulkan forward/dispatch");
        const uint64_t dispatches = cmd.pending_dispatch_total();
        cmd.record_clone(result, readback, opt);
        if (cmd.pending_dispatch_total() != dispatches || cmd.submit_and_wait()) return infra("Vulkan submit/readback");
    }
    if (readback.empty() || readback.elempack != pack || readback.elembits() != as.elembits()) return infra("readback storage");
    ncnn::Mat fp32, actual;
    if (half) ncnn::cast_float16_to_float32(readback, fp32, co); else fp32 = readback;
    ncnn::convert_packing(fp32, actual, 1, co);
    return check(actual, a, b, type, scalar);
}

static int run(ncnn::VulkanDevice* device)
{
    if (!device) return infra("a working Vulkan device is required");
    const auto& info = device->info;
    if (!info.support_fp16_storage() || !info.support_fp16_arithmetic()) return infra("required FP16 storage/arithmetic");
    if (std::getenv("AGENT_REQUIRE_LAVAPIPE") && (info.type() != 3 || (!std::strstr(info.device_name(), "llvmpipe") && !std::strstr(info.device_name(), "lavapipe")))) return infra("software Vulkan required");
    int count = 0;
    for (int type = 17; type <= 18; ++type)
        for (int pack = 1; pack <= 4; pack += 3)
            for (int mode = 0; mode < 4; ++mode)
                for (int half = 0; half < 2; ++half)
                {
                    std::fprintf(stderr, "RUN Vulkan floor-mod type=%d pack=%d mode=%d fp16=%d\n",type,pack,mode,half);
                    const int ret = run_case(device,type,pack,mode,half != 0);
                    if (ret) return ret;
                    ++count;
                }
    std::fprintf(stderr, "PASS BinaryOp floor-mod %d direct Vulkan cases\n", count);
    return count == 32 ? 0 : 1;
}
int main()
{
    ncnn::create_gpu_instance();
    int ret = run(ncnn::get_gpu_count() > 0 ? ncnn::get_gpu_device(0) : nullptr);
    ncnn::destroy_gpu_instance();
    return ret;
}
#endif
