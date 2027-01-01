// Direct ARM InstanceNorm FP16 regression. No generic layer or skipped success.
#include "cpu.h"
#include "instancenorm_arm.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

#if !NCNN_ARM82
#error ARMv8.2 FP16 support required
#endif

static int run_case(int pack, int width, int pattern, bool affine)
{
    const int c = 8;
    const float eps = 1e-5f;
    ncnn::Mat input(width, 1, c), expected(width, 1, c), weights[2] = {ncnn::Mat(c), ncnn::Mat(c)};
    if (input.empty() || expected.empty() || weights[0].empty() || weights[1].empty()) return 1;
    const float means[] = {100.f,-100.f,29.484375f,100.0625f,10000.f,-60000.f,1024.f,4096.f};
    for (int q = 0; q < c; q++)
    {
        float* v = input.channel(q);
        float* e = expected.channel(q);
        weights[0][q] = (q % 2 ? -1.f : 1.f) * (1.f + q * 0.0625f);
        weights[1][q] = (q + 1) * 0.0078125f;
        double sum = 0.;
        for (int x = 0; x < width; x++)
        {
            v[x] = pattern == 0 ? means[q] : pattern == 1 ? 100.f + ((x+q)%5)*0.0625f : (x==0 ? 65504.f : (x%2 ? 0.875f : 1.125f));
            sum += v[x];
        }
        const double mean = sum / width;
        double var = 0.;
        for (int x = 0; x < width; x++) var += (v[x]-mean)*(v[x]-mean);
        const double denom = std::sqrt(var / width + eps);
        for (int x = 0; x < width; x++)
            e[x] = float((v[x]-mean)/denom * (affine ? weights[0][q] : 1.f) + (affine ? weights[1][q] : 0.f));
    }
    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_packing_layout = pack != 1;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = true;
    opt.use_fp16_arithmetic = pack == 8;
    opt.use_bf16_packed = opt.use_bf16_storage = false;
    ncnn::Mat packed, half;
    ncnn::convert_packing(input, packed, pack);
    ncnn::cast_float32_to_float16(packed, half);
    if (half.empty() || half.elempack != pack || half.elembits() != 16 || half.c*pack != c) return 1;
    ncnn::InstanceNorm_arm op;
    ncnn::ParamDict pd;
    pd.set(0, affine ? c : 0); pd.set(1, eps); pd.set(2, int(affine));
    ncnn::ModelBinFromMatArray mb(weights);
    if (!op.support_fp16_storage || !op.support_packing || op.load_param(pd) || op.load_model(mb)) return 1;
    if (op.create_pipeline(opt)) return 1;
    const int rc = op.forward_inplace(half, opt);
    op.destroy_pipeline(opt);
    if (rc || half.elempack != pack || half.elembits() != 16) return 1;
    ncnn::Mat fp32, result;
    ncnn::cast_float16_to_float32(half, fp32);
    ncnn::convert_packing(fp32, result, 1);
    if (result.empty() || result.elempack != 1 || result.elembits() != 32 || result.c != c || result.w != width) return 1;
    for (int q = 0; q < c; q++)
    {
        const float* a = result.channel(q);
        const float* e = expected.channel(q);
        for (int x = 0; x < width; x++)
        {
            if (!std::isfinite(a[x]) || std::fabs(a[x] - e[x]) > 0.003f * std::max(1.f, std::fabs(e[x])))
            {
                fprintf(stderr, "NUMERICAL_MISMATCH ARM InstanceNorm pack=%d width=%d pattern=%d affine=%d q=%d x=%d expected=%.9g got=%.9g\n",pack,width,pattern,affine,q,x,e[x],a[x]);
                return 2;
            }
        }
    }
    fprintf(stderr, "PASS ARM InstanceNorm pack=%d width=%d pattern=%d affine=%d\n",pack,width,pattern,affine);
    return 0;
}

int main()
{
    if (!ncnn::cpu_support_arm_asimdhp()) { fprintf(stderr, "native ARM FP16 arithmetic required\n"); return 1; }
    const int packs[] = {1,4,8};
    const int widths[] = {1,7,8,9,35,1027};
    int count=0;
    for (int pack : packs)
        for (int width : widths)
            for (int pattern=0;pattern<3;pattern++)
                for (int affine=0;affine<2;affine++)
                {
                    const int rc=run_case(pack,width,pattern,affine!=0);
                    if (rc) return rc;
                    ++count;
                }
    fprintf(stderr,"PASS ARM InstanceNorm %d native half-storage cases\n",count);
    return 0;
}
