#include "real_fft_grid.h"

#include <fftw3.h>
#include <mutex>

namespace librpa_int
{
namespace
{
std::mutex planner_mutex;
}

// The q-batch path consumes a complete real grid in place. Keep its packed
// FFTW layout separate from the general sparse and shifted spatial FFT.
struct RealFFTGrid::PackedPlan
{
    std::size_t stride;
    int workers;
    std::unique_ptr<double, decltype(&fftw_free)> buffers{nullptr, &fftw_free};
    fftw_plan handle = nullptr;

    ~PackedPlan()
    {
        if (handle)
        {
            std::lock_guard<std::mutex> lock(planner_mutex);
            fftw_destroy_plan(handle);
        }
    }
};

bool RealFFTGrid::prepare_plan(int size)
{
    constexpr std::size_t limit = 64 * 1024 * 1024;
    auto p = std::make_shared<PackedPlan>();
    const int output = dims[0] * dims[1] * (dims[2] / 2 + 1);
    p->stride = std::size_t(width) * (size + 2 * output);
    p->workers = std::min<std::size_t>(omp_get_max_threads(), limit / (sizeof(double) * p->stride));
    if (!p->workers) return false;
    p->buffers.reset(fftw_alloc_real(p->workers * p->stride));
    if (!p->buffers) return false;
    auto *in = p->buffers.get();
    auto *out = reinterpret_cast<fftw_complex *>(in + size * width);
    {
        std::lock_guard<std::mutex> lock(planner_mutex);
        p->handle = fftw_plan_many_dft_r2c(3, dims.data(), width, in, nullptr, width, 1, out,
                                           nullptr, width, 1, FFTW_ESTIMATE);
    }
    if (!p->handle) return false;
    plan = std::move(p);
    return true;
}

std::size_t RealFFTGrid::plan_bytes() const
{
    return plan->stride * plan->workers * sizeof(double);
}

void RealFFTGrid::execute_packed(const std::vector<double *> &planes, int elements, int threads,
                                 double spin) const
{
    if (!elements) return;
    const int size = static_cast<int>(planes.size());
    const int count = std::min({threads, plan->workers, 1 + (elements - 1) / width});
#pragma omp parallel for schedule(static) num_threads(count)
    for (std::size_t e = 0; e < std::size_t(elements); e += width)
    {
        const int len = std::min<std::size_t>(elements - e, width);
        auto *in = plan->buffers.get() + omp_get_thread_num() * plan->stride;
        auto *out = reinterpret_cast<fftw_complex *>(in + size * width);
        if (len < width) std::fill_n(in, size * width, 0.);
        for (int r = 0; r < size; ++r) std::copy_n(planes[r] + e, len, in + r * width);
        fftw_execute_dft_r2c(plan->handle, in, out);
        for (const auto &[i, j] : modes)
        {
            if (i > j) continue;
            // FFTW uses a negative exponent. For +q use conj(F(q)) when
            // stored, or F(-q) from the Hermitian half otherwise.
            const bool stored = i % dims[2] <= dims[2] / 2;
            const int k = stored ? i : j;
            const int h = k / dims[2] * (dims[2] / 2 + 1) + k % dims[2];
            const auto *values = out + h * width;
            for (int a = 0; a < len; ++a) planes[i][e + a] = spin * values[a][0];
            if (i < j)
                for (int a = 0; a < len; ++a)
                    planes[j][e + a] = (stored ? -spin : spin) * values[a][1];
        }
    }
}
}  // namespace librpa_int
