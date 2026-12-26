#pragma once

#include <cstddef>
#include <deque>
#include <vector>

#include "matrix_map.h"

namespace librpa_int
{
namespace qsgw
{

struct SpinKHamiltonianResidual
{
    double l2 = 0.0;
    double maximum = 0.0;
};

// Norms of H_out - H_in on the SCF grid, before mixing.
SpinKHamiltonianResidual measure_spin_k_hamiltonian_residual(
    const SpinKMatrixMap& output,
    const SpinKMatrixMap& input);

// H_next = H_in + beta * (H_out - H_in); beta=1 accepts H_out.
// The driver owns the current Hamiltonians and uses the same beta on grid/path.
SpinKMatrixMap mix_spin_k_hamiltonian(
    const SpinKMatrixMap& input,
    const SpinKMatrixMap& output,
    double beta);

// Fixed-basis Pulay/DIIS mixer on Hermitian SpinKMatrixMap grid residuals.
// Applies the exact same real DIIS weights to the optional band-path channel so
// grid and path converge to the same fixed point without gauge ambiguity.
class FixedBasisPulayMixer
{
public:
    explicit FixedBasisPulayMixer(double beta = 0.5, std::size_t max_history = 6);

    SpinKMatrixMap advance(
        const SpinKMatrixMap& input,
        const SpinKMatrixMap& output,
        const SpinKMatrixMap* band_input = nullptr,
        const SpinKMatrixMap* band_output = nullptr,
        SpinKMatrixMap* band_mixed = nullptr,
        std::vector<int> active_window = {});

    void reset();
    const std::vector<double>& last_weights() const { return last_weights_; }
    std::size_t history_size() const { return samples_.size(); }

private:
    struct Sample
    {
        SpinKMatrixMap residual;
        SpinKMatrixMap damped;
        SpinKMatrixMap band_damped;
        std::vector<int> active_window;
        bool has_band = false;
    };

    std::vector<double> solve_weights() const;

    double beta_ = 0.5;
    std::size_t max_history_ = 6;
    std::deque<Sample> samples_;
    std::deque<std::deque<double>> gram_;
    std::vector<double> last_weights_;
};

} // namespace qsgw
} // namespace librpa_int
