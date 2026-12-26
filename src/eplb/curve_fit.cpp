#include "ninfer/eplb/planner.h"

#include <limits>
#include <numeric>
#include <stdexcept>

namespace ninfer::eplb {
namespace {
using Row = std::array<double, 4>; // Three regressors followed by the response.

// Each face of the nonnegative orthant has a three-column (or smaller) unconstrained
// least-squares problem. Singular faces have an equivalent solution on a smaller face.
std::array<double, 3> nnls(const std::vector<Row>& rows) {
    std::array<std::array<long double, 4>, 3> normal{};
    for (const auto& row : rows) {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 4; ++j) normal[i][j] += static_cast<long double>(row[i]) * row[j];
    }
    double minimum = std::numeric_limits<double>::infinity();
    std::array<double, 3> best{};
    for (unsigned mask = 0; mask < 8; ++mask) {
        auto a = normal;
        for (int i = 0; i < 3; ++i) {
            if (mask & (1U << i)) continue;
            a[i]    = {};
            a[i][i] = 1;
        }
        bool feasible = true;
        for (int i = 0; i < 3; ++i) {
            for (int j = i + 1; j < 3; ++j)
                if (std::abs(a[j][i]) > std::abs(a[i][i])) std::swap(a[i], a[j]);
            const auto pivot = a[i][i];
            if (pivot == 0) {
                feasible = false;
                break;
            }
            for (int k = i; k < 4; ++k) a[i][k] /= pivot;
            for (int j = 0; j < 3; ++j) {
                if (j == i) continue;
                const auto factor = a[j][i];
                for (int k = i; k < 4; ++k) a[j][k] -= factor * a[i][k];
            }
        }
        std::array<double, 3> coeff{};
        for (int i = 0; i < 3; ++i) {
            coeff[i] = static_cast<double>(a[i][3]);
            if (coeff[i] < 0) feasible = false;
        }
        if (!feasible) continue;
        double loss = 0;
        for (const auto& row : rows) {
            const double err = std::inner_product(coeff.begin(), coeff.end(), row.begin(), -row[3]);
            loss += err * err;
        }
        if (loss < minimum) {
            best    = coeff;
            minimum = loss;
        }
    }
    return best;
}

void isotonic(std::array<double, kProbeAnchorCount>& values) {
    struct Block {
        double sum;
        int size;

        double mean() const { return sum / size; }
    };

    std::vector<Block> blocks;
    for (const auto value : values) {
        blocks.push_back({value, 1});
        while (blocks.size() > 1 && blocks[blocks.size() - 2].mean() > blocks.back().mean()) {
            const auto last = blocks.back();
            blocks.pop_back();
            blocks.back().sum += last.sum;
            blocks.back().size += last.size;
        }
    }
    auto dst = values.begin();
    for (const auto& b : blocks) dst = std::fill_n(dst, b.size, b.mean());
}

void fit_tail(CalibratedCurve& c) {
    const auto& x   = c.xs;
    const auto& y   = c.t_hat;
    const auto knee = std::lower_bound(y.begin(), y.end(), 1.15 * y.front());
    if (knee != y.end()) c.n_knee = x[knee - y.begin()];
    double sx = 0, sy = 0, sxx = 0, sxy = 0, n = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (x[i] < c.n_knee) continue;
        sx += x[i];
        sy += y[i];
        sxx += x[i] * x[i];
        sxy += x[i] * y[i];
        ++n;
    }
    c.tail_slope    = std::max(c.k_metro, n > 1 ? (n * sxy - sx * sy) / (n * sxx - sx * sx) : 0.);
    const auto goal = 1.6 * y.front();
    const auto i = static_cast<std::size_t>(std::lower_bound(y.begin(), y.end(), goal) - y.begin());
    if (!i)
        c.n_split = x.front();
    else if (i < x.size())
        c.n_split = x[i - 1] + (goal - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1]);
    else if (c.tail_slope > 0)
        c.n_split = x.back() + (goal - y.back()) / c.tail_slope;
    else
        c.n_split = std::numeric_limits<double>::max(); // A truly flat curve never splits.
}
} // namespace

std::vector<std::uint32_t> build_probe_a_expert_grid(std::uint32_t local, std::uint32_t /*top_k*/) {
    if (local <= 5) {
        std::vector<std::uint32_t> grid(local);
        std::iota(grid.begin(), grid.end(), 1U);
        return grid;
    }
    const auto low = std::max(2U, std::min(local - 4U, local / 4U));
    std::vector<std::uint32_t> grid;
    for (int i = 0; i <= 4; ++i) {
        grid.push_back(static_cast<std::uint32_t>(std::round(low + (local - low) * (i / 4.0))));
    }
    return grid;
}

// The GPU probe supplies K separately since a clamped E_grid need not start at K.
CalibratedCurve fit_three_probe_curve(const ThreeProbeMeasurements& data) {
    const auto& [grid, lat] = data.probe_a;
    const auto k            = data.top_k ? data.top_k : (grid.empty() ? 0U : grid.front());
    if (!k || grid.empty() || !grid.front() || lat.size() != grid.size() * kProbeAnchorCount ||
        std::adjacent_find(grid.begin(), grid.end(), std::greater_equal<>()) != grid.end()) {
        throw std::invalid_argument("Invalid EPLB Probe A grid or latency matrix");
    }
    CalibratedCurve c;
    // Fit a free intercept per anchor. Centering removes fixed latency, and the
    // full grid gives each wave discontinuity leverage proportional to its span.
    const double mean = std::accumulate(grid.begin(), grid.end(), 0.) / grid.size();
    double variance = 0;
    for (auto e : grid) variance += (e - mean) * (e - mean);
    for (std::size_t j = 0; j < kProbeAnchorCount; ++j) {
        double covariance = 0;
        for (std::size_t i = 0; i < grid.size(); ++i)
            covariance += (grid[i] - mean) * (lat[i * kProbeAnchorCount + j] - lat[j]);
        c.t_hat[j] = std::max(0., variance ? covariance / variance : lat[j] / grid.front());
    }
    isotonic(c.t_hat);
    std::vector<Row> metro, residual;
    auto point = [&](double y, double active, double hits, double step, double sum, double peak) {
        if (!std::isfinite(y) || y <= 0) throw std::invalid_argument("Invalid probe latency");
        const double w = 1.0 / std::max(y, 1e-3);
        metro.push_back({w, active * w, hits * w, y * w});
        residual.push_back({w, step * w, peak * w, (y - sum) * w});
    };
    for (std::size_t i = 0; i < grid.size(); ++i) {
        for (std::size_t j = 0; j < kProbeAnchorCount; ++j) {
            const auto n    = kProbeAnchors[j];
            const auto hits = grid[i] * n;
            const auto step = data.probe_a_tokens[j] ? data.probe_a_tokens[j]
                                                     : std::max({8U, n, (hits + k - 1) / k});
            point(lat[i * kProbeAnchorCount + j], grid[i], hits, step, grid[i] * c.t_hat[j],
                  c.t_hat[j]);
        }
    }
    for (const auto& [m, e, y] : data.probe_b) {
        if (!e || m < e) throw std::invalid_argument("Invalid Probe B counts");
        const double low  = c.eval_expert(m / e);
        const double high = c.eval_expert((m + e - 1) / e);
        point(y, e, m, m, (e - m % e) * low + (m % e) * high, high);
    }
    for (const auto& [e, b, h, y] : data.probe_c) {
        const auto hits = e * b + h;
        const double bg = c.eval_expert(b), hot = c.eval_expert(h);
        point(y, e + 1, hits, std::max(h, (hits + k - 1) / k), e * bg + hot, std::max(bg, hot));
    }
    // As in Exp-4, B separates active count from assignment count in the joint METRO fit.
    c.k_metro      = nnls(metro)[2];
    const auto fit = nnls(residual);
    c.t_fixed_0    = fit[0];
    c.alpha_T      = fit[1];
    c.beta_tail    = fit[2];
    fit_tail(c);
    return c;
}
} // namespace ninfer::eplb
