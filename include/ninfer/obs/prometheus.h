#pragma once

#include "ninfer/obs/collectors.h"

namespace ninfer::obs {

// The service owns the snapshot for the duration of the scrape. Histograms
// are independent samples taken when the view is assembled.
template <class Snapshot>
struct PrometheusView {
    const Snapshot& snapshot;
    HistogramSnapshot ttft        = TtftHistogram{}.snapshot();
    HistogramSnapshot tpot        = TpotHistogram{}.snapshot();
    HistogramSnapshot e2e         = E2eHistogram{}.snapshot();
    HistogramSnapshot queue       = QueueHistogram{}.snapshot();
    HistogramSnapshot pd_transfer = PdTransferHistogram{}.snapshot();
};

using ServePrometheusView  = PrometheusView<ServeSnapshot>;
using RouterPrometheusView = PrometheusView<RouterSnapshot>;

[[nodiscard]] std::string render_prometheus_metrics(const ServePrometheusView& view);
[[nodiscard]] std::string render_prometheus_metrics(const RouterPrometheusView& view);

} // namespace ninfer::obs
