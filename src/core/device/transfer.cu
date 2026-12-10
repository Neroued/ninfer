#include "ninfer/core/transfer.h"
#include "cuda_bridge.h"

#include <stdexcept>
#include <string>

namespace ninfer {
namespace {

bool same_address_space(ConstMemorySpan left, ConstMemorySpan right) noexcept {
    if (is_device_memory(left.kind) && is_device_memory(right.kind)) {
        return left.device_id == right.device_id;
    }
    return !is_device_memory(left.kind) && !is_device_memory(right.kind);
}

cudaMemcpyKind validate_copy(MemorySpan destination, ConstMemorySpan source,
                             std::int32_t device_id, bool asynchronous) {
    validate_memory_span(destination);
    validate_memory_span(source);
    if (destination.bytes != source.bytes) {
        throw std::invalid_argument("copy spans must have equal byte lengths");
    }
    for (const auto memory : {static_cast<ConstMemorySpan>(destination), source}) {
        if (is_device_memory(memory.kind) && memory.device_id != device_id) {
            throw std::invalid_argument("copy memory does not belong to the execution device");
        }
        if (asynchronous && memory.kind == MemoryKind::Cpu) {
            throw std::invalid_argument("asynchronous copy requires pinned host memory");
        }
    }
    const bool src_dev = is_device_memory(source.kind);
    const bool dst_dev = is_device_memory(destination.kind);
    if (!src_dev && !dst_dev) {
        throw std::invalid_argument("use CPU copy_bytes for host-to-host transfer");
    }
    if (src_dev && dst_dev) {
        const auto src = reinterpret_cast<std::uintptr_t>(source.data);
        const auto dst = reinterpret_cast<std::uintptr_t>(destination.data);
        if (src != dst && (src < dst ? dst - src : src - dst) < source.bytes) {
            throw std::invalid_argument("CUDA copy spans must not partially overlap");
        }
        return cudaMemcpyDeviceToDevice;
    }
    return !src_dev ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
}

void enqueue(MemorySpan destination, ConstMemorySpan source, cudaMemcpyKind kind,
             ExecutionView execution) {
    if (source.bytes == 0 ||
        (source.data == destination.data && same_address_space(source, destination))) {
        return;
    }
    const auto error =
        cudaMemcpyAsync(destination.data, source.data, source.bytes, kind, cuda_stream_of(execution));
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA copy: ") + cudaGetErrorString(error));
    }
}

void validate_host_copy(MemorySpan destination, MappedHostView source, std::int32_t device_id) {
    validate_memory_span(destination);
    validate_memory_span(source.host);
    if (!is_device_memory(destination.kind) || destination.device_id != device_id ||
        source.device_id != device_id || source.host.kind != MemoryKind::HostPinned ||
        (source.host.bytes != 0 && source.device_address == nullptr)) {
        throw std::invalid_argument("H2D copy requires a registered source for its CUDA device");
    }
}

void check_copy(cudaError_t error) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA host copy: ") + cudaGetErrorString(error));
    }
}

} // namespace

void copy_bytes_async(MemorySpan destination, ConstMemorySpan source, ExecutionView execution) {
    const auto kind = validate_copy(destination, source, execution.device_id(), true);
    DeviceScope scope(execution.device_id());
    enqueue(destination, source, kind, execution);
}

void fill_bytes_async(MemorySpan destination, int byte_value, ExecutionView execution) {
    validate_memory_span(destination);
    if (!is_device_memory(destination.kind) || destination.device_id != execution.device_id()) {
        throw std::invalid_argument("fill_bytes_async requires device memory on execution device");
    }
    if (destination.bytes == 0) { return; }
    DeviceScope scope(execution.device_id());
    const auto error = cudaMemsetAsync(destination.data, byte_value, destination.bytes,
                                       cuda_stream_of(execution));
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA fill: ") + cudaGetErrorString(error));
    }
}

void copy_rows_async(MemorySpan destination, std::size_t destination_pitch, ConstMemorySpan source,
                     std::size_t source_pitch, std::size_t width, std::size_t rows,
                     ExecutionView execution) {
    validate_memory_span(destination);
    validate_memory_span(source);
    if (width == 0 || rows == 0) { return; }
    const auto fits = [&](std::size_t bytes, std::size_t pitch) {
        return width <= pitch && width <= bytes && rows - 1 <= (bytes - width) / pitch;
    };
    if (!fits(destination.bytes, destination_pitch) || !fits(source.bytes, source_pitch)) {
        throw std::out_of_range("pitched copy exceeds backing");
    }
    const auto kind = validate_copy(destination.subspan(0, width), source.subspan(0, width),
                                    execution.device_id(), true);
    if (same_address_space(destination, source)) {
        const auto dst       = reinterpret_cast<std::uintptr_t>(destination.data);
        const auto src       = reinterpret_cast<std::uintptr_t>(source.data);
        const auto dst_bytes = (rows - 1) * destination_pitch + width;
        const auto src_bytes = (rows - 1) * source_pitch + width;
        if (src <= dst ? dst - src < src_bytes : src - dst < dst_bytes) {
            throw std::invalid_argument("pitched copy spans overlap");
        }
    }
    DeviceScope scope(execution.device_id());
    CUDA_CHECK(cudaMemcpy2DAsync(destination.data, destination_pitch, source.data, source_pitch,
                                 width, rows, kind, cuda_stream_of(execution)));
}

void copy_bytes(MemorySpan destination, ConstMemorySpan source, ExecutionView execution) {
    const auto kind = validate_copy(destination, source, execution.device_id(), false);
    DeviceScope scope(execution.device_id());
    enqueue(destination, source, kind, execution);
    const auto error = cudaStreamSynchronize(cuda_stream_of(execution));
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA copy completion: ") + cudaGetErrorString(error));
    }
}

void copy_host_2d_async(MemorySpan destination, std::size_t destination_pitch,
                        MappedHostView source, std::size_t source_pitch, std::size_t width,
                        std::size_t rows, ExecutionView execution) {
    validate_host_copy(destination, source, execution.device_id());
    if (width == 0 || rows == 0) { return; }
    const auto fits = [&](std::size_t bytes, std::size_t pitch) {
        return width <= pitch && width <= bytes && rows - 1 <= (bytes - width) / pitch;
    };
    if (!fits(destination.bytes, destination_pitch) || !fits(source.host.bytes, source_pitch)) {
        throw std::out_of_range("pitched H2D copy exceeds backing");
    }
    DeviceScope scope(execution.device_id());
    check_copy(cudaMemcpy2DAsync(destination.data, destination_pitch, source.host.data,
                                 source_pitch, width, rows, cudaMemcpyHostToDevice,
                                 cuda_stream_of(execution)));
}

CopyBatch::CopyBatch(std::int32_t device_id, std::size_t capacity)
    : device_id_(device_id), source_spans_(capacity), destination_spans_(capacity),
      sources_(capacity), destinations_(capacity), sizes_(capacity) {
    if (device_id < 0 || capacity == 0) {
        throw std::invalid_argument("CopyBatch requires a valid device_id and positive capacity");
    }
}

bool CopyBatch::try_append(MemorySpan destination, ConstMemorySpan source) {
    (void)validate_copy(destination, source, device_id_, true);
    if (source.bytes == 0 ||
        (source.data == destination.data && same_address_space(source, destination))) {
        return true;
    }
    const auto overlaps = [](ConstMemorySpan left, ConstMemorySpan right) {
        if (!same_address_space(left, right)) { return false; }
        const auto l = reinterpret_cast<std::uintptr_t>(left.data);
        const auto r = reinterpret_cast<std::uintptr_t>(right.data);
        return l <= r ? r - l < left.bytes : l - r < right.bytes;
    };
    for (std::size_t i = 0; i < count_; ++i) {
        if (overlaps(destination, source_spans_[i]) ||
            overlaps(destination, destination_spans_[i]) ||
            overlaps(source, destination_spans_[i])) {
            return false;
        }
    }
    if (count_ != 0) {
        const auto last                  = count_ - 1;
        const auto& previous_source      = source_spans_[last];
        const auto& previous_destination = destination_spans_[last];
        if (previous_source.kind == source.kind && previous_source.device_id == source.device_id &&
            previous_destination.kind == destination.kind &&
            previous_destination.device_id == destination.device_id &&
            previous_source.data + previous_source.bytes == source.data &&
            previous_destination.data + previous_destination.bytes == destination.data) {
            source_spans_[last].bytes += source.bytes;
            destination_spans_[last].bytes += destination.bytes;
            sizes_[last] += source.bytes;
            return true;
        }
    }
    if (count_ == sources_.size()) { return false; }
    source_spans_[count_]      = source;
    destination_spans_[count_] = destination;
    sources_[count_]           = source.data;
    destinations_[count_]      = destination.data;
    sizes_[count_++]           = source.bytes;
    return true;
}

void CopyBatch::submit(ExecutionView execution) const {
    if (execution.device_id() != device_id_ || !cuda_stream_of(execution)) {
        throw std::invalid_argument("CopyBatch requires its device and an explicit stream");
    }
    if (count_ == 0) { return; }
    if (count_ == 1) {
        copy_bytes_async(destination_spans_[0], source_spans_[0], execution);
        return;
    }
    DeviceScope scope(device_id_);
#if (defined(CUDART_VERSION) && CUDART_VERSION >= 12080) || defined(NINFER_TARGET_IVCORE30)
    cudaMemcpyAttributes attributes{};
    attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    std::size_t first         = 0;
    CUDA_CHECK(cudaMemcpyBatchAsync(destinations_.data(), sources_.data(), sizes_.data(), count_,
                                    &attributes, &first, 1, cuda_stream_of(execution)));
#else
    for (std::size_t i = 0; i < count_; ++i) {
        copy_bytes_async(destination_spans_[i], source_spans_[i], execution);
    }
#endif
}

HostCopyBatch::HostCopyBatch(std::int32_t device_id, std::size_t capacity)
    : device_id_(device_id), sources_(capacity), destinations_(capacity), sizes_(capacity) {
    if (device_id < 0) {
        throw std::invalid_argument("HostCopyBatch requires a valid destination device_id");
    }
}

void HostCopyBatch::append(MemorySpan destination, MappedHostView source) {
    validate_host_copy(destination, source, device_id_);
    if (destination.bytes != source.host.bytes) {
        throw std::invalid_argument("H2D copy spans must have equal byte lengths");
    }
    if (source.host.bytes == 0) { return; }
    if (count_ == capacity()) {
        throw std::length_error("H2D batch descriptor capacity exceeded");
    }
    destinations_[count_] = destination.data;
    sources_[count_]      = source.device_address;
    sizes_[count_++]      = source.host.bytes;
}

void HostCopyBatch::submit(ExecutionView execution) const {
    if (execution.device_id() != device_id_ || !cuda_stream_of(execution)) {
        throw std::invalid_argument("HostCopyBatch requires its device and an explicit stream");
    }
    if (count_ == 0) { return; }
    DeviceScope scope(device_id_);
#if (defined(CUDART_VERSION) && CUDART_VERSION >= 12080) || defined(NINFER_TARGET_IVCORE30)
    cudaMemcpyAttributes attributes{};
    attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    std::size_t first         = 0;
    check_copy(cudaMemcpyBatchAsync(destinations_.data(), sources_.data(), sizes_.data(), count_,
                                    &attributes, &first, 1, cuda_stream_of(execution)));
#else
    for (std::size_t i = 0; i < count_; ++i) {
        check_copy(cudaMemcpyAsync(destinations_[i], sources_[i], sizes_[i],
                                   cudaMemcpyHostToDevice, cuda_stream_of(execution)));
    }
#endif
}

} // namespace ninfer
