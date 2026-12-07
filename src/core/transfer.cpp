#include "ninfer/core/transfer.h"

#include <cstring>
#include <stdexcept>

namespace ninfer {

void copy_bytes(MemorySpan destination, ConstMemorySpan source) {
    validate_memory_span(destination);
    validate_memory_span(source);
    if (!is_host_accessible(destination.kind) || !is_host_accessible(source.kind)) {
        throw std::invalid_argument("CPU copy requires host-accessible memory");
    }
    if (destination.bytes != source.bytes) {
        throw std::invalid_argument("copy spans must have equal byte lengths");
    }
    if (source.bytes != 0) {
        std::memmove(destination.data, source.data, source.bytes);
    }
}

} // namespace ninfer
