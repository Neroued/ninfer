#include "ninfer/protocol/types.h"

#include <list>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace ninfer::protocol {
namespace {

std::size_t estimate_record_bytes(const StoredResponseRecord& r) noexcept {
    std::size_t bytes = r.response_id.size() + r.model.size() + r.compact_json_utf8.size() + 64;
    for (const auto& m : r.conversation_history) { bytes += m.role.size() + m.content.size() + 32; }
    return bytes;
}

} // namespace

struct InMemoryResponseStore::Impl {
    struct Entry {
        StoredResponseRecord record;
        std::size_t bytes = 0;
    };

    std::size_t max_entries = 4096;
    std::size_t max_bytes   = std::size_t{64} * 1024 * 1024;
    std::size_t cur_bytes   = 0;
    mutable std::mutex mu;
    std::list<Entry> lru;
    std::unordered_map<std::string, std::list<Entry>::iterator> index;

    void evict_if_needed() {
        while (!lru.empty() && (index.size() > max_entries || cur_bytes > max_bytes)) {
            const auto& victim = lru.back();
            cur_bytes          = cur_bytes >= victim.bytes ? cur_bytes - victim.bytes : 0;
            index.erase(victim.record.response_id);
            lru.pop_back();
        }
    }
};

InMemoryResponseStore::InMemoryResponseStore(std::size_t max_entries, std::size_t max_bytes)
    : impl_(std::make_unique<Impl>()) {
    impl_->max_entries = max_entries == 0 ? 1 : max_entries;
    impl_->max_bytes   = max_bytes == 0 ? 1024 : max_bytes;
}

InMemoryResponseStore::~InMemoryResponseStore() = default;

void InMemoryResponseStore::put(StoredResponseRecord record) {
    const std::size_t bytes = estimate_record_bytes(record);
    std::lock_guard lk(impl_->mu);
    const auto it = impl_->index.find(record.response_id);
    if (it != impl_->index.end()) {
        impl_->cur_bytes =
            impl_->cur_bytes >= it->second->bytes ? impl_->cur_bytes - it->second->bytes : 0;
        impl_->lru.erase(it->second);
        impl_->index.erase(it);
    }
    const std::string key = record.response_id;
    impl_->lru.push_front(Impl::Entry{std::move(record), bytes});
    impl_->index[key] = impl_->lru.begin();
    impl_->cur_bytes += bytes;
    impl_->evict_if_needed();
}

std::optional<StoredResponseRecord> InMemoryResponseStore::get(std::string_view id) const {
    std::lock_guard lk(impl_->mu);
    const auto it = impl_->index.find(std::string(id));
    if (it == impl_->index.end()) return std::nullopt;
    return it->second->record;
}

bool InMemoryResponseStore::erase(std::string_view id) {
    std::lock_guard lk(impl_->mu);
    const auto it = impl_->index.find(std::string(id));
    if (it == impl_->index.end()) return false;
    impl_->cur_bytes =
        impl_->cur_bytes >= it->second->bytes ? impl_->cur_bytes - it->second->bytes : 0;
    impl_->lru.erase(it->second);
    impl_->index.erase(it);
    return true;
}

std::size_t InMemoryResponseStore::size() const noexcept {
    std::lock_guard lk(impl_->mu);
    return impl_->index.size();
}

std::size_t InMemoryResponseStore::approx_bytes() const noexcept {
    std::lock_guard lk(impl_->mu);
    return impl_->cur_bytes;
}

} // namespace ninfer::protocol
