#include "ninfer/protocol/types.h"

#include "ninfer/error.h"

#include <chrono>
#include <list>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace ninfer::protocol {
namespace {

std::size_t estimate_record_bytes(const StoredResponseRecord& r) noexcept {
    std::size_t bytes = r.response_id.size() + r.model.size() + r.compact_json_utf8.size() + 64;
    if (r.reasoning_effort) bytes += r.reasoning_effort->size();
    bytes += r.input_items.size() * sizeof(ResponseInputItem);
    for (const auto& item : r.input_items) bytes += item.id.size() + item.json_utf8.size();
    for (const auto& m : r.conversation_history) {
        bytes += m.role.size() + m.content.size() + m.tool_call_id.size() + m.name.size() + 32;
        bytes += m.reasoning_content.size();
        for (const auto& part : m.parts) bytes += sizeof(ContentPart) + part.text.size();
        for (const auto& med : m.media) { bytes += med.kind.size() + med.uri.size() + 24; }
        for (const auto& tc : m.tool_calls) {
            bytes += tc.wire_namespace.size() + tc.wire_name.size();
            bytes += tc.id.size() + tc.name.size() + tc.arguments_json.size() + 32;
        }
    }
    return bytes;
}

} // namespace

struct InMemoryResponseStore::Impl {
    using Clock = std::chrono::steady_clock;

    struct Entry {
        StoredResponseRecord record;
        std::size_t bytes = 0;
        Clock::time_point expires_at{};
    };

    std::size_t max_entries = 4096;
    std::size_t max_bytes   = std::size_t{64} * 1024 * 1024;
    std::chrono::seconds ttl{3600};
    mutable std::size_t cur_bytes = 0;
    mutable std::mutex mu;
    mutable std::list<Entry> lru;
    mutable std::unordered_map<std::string, std::list<Entry>::iterator> index;

    bool is_expired(const Entry& e, Clock::time_point now) const noexcept {
        return ttl.count() > 0 && now >= e.expires_at;
    }

    void erase_iter_locked(std::unordered_map<std::string, std::list<Entry>::iterator>::iterator it)
        const {
        cur_bytes = cur_bytes >= it->second->bytes ? cur_bytes - it->second->bytes : 0;
        lru.erase(it->second);
        index.erase(it);
    }

    void evict_if_needed_locked(Clock::time_point now) const {
        while (!lru.empty() && is_expired(lru.back(), now)) {
            const auto& victim = lru.back();
            cur_bytes          = cur_bytes >= victim.bytes ? cur_bytes - victim.bytes : 0;
            index.erase(victim.record.response_id);
            lru.pop_back();
        }
        while (!lru.empty() && (index.size() > max_entries || cur_bytes > max_bytes)) {
            const auto& victim = lru.back();
            cur_bytes          = cur_bytes >= victim.bytes ? cur_bytes - victim.bytes : 0;
            index.erase(victim.record.response_id);
            lru.pop_back();
        }
    }
};

InMemoryResponseStore::InMemoryResponseStore(std::size_t max_entries, std::size_t max_bytes,
                                             std::chrono::seconds ttl)
    : impl_(std::make_unique<Impl>()) {
    impl_->max_entries = max_entries == 0 ? 1 : max_entries;
    impl_->max_bytes   = max_bytes == 0 ? 1024 : max_bytes;
    impl_->ttl         = ttl;
}

InMemoryResponseStore::~InMemoryResponseStore() = default;

void InMemoryResponseStore::put(StoredResponseRecord record) {
    const std::size_t bytes = estimate_record_bytes(record);
    if (bytes > impl_->max_bytes)
        throw RequestError(RequestErrorKind::PayloadTooLarge,
                           "response exceeds configured state store memory budget", "store",
                           RequestErrorSource::Request);
    const auto now = Impl::Clock::now();
    std::lock_guard lk(impl_->mu);
    const auto it = impl_->index.find(record.response_id);
    if (it != impl_->index.end()) { impl_->erase_iter_locked(it); }
    const std::string key = record.response_id;
    impl_->lru.push_front(Impl::Entry{std::move(record), bytes, now + impl_->ttl});
    impl_->index[key] = impl_->lru.begin();
    impl_->cur_bytes += bytes;
    impl_->evict_if_needed_locked(now);
}

std::optional<StoredResponseRecord> InMemoryResponseStore::get(std::string_view id) const {
    const auto now = Impl::Clock::now();
    std::lock_guard lk(impl_->mu);
    const auto it = impl_->index.find(std::string(id));
    if (it == impl_->index.end()) return std::nullopt;
    if (impl_->is_expired(*it->second, now)) {
        impl_->erase_iter_locked(it);
        return std::nullopt;
    }
    // True LRU: promote accessed item to front of list!
    impl_->lru.splice(impl_->lru.begin(), impl_->lru, it->second);
    return it->second->record;
}

bool InMemoryResponseStore::erase(std::string_view id) {
    std::lock_guard lk(impl_->mu);
    const auto it = impl_->index.find(std::string(id));
    if (it == impl_->index.end()) return false;
    impl_->erase_iter_locked(it);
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
