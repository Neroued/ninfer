#include "radix_tree.h"

namespace ninfer::context {

void NodeLruList::push_back(FlatMap<NodeId, PrefixNode>& nodes, NodeId id, LruKind kind) {
    const std::size_t k = static_cast<std::size_t>(kind);
    auto it             = nodes.find(id);
    if (it == nodes.end()) return;
    auto& link = it->second.lru[k];
    if (link.in_list) return;

    link.prev    = tail_;
    link.next    = kInvalidId;
    link.in_list = true;
    if (tail_ != kInvalidId) {
        nodes.at(tail_).lru[k].next = id;
    } else {
        head_ = id;
    }
    tail_ = id;
    ++size_;
}

void NodeLruList::remove(FlatMap<NodeId, PrefixNode>& nodes, NodeId id, LruKind kind) {
    const std::size_t k = static_cast<std::size_t>(kind);
    auto it             = nodes.find(id);
    if (it == nodes.end()) return;
    auto& link = it->second.lru[k];
    if (!link.in_list) return;

    if (link.prev != kInvalidId) {
        nodes.at(link.prev).lru[k].next = link.next;
    } else {
        head_ = link.next;
    }
    if (link.next != kInvalidId) {
        nodes.at(link.next).lru[k].prev = link.prev;
    } else {
        tail_ = link.prev;
    }
    link.prev    = kInvalidId;
    link.next    = kInvalidId;
    link.in_list = false;
    if (size_ > 0) --size_;
}

void NodeLruList::touch(FlatMap<NodeId, PrefixNode>& nodes, NodeId id, LruKind kind) {
    const std::size_t k = static_cast<std::size_t>(kind);
    auto it             = nodes.find(id);
    if (it == nodes.end()) return;
    if (!it->second.lru[k].in_list || tail_ == id) return;
    remove(nodes, id, kind);
    push_back(nodes, id, kind);
}

} // namespace ninfer::context
