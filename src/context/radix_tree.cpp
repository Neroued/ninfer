#include "radix_tree.h"

namespace ninfer::context {

void NodeLruList::push_back(FlatMap<NodeId, PrefixNode>& nodes, NodeId id, LruKind kind) {
    const std::size_t slot  = lru_slot_of(kind);
    const std::uint8_t ktag = static_cast<std::uint8_t>(kind);
    auto& link              = nodes.at(id).lru[slot];
    if (link.in_list) return;

    link.prev                   = tail_;
    link.next                   = kInvalidId;
    link.in_list                = true;
    nodes.at(id).lru_kind[slot] = ktag;

    if (tail_ != kInvalidId) {
        nodes.at(tail_).lru[slot].next = id;
    } else {
        head_ = id;
    }
    tail_ = id;
    ++size_;
}

void NodeLruList::remove(FlatMap<NodeId, PrefixNode>& nodes, NodeId id, LruKind kind) {
    const std::size_t slot  = lru_slot_of(kind);
    const std::uint8_t ktag = static_cast<std::uint8_t>(kind);
    auto& node              = nodes.at(id);
    auto& link              = node.lru[slot];
    if (!link.in_list || node.lru_kind[slot] != ktag) return;

    if (link.prev != kInvalidId) {
        nodes.at(link.prev).lru[slot].next = link.next;
    } else {
        head_ = link.next;
    }
    if (link.next != kInvalidId) {
        nodes.at(link.next).lru[slot].prev = link.prev;
    } else {
        tail_ = link.prev;
    }

    link.prev          = kInvalidId;
    link.next          = kInvalidId;
    link.in_list       = false;
    node.lru_kind[slot] = kNoLruKind;
    --size_;
}

void NodeLruList::touch(FlatMap<NodeId, PrefixNode>& nodes, NodeId id, LruKind kind) {
    const std::size_t slot  = lru_slot_of(kind);
    const std::uint8_t ktag = static_cast<std::uint8_t>(kind);
    const auto& node        = nodes.at(id);
    if (!node.lru[slot].in_list || node.lru_kind[slot] != ktag || tail_ == id) return;
    remove(nodes, id, kind);
    push_back(nodes, id, kind);
}

} // namespace ninfer::context
