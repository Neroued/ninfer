#pragma once

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <new>
#include <span>
#include <type_traits>
#include <utility>

namespace ninfer {

// Stack-inline small vector avoiding heap allocations for up to N elements while growing
// seamlessly to heap beyond N. Safe for both trivial and non-trivial (move-only or copyable) T.
template <typename T, std::size_t N>
class SmallVector {
    static_assert(N >= 1, "SmallVector inline capacity N must be >= 1");

public:
    using value_type      = T;
    using size_type       = std::size_t;
    using difference_type = std::ptrdiff_t;
    using reference       = T&;
    using const_reference = const T&;
    using pointer         = T*;
    using const_pointer   = const T*;
    using iterator        = T*;
    using const_iterator  = const T*;

    SmallVector() noexcept : data_(inline_ptr()), size_(0), capacity_(N) {}

    explicit SmallVector(std::size_t count) : SmallVector() { resize(count); }

    SmallVector(std::size_t count, const T& value) : SmallVector() { assign(count, value); }

    explicit SmallVector(std::span<const T> sp) : SmallVector() {
        reserve(sp.size());
        for (const auto& v : sp) emplace_back(v);
    }

    SmallVector(std::initializer_list<T> init) : SmallVector() {
        reserve(init.size());
        for (const auto& v : init) emplace_back(v);
    }

    SmallVector(const SmallVector& other) : SmallVector() {
        reserve(other.size_);
        for (std::size_t i = 0; i < other.size_; ++i) emplace_back(other.data_[i]);
    }

    SmallVector& operator=(const SmallVector& other) {
        if (this == &other) return *this;
        clear();
        reserve(other.size_);
        for (std::size_t i = 0; i < other.size_; ++i) emplace_back(other.data_[i]);
        return *this;
    }

    SmallVector(SmallVector&& other) noexcept(std::is_nothrow_move_constructible_v<T>)
        : SmallVector() {
        move_from(std::move(other));
    }

    SmallVector& operator=(SmallVector&& other) noexcept(std::is_nothrow_move_constructible_v<T>) {
        if (this == &other) return *this;
        clear();
        deallocate_if_heap();
        data_     = inline_ptr();
        capacity_ = N;
        move_from(std::move(other));
        return *this;
    }

    ~SmallVector() {
        clear();
        deallocate_if_heap();
    }

    [[nodiscard]] bool is_inline() const noexcept {
        return static_cast<const void*>(data_) == static_cast<const void*>(storage_);
    }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    [[nodiscard]] T* data() noexcept { return data_; }
    [[nodiscard]] const T* data() const noexcept { return data_; }

    [[nodiscard]] iterator begin() noexcept { return data_; }
    [[nodiscard]] iterator end() noexcept { return data_ + size_; }
    [[nodiscard]] const_iterator begin() const noexcept { return data_; }
    [[nodiscard]] const_iterator end() const noexcept { return data_ + size_; }
    [[nodiscard]] const_iterator cbegin() const noexcept { return data_; }
    [[nodiscard]] const_iterator cend() const noexcept { return data_ + size_; }

    [[nodiscard]] T& operator[](std::size_t i) noexcept { return data_[i]; }
    [[nodiscard]] const T& operator[](std::size_t i) const noexcept { return data_[i]; }
    [[nodiscard]] T& front() noexcept { return data_[0]; }
    [[nodiscard]] const T& front() const noexcept { return data_[0]; }
    [[nodiscard]] T& back() noexcept { return data_[size_ - 1U]; }
    [[nodiscard]] const T& back() const noexcept { return data_[size_ - 1U]; }

    operator std::span<T>() noexcept { return {data_, size_}; }
    operator std::span<const T>() const noexcept { return {data_, size_}; }

    void reserve(std::size_t new_cap) {
        if (new_cap <= capacity_) return;
        std::size_t target = std::max(capacity_ * 2U, new_cap);
        T* next            = allocate_raw(target);
        std::size_t moved  = 0;
        try {
            for (; moved < size_; ++moved) {
                std::construct_at(next + moved, std::move_if_noexcept(data_[moved]));
            }
        } catch (...) {
            std::destroy_n(next, moved);
            deallocate_raw(next);
            throw;
        }
        std::destroy_n(data_, size_);
        deallocate_if_heap();
        data_     = next;
        capacity_ = target;
    }

    template <typename... Args>
    T& emplace_back(Args&&... args) {
        if (size_ == capacity_) {
            const std::size_t target = capacity_ * 2U;
            T* next                  = allocate_raw(target);
            // Construct the new element FIRST while args (which may alias existing elements)
            // are still alive, then relocate [0..size_).
            T* constructed = nullptr;
            std::size_t moved = 0;
            try {
                constructed = std::construct_at(next + size_, std::forward<Args>(args)...);
                for (; moved < size_; ++moved) {
                    std::construct_at(next + moved, std::move_if_noexcept(data_[moved]));
                }
            } catch (...) {
                std::destroy_n(next, moved);
                if (constructed) std::destroy_at(constructed);
                deallocate_raw(next);
                throw;
            }
            std::destroy_n(data_, size_);
            deallocate_if_heap();
            data_     = next;
            capacity_ = target;
            ++size_;
            return *constructed;
        }
        T* p = std::construct_at(data_ + size_, std::forward<Args>(args)...);
        ++size_;
        return *p;
    }

    void push_back(const T& v) { (void)emplace_back(v); }
    void push_back(T&& v) { (void)emplace_back(std::move(v)); }

    void pop_back() noexcept {
        --size_;
        std::destroy_at(data_ + size_);
    }

    void clear() noexcept {
        std::destroy_n(data_, size_);
        size_ = 0;
    }

    void resize(std::size_t count) {
        if (count < size_) {
            std::destroy_n(data_ + count, size_ - count);
            size_ = count;
        } else if (count > size_) {
            reserve(count);
            while (size_ < count) {
                std::construct_at(data_ + size_);
                ++size_;
            }
        }
    }

    void resize(std::size_t count, const T& value) {
        if (count < size_) {
            std::destroy_n(data_ + count, size_ - count);
            size_ = count;
        } else if (count > size_) {
            // Preserve aliased value reference across potential reallocation.
            const T copy(value);
            reserve(count);
            while (size_ < count) {
                std::construct_at(data_ + size_, copy);
                ++size_;
            }
        }
    }

    void assign(std::size_t count, const T& value) {
        const T copy(value);
        clear();
        resize(count, copy);
    }

    iterator erase(iterator pos) {
        const std::size_t idx = static_cast<std::size_t>(pos - data_);
        for (std::size_t i = idx; i + 1U < size_; ++i) {
            data_[i] = std::move(data_[i + 1U]);
        }
        pop_back();
        return data_ + idx;
    }

    friend bool operator==(const SmallVector& a, const SmallVector& b) {
        return a.size_ == b.size_ && std::equal(a.begin(), a.end(), b.begin());
    }

private:
    T* inline_ptr() noexcept { return reinterpret_cast<T*>(storage_); }
    const T* inline_ptr() const noexcept { return reinterpret_cast<const T*>(storage_); }

    static T* allocate_raw(std::size_t count) {
        if constexpr (alignof(T) > __STDCPP_DEFAULT_NEW_ALIGNMENT__) {
            return static_cast<T*>(
                ::operator new(count * sizeof(T), std::align_val_t{alignof(T)}));
        } else {
            return static_cast<T*>(::operator new(count * sizeof(T)));
        }
    }

    static void deallocate_raw(T* ptr) noexcept {
        if constexpr (alignof(T) > __STDCPP_DEFAULT_NEW_ALIGNMENT__) {
            ::operator delete(ptr, std::align_val_t{alignof(T)});
        } else {
            ::operator delete(ptr);
        }
    }

    void deallocate_if_heap() noexcept {
        if (!is_inline() && data_ != nullptr) {
            deallocate_raw(data_);
            data_ = nullptr;
        }
    }

    void move_from(SmallVector&& other) noexcept(std::is_nothrow_move_constructible_v<T>) {
        if (!other.is_inline()) {
            data_           = other.data_;
            size_           = other.size_;
            capacity_       = other.capacity_;
            other.data_     = other.inline_ptr();
            other.size_     = 0;
            other.capacity_ = N;
            return;
        }
        for (std::size_t i = 0; i < other.size_; ++i) {
            std::construct_at(data_ + i, std::move(other.data_[i]));
        }
        size_ = other.size_;
        other.clear();
    }

    T* data_              = nullptr;
    std::size_t size_     = 0;
    std::size_t capacity_ = N;
    alignas(T) std::byte storage_[sizeof(T) * N];
};

} // namespace ninfer
