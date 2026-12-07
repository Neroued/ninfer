#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

namespace ninfer {

template <typename Signature, std::size_t InlineBytes = 48>
class MoveOnlyFunction;

// C++20 move-only type-erased callable with configurable SBO inline storage (default 48B).
// Avoids std::function's 16B SBO heap spills and copyability requirement (no fake shared_ptr
// wrappers for move-only captures like HttpRequest or unique_ptr!).
template <typename R, typename... Args, std::size_t InlineBytes>
class MoveOnlyFunction<R(Args...), InlineBytes> {
    static_assert(InlineBytes >= sizeof(void*), "InlineBytes must fit at least one pointer");

    static constexpr std::size_t kAlign = alignof(std::max_align_t);

    struct VTable {
        R (*invoke)(void*, Args&&...);
        void (*move_to)(void* dst, void* src) noexcept;
        void (*destroy)(void*) noexcept;
    };

    template <typename F>
    static constexpr bool kFitsInline =
        sizeof(F) <= InlineBytes && alignof(F) <= kAlign && std::is_nothrow_move_constructible_v<F>;

    template <typename F>
    struct InlineOps {
        static R invoke(void* p, Args&&... args) {
            return (*std::launder(static_cast<F*>(p)))(std::forward<Args>(args)...);
        }
        static void move_to(void* dst, void* src) noexcept {
            F* s = std::launder(static_cast<F*>(src));
            std::construct_at(static_cast<F*>(dst), std::move(*s));
            std::destroy_at(s);
        }
        static void destroy(void* p) noexcept { std::destroy_at(std::launder(static_cast<F*>(p))); }

        static constexpr VTable kVTable{&invoke, &move_to, &destroy};
    };

    template <typename F>
    struct HeapOps {
        static R invoke(void* p, Args&&... args) {
            F* ptr = *std::launder(static_cast<F**>(p));
            return (*ptr)(std::forward<Args>(args)...);
        }
        static void move_to(void* dst, void* src) noexcept {
            F** s = std::launder(static_cast<F**>(src));
            std::construct_at(static_cast<F**>(dst), *s);
            *s = nullptr;
        }
        static void destroy(void* p) noexcept {
            F** ptr = std::launder(static_cast<F**>(p));
            delete *ptr;
            *ptr = nullptr;
        }

        static constexpr VTable kVTable{&invoke, &move_to, &destroy};
    };

public:
    MoveOnlyFunction() noexcept = default;
    MoveOnlyFunction(std::nullptr_t) noexcept {}

    MoveOnlyFunction(const MoveOnlyFunction&)            = delete;
    MoveOnlyFunction& operator=(const MoveOnlyFunction&) = delete;

    MoveOnlyFunction(MoveOnlyFunction&& other) noexcept : vtable_(other.vtable_) {
        if (vtable_) {
            vtable_->move_to(storage_, other.storage_);
            other.vtable_ = nullptr;
        }
    }

    MoveOnlyFunction& operator=(MoveOnlyFunction&& other) noexcept {
        if (this != &other) {
            reset();
            vtable_ = other.vtable_;
            if (vtable_) {
                vtable_->move_to(storage_, other.storage_);
                other.vtable_ = nullptr;
            }
        }
        return *this;
    }

    MoveOnlyFunction& operator=(std::nullptr_t) noexcept {
        reset();
        return *this;
    }

    template <typename Callable,
              typename Decayed = std::decay_t<Callable>,
              typename = std::enable_if_t<!std::is_same_v<Decayed, MoveOnlyFunction> &&
                                          std::is_invocable_r_v<R, Decayed&, Args...>>>
    MoveOnlyFunction(Callable&& fn) {
        if constexpr (std::is_pointer_v<Decayed> || std::is_member_pointer_v<Decayed>) {
            if (fn == nullptr) return;
        }
        if constexpr (kFitsInline<Decayed>) {
            std::construct_at(reinterpret_cast<Decayed*>(storage_), std::forward<Callable>(fn));
            vtable_ = &InlineOps<Decayed>::kVTable;
        } else {
            Decayed* heap_fn = new Decayed(std::forward<Callable>(fn));
            std::construct_at(reinterpret_cast<Decayed**>(storage_), heap_fn);
            vtable_ = &HeapOps<Decayed>::kVTable;
        }
    }

    ~MoveOnlyFunction() { reset(); }

    void reset() noexcept {
        if (vtable_) {
            vtable_->destroy(storage_);
            vtable_ = nullptr;
        }
    }

    [[nodiscard]] explicit operator bool() const noexcept { return vtable_ != nullptr; }

    R operator()(Args... args) {
        if (!vtable_) throw std::bad_function_call();
        return vtable_->invoke(storage_, std::forward<Args>(args)...);
    }

private:
    alignas(kAlign) std::byte storage_[InlineBytes]{};
    const VTable* vtable_ = nullptr;
};

} // namespace ninfer
