// Copyright (c) 2026 Roberto Raggi <roberto.raggi@gmail.com>
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <unordered_set>
#include <vector>

namespace cxx {

[[nodiscard]] auto align_to(std::uint64_t n, std::uint64_t align)
    -> std::uint64_t;

template <typename T>
void hash_combine(std::size_t& seed, const T& val) {
  seed ^= std::hash<T>()(val) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
}

template <typename T, typename Allocator = std::allocator<T>>
class InsertionOrderedSet {
 public:
  InsertionOrderedSet() = default;

  explicit InsertionOrderedSet(const Allocator& allocator)
      : elements_(allocator), index_(allocator) {}

  explicit InsertionOrderedSet(std::vector<T, Allocator> distinctElements)
      : elements_(std::move(distinctElements)) {}

  [[nodiscard]] auto begin() const { return elements_.begin(); }
  [[nodiscard]] auto end() const { return elements_.end(); }
  [[nodiscard]] auto empty() const -> bool { return elements_.empty(); }

  [[nodiscard]] auto contains(const T& element) -> bool {
    if (elements_.size() < kLinearScanLimit)
      return std::ranges::contains(elements_, element);
    if (index_.empty()) index_.insert(elements_.begin(), elements_.end());
    return index_.contains(element);
  }

  auto insert(T element) -> bool {
    if (contains(element)) return false;
    if (!index_.empty()) index_.insert(element);
    elements_.push_back(std::move(element));
    return true;
  }

  [[nodiscard]] auto take() && -> std::vector<T, Allocator> {
    return std::move(elements_);
  }

 private:
  static constexpr std::size_t kLinearScanLimit = 32;

  std::vector<T, Allocator> elements_;
  std::unordered_set<T, std::hash<T>, std::equal_to<T>, Allocator> index_;
};

template <typename Key, typename Value>
class PointerMap {
 public:
  [[nodiscard]] auto size() const -> std::size_t { return size_; }
  [[nodiscard]] auto empty() const -> bool { return size_ == 0; }

  [[nodiscard]] auto find(Key key) const -> const Value* {
    if (slots_.empty()) return nullptr;
    for (auto index = slotOf(key);; index = (index + 1) & mask()) {
      const auto& slot = slots_[index];
      if (slot.key == key) return &slot.value;
      if (!slot.key) return nullptr;
    }
  }

  [[nodiscard]] auto contains(Key key) const -> bool {
    return find(key) != nullptr;
  }

  auto insert(Key key, Value value) -> bool {
    auto& slot = slotFor(key);
    if (slot.key) return false;
    slot = {key, std::move(value)};
    ++size_;
    return true;
  }

  void insert_or_assign(Key key, Value value) {
    auto& slot = slotFor(key);
    if (!slot.key) ++size_;
    slot = {key, std::move(value)};
  }

 private:
  struct Slot {
    Key key = nullptr;
    [[no_unique_address]] Value value{};
  };

  [[nodiscard]] auto mask() const -> std::size_t { return slots_.size() - 1; }

  [[nodiscard]] auto slotOf(Key key) const -> std::size_t {
    const auto bits = reinterpret_cast<std::uintptr_t>(key);
    const auto mixed = static_cast<std::uint64_t>(bits) * 0x9e3779b97f4a7c15ull;
    return static_cast<std::size_t>(mixed >> 32) & mask();
  }

  [[nodiscard]] auto slotFor(Key key) -> Slot& {
    if ((size_ + 1) * 4 > slots_.size() * 3) grow();
    for (auto index = slotOf(key);; index = (index + 1) & mask()) {
      auto& slot = slots_[index];
      if (slot.key == key || !slot.key) return slot;
    }
  }

  void grow() {
    auto previous = std::move(slots_);
    slots_.assign(std::max<std::size_t>(16, previous.size() * 2), Slot{});
    for (auto& slot : previous) {
      if (!slot.key) continue;
      auto index = slotOf(slot.key);
      while (slots_[index].key) index = (index + 1) & mask();
      slots_[index] = std::move(slot);
    }
  }

  std::vector<Slot> slots_;
  std::size_t size_ = 0;
};

template <typename Key>
class PointerSet {
 public:
  [[nodiscard]] auto size() const -> std::size_t { return keys_.size(); }
  [[nodiscard]] auto empty() const -> bool { return keys_.empty(); }
  [[nodiscard]] auto contains(Key key) const -> bool {
    return keys_.contains(key);
  }
  auto insert(Key key) -> bool { return keys_.insert(key, {}); }

 private:
  struct Present {};
  PointerMap<Key, Present> keys_;
};

template <typename Key, std::size_t InlineCapacity>
class InlinePointerSet {
 public:
  [[nodiscard]] auto contains(Key key) const -> bool {
    if (!overflow_.empty()) return overflow_.contains(key);
    return std::ranges::contains(inline_.begin(), inline_.begin() + size_, key);
  }

  auto insert(Key key) -> bool {
    if (contains(key)) return false;
    if (overflow_.empty() && size_ < inline_.size()) {
      inline_[size_++] = key;
      return true;
    }
    if (overflow_.empty()) overflow_.insert(inline_.begin(), inline_.end());
    overflow_.insert(key);
    return true;
  }

  void erase(Key key) {
    if (!overflow_.empty()) {
      overflow_.erase(key);
      return;
    }
    const auto last = inline_.begin() + size_;
    auto position = std::find(inline_.begin(), last, key);
    if (position == last) return;
    *position = inline_[--size_];
  }

 private:
  std::array<Key, InlineCapacity> inline_;
  std::unordered_set<Key> overflow_;
  std::size_t size_ = 0;
};

}  // namespace cxx
