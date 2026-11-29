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
#include <bit>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <unordered_set>
#include <utility>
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

template <typename T>
class StableVector {
  template <typename Vector, typename Reference>
  class Iterator {
   public:
    using iterator_category = std::random_access_iterator_tag;
    using value_type = T;
    using difference_type = std::ptrdiff_t;
    using reference = Reference;
    using pointer = std::remove_reference_t<Reference>*;

    Iterator() = default;
    Iterator(Vector* vector, std::size_t index)
        : vector_(vector), index_(index) {}

    [[nodiscard]] auto operator*() const -> reference {
      return (*vector_)[index_];
    }
    [[nodiscard]] auto operator->() const -> pointer {
      return &(*vector_)[index_];
    }
    [[nodiscard]] auto operator[](difference_type n) const -> reference {
      return (*vector_)[index_ + n];
    }

    auto operator++() -> Iterator& {
      ++index_;
      return *this;
    }
    auto operator++(int) -> Iterator {
      auto previous = *this;
      ++index_;
      return previous;
    }
    auto operator--() -> Iterator& {
      --index_;
      return *this;
    }
    auto operator--(int) -> Iterator {
      auto previous = *this;
      --index_;
      return previous;
    }
    auto operator+=(difference_type n) -> Iterator& {
      index_ += n;
      return *this;
    }
    auto operator-=(difference_type n) -> Iterator& {
      index_ -= n;
      return *this;
    }

    [[nodiscard]] friend auto operator+(Iterator it, difference_type n)
        -> Iterator {
      return it += n;
    }
    [[nodiscard]] friend auto operator+(difference_type n, Iterator it)
        -> Iterator {
      return it += n;
    }
    [[nodiscard]] friend auto operator-(Iterator it, difference_type n)
        -> Iterator {
      return it -= n;
    }
    [[nodiscard]] friend auto operator-(const Iterator& a, const Iterator& b)
        -> difference_type {
      return static_cast<difference_type>(a.index_) -
             static_cast<difference_type>(b.index_);
    }
    [[nodiscard]] friend auto operator==(const Iterator& a, const Iterator& b)
        -> bool {
      return a.index_ == b.index_;
    }
    [[nodiscard]] friend auto operator<=>(const Iterator& a,
                                          const Iterator& b) {
      return a.index_ <=> b.index_;
    }

   private:
    Vector* vector_ = nullptr;
    std::size_t index_ = 0;
  };

 public:
  using value_type = T;
  using iterator = Iterator<StableVector, T&>;
  using const_iterator = Iterator<const StableVector, const T&>;
  using reverse_iterator = std::reverse_iterator<iterator>;
  using const_reverse_iterator = std::reverse_iterator<const_iterator>;

  StableVector() = default;

  template <typename InputIterator>
  StableVector(InputIterator first, InputIterator last) {
    for (; first != last; ++first) push_back(*first);
  }

  StableVector(const StableVector& other) {
    for (const auto& element : other) push_back(element);
  }

  StableVector(StableVector&& other) noexcept
      : chunks_(std::move(other.chunks_)),
        size_(std::exchange(other.size_, 0)) {}

  auto operator=(StableVector other) noexcept -> StableVector& {
    chunks_ = std::move(other.chunks_);
    size_ = std::exchange(other.size_, 0);
    return *this;
  }

  [[nodiscard]] auto size() const -> std::size_t { return size_; }
  [[nodiscard]] auto empty() const -> bool { return size_ == 0; }

  [[nodiscard]] auto operator[](std::size_t index) -> T& {
    const auto position = positionOf(index);
    return chunks_[position.chunk][position.offset];
  }

  [[nodiscard]] auto operator[](std::size_t index) const -> const T& {
    const auto position = positionOf(index);
    return chunks_[position.chunk][position.offset];
  }

  [[nodiscard]] auto front() -> T& { return (*this)[0]; }
  [[nodiscard]] auto front() const -> const T& { return (*this)[0]; }
  [[nodiscard]] auto back() -> T& { return (*this)[size_ - 1]; }
  [[nodiscard]] auto back() const -> const T& { return (*this)[size_ - 1]; }

  void push_back(T element) {
    const auto position = positionOf(size_);
    if (position.chunk == chunks_.size())
      chunks_.push_back(std::make_unique<T[]>(chunkSize(position.chunk)));
    chunks_[position.chunk][position.offset] = std::move(element);
    ++size_;
  }

  template <typename... Args>
  auto emplace_back(Args&&... args) -> T& {
    push_back(T{std::forward<Args>(args)...});
    return back();
  }

  void clear() {
    chunks_.clear();
    size_ = 0;
  }

  template <typename Predicate>
  void eraseIf(Predicate erases) {
    std::size_t kept = 0;
    for (std::size_t index = 0; index < size_; ++index) {
      auto& element = (*this)[index];
      if (erases(std::as_const(element))) continue;
      if (kept != index) (*this)[kept] = std::move(element);
      ++kept;
    }
    for (auto index = kept; index < size_; ++index) (*this)[index] = T{};
    size_ = kept;
  }

  [[nodiscard]] auto begin() -> iterator { return {this, 0}; }
  [[nodiscard]] auto end() -> iterator { return {this, size_}; }
  [[nodiscard]] auto begin() const -> const_iterator { return {this, 0}; }
  [[nodiscard]] auto end() const -> const_iterator { return {this, size_}; }
  [[nodiscard]] auto rbegin() -> reverse_iterator {
    return reverse_iterator{end()};
  }
  [[nodiscard]] auto rend() -> reverse_iterator {
    return reverse_iterator{begin()};
  }
  [[nodiscard]] auto rbegin() const -> const_reverse_iterator {
    return const_reverse_iterator{end()};
  }
  [[nodiscard]] auto rend() const -> const_reverse_iterator {
    return const_reverse_iterator{begin()};
  }

 private:
  struct Position {
    std::size_t chunk = 0;
    std::size_t offset = 0;
  };

  [[nodiscard]] static auto chunkSize(std::size_t chunk) -> std::size_t {
    return std::size_t{2} << chunk;
  }

  [[nodiscard]] static auto positionOf(std::size_t index) -> Position {
    const auto shifted = index + 2;
    const auto chunk = static_cast<std::size_t>(std::bit_width(shifted)) - 2;
    return {chunk, shifted - chunkSize(chunk)};
  }

  std::vector<std::unique_ptr<T[]>> chunks_;
  std::size_t size_ = 0;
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
