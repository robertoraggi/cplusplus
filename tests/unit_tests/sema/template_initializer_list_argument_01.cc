// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics
// [dcl.init.list]/3, [over.match.list]/1

namespace std {
template <class T>
class initializer_list {
  const T* begin_;
  __SIZE_TYPE__ size_;
  constexpr initializer_list(const T* p, __SIZE_TYPE__ n)
      : begin_(p), size_(n) {}

 public:
  constexpr initializer_list() : begin_(nullptr), size_(0) {}
  constexpr auto begin() const -> const T* { return begin_; }
  constexpr auto end() const -> const T* { return begin_ + size_; }
  constexpr auto size() const -> __SIZE_TYPE__ { return size_; }
};
}  // namespace std

struct Val {
  int v = 0;
  constexpr Val(int x = 0) : v(x) {}
};

template <typename T>
struct Span {
  const T* data = nullptr;
  __SIZE_TYPE__ len = 0;
  constexpr Span() = default;
  constexpr Span(const T& one) : data(&one), len(1) {}
  constexpr Span(const std::initializer_list<T>& il)
      : data(il.begin()), len(il.size()) {}
};

struct ValueRange {
  int total = 0;
  int count = 0;

  template <typename Arg, bool = __is_constructible(Span<Val>, Arg) &&
                                 !__is_convertible(Arg, Val)>
  constexpr ValueRange(Arg&&) : total(-1), count(-1) {}

  constexpr ValueRange(const Val& one) : total(one.v), count(1) {}

  constexpr ValueRange(const std::initializer_list<Val>& values) {
    for (const auto& item : values) {
      total += item.v;
      ++count;
    }
  }
};

constexpr auto sum_range(ValueRange range) -> int {
  return range.total * 10 + range.count;
}

template <typename Tag>
struct Pattern {
  static constexpr auto run(Val a, Val b, Val c) -> int {
    return sum_range({a, b, c}) + sum_range(ValueRange{a, b});
  }

  static constexpr auto run_single(Val a) -> int { return sum_range({a}); }
};

static_assert(Pattern<int>::run(Val{1}, Val{2}, Val{3}) == 63 + 32);
static_assert(Pattern<int>::run_single(Val{5}) == 51);
