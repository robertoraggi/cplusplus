// RUN: %cxx -verify -fcheck %s
// expected-no-diagnostics

namespace std {
template <class T>
class initializer_list {
  const T* begin_;
  __SIZE_TYPE__ size_;

 public:
  constexpr initializer_list() noexcept : begin_(nullptr), size_(0) {}
  constexpr __SIZE_TYPE__ size() const noexcept { return size_; }
  constexpr const T* begin() const noexcept { return begin_; }
  constexpr const T* end() const noexcept { return begin_ + size_; }
};
}  // namespace std

struct Sum {
  int total = 0;

  constexpr auto operator+=(std::initializer_list<int> values) -> Sum& {
    for (auto v : values) total += v;
    return *this;
  }
};

struct GenericSum {
  int total = 0;

  template <class T>
  constexpr auto operator+=(std::initializer_list<T> values) -> GenericSum& {
    for (auto v : values) total += static_cast<int>(v);
    return *this;
  }
};

struct Pair {
  int a;
  int b;
};

struct Acc {
  int total = 0;
};

constexpr auto operator+=(Acc& acc, Pair p) -> Acc& {
  acc.total += p.a + p.b;
  return acc;
}

enum class Mask : unsigned {
  None = 0,
  Read = 1,
  Write = 2,
  Exec = 4,
};

constexpr auto operator|=(Mask& mask, std::initializer_list<Mask> bits)
    -> Mask& {
  auto value = static_cast<unsigned>(mask);
  for (auto bit : bits) value |= static_cast<unsigned>(bit);
  mask = static_cast<Mask>(value);
  return mask;
}

template <class T, class U>
constexpr auto addPair(T s, U a, U b) -> T {
  s += {a, b};
  return s;
}

constexpr auto testAll() -> int {
  Sum s;
  s += {1, 2, 3};
  s += {};

  GenericSum g;
  g += {4, 5};

  Acc a;
  a += {6, 7};

  auto s2 = addPair(Sum{10}, 20, 30);

  Mask m = Mask::None;
  m |= {Mask::Read, Mask::Exec};

  return s.total + g.total + a.total + s2.total + static_cast<int>(m);
}

static_assert(testAll() == 6 + 9 + 13 + 60 + 5);
