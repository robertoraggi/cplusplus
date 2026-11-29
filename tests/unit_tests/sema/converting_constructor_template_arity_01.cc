// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics
// [over.match.viable]/2, [temp.deduct.call]/1

template <typename T>
struct IterTraits;

template <typename T>
struct IterTraits<T*> {
  using reference = T&;
  static constexpr bool is_iter = true;
};

template <bool B, typename T = int>
struct EnableIf {};

template <typename T>
struct EnableIf<true, T> {
  using type = T;
};

struct StringLike {
  StringLike() = default;

  template <typename Iter,
            typename EnableIf<IterTraits<Iter>::is_iter>::type = 0>
  StringLike(Iter first, Iter last) {
    (void)first;
    (void)last;
  }

  template <typename Iter, typename... Rest,
            typename EnableIf<IterTraits<Iter>::is_iter>::type = 0>
  StringLike(Iter first, Iter second, Rest... rest) {
    (void)first;
    (void)second;
    (void)sizeof...(rest);
  }

  template <typename Iter,
            typename EnableIf<IterTraits<Iter>::is_iter>::type = 0>
  StringLike(Iter first, Iter second, ...) {
    (void)first;
    (void)second;
  }
};

struct Tag {};

struct AcceptsOneWithDefault {
  int value = 0;

  template <typename T>
  constexpr AcceptsOneWithDefault(T, int extra = 7) : value(extra) {}
};

struct AcceptsPack {
  int count = 0;

  template <typename... Args>
  constexpr AcceptsPack(Args...) : count(static_cast<int>(sizeof...(Args))) {}
};

struct Stream {
  constexpr auto operator<<(const void*) const -> int { return 1; }
  auto operator<<(const StringLike&) const -> int { return 2; }
};

constexpr auto test_stream(const Stream& os, const void* p) -> int {
  return os << p;
}

static_assert(test_stream(Stream{}, nullptr) == 1);

constexpr auto accept_default(AcceptsOneWithDefault a) -> int {
  return a.value;
}
constexpr auto accept_pack(AcceptsPack a) -> int { return a.count; }

static_assert(accept_default(Tag{}) == 7);
static_assert(accept_pack(Tag{}) == 1);
