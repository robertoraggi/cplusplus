// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

template <class T>
T&& declval();

struct begin_fn {
  template <class T>
    requires requires(T& t) { t.begin(); }
  auto operator()(T& t) const {
    return t.begin();
  }

  void operator()(auto&&) const = delete;
};

inline constexpr begin_fn begin{};

template <class T>
using iterator_t = decltype(begin(declval<T&>()));

template <bool Const, class T>
struct maybe_const_impl {
  using type = T;
};

template <class T>
struct maybe_const_impl<true, T> {
  using type = const T;
};

template <bool Const, class T>
using maybe_const = typename maybe_const_impl<Const, T>::type;

template <class I>
struct counted {
  I it;
};

template <class S, class I>
concept sentinel_for = requires(S s, I i) { s == i; };

struct mutable_view {
  int* begin();
};

template <class V, bool Const>
struct sentinel {
  template <bool Other>
  using iter = counted<iterator_t<maybe_const<Other, V>>>;

  friend constexpr bool operator==(const iter<Const>&, const sentinel&) {
    return true;
  }

  template <bool Other = !Const>
    requires sentinel_for<int*, iterator_t<maybe_const<Other, V>>>
  friend constexpr bool operator==(const iter<Other>&, const sentinel&) {
    return false;
  }
};

auto compare() -> bool {
  sentinel<mutable_view, false> end;
  counted<int*> it{};
  return it == end;
}
