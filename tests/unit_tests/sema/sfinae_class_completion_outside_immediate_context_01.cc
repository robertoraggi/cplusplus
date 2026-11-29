// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics
// [temp.deduct.general]/8

template <typename T>
auto declval() -> T&&;

template <typename... Args>
using void_t = void;

template <typename Default, typename AlwaysVoid, template <class...> class Op,
          class... Args>
struct detector {
  static constexpr bool value = false;
};

template <typename Default, template <class...> class Op, class... Args>
struct detector<Default, void_t<Op<Args...>>, Op, Args...> {
  static constexpr bool value = true;
};

template <typename T>
struct Span {
  const T* data = nullptr;
  int len = 0;

  constexpr Span() = default;

  template <typename C, typename = decltype(declval<const C&>().data())>
  constexpr Span(const C& c) : data(c.data()), len(c.size()) {}

  constexpr auto begin() const -> const T* { return data; }
  constexpr auto end() const -> const T* { return data + len; }

  struct Nested {
    constexpr auto value() const -> int { return 42; }
  };
};

template <typename T>
struct Vec {
  T storage[2]{1, 2};
  constexpr auto data() const -> const T* { return storage; }
  constexpr auto size() const -> int { return 2; }
};

struct Ctx {};

struct Target {
  static constexpr auto get(Ctx*, Span<double> s) -> int { return s.len; }
  static constexpr auto get_nested(Ctx*, Span<float>::Nested n) -> int {
    return n.value();
  }
  auto get_span() const -> Span<double>;
};

template <typename T, typename... Args>
using has_get = decltype(T::get(declval<Args>()...));

template <typename T, typename... Args>
using has_get_nested = decltype(T::get_nested(declval<Args>()...));

template <typename T, typename... Args>
using invalid_expr_then_get =
    decltype(T::get(static_cast<Args&&>(*static_cast<Args*>(nullptr))...));

static_assert(!detector<void, void, invalid_expr_then_get, Target, Vec<double>&>::value);
static_assert(!detector<void, void, has_get, Target, Vec<double>&>::value);
static_assert(detector<void, void, has_get, Target, Ctx*, Vec<double>&>::value);

static_assert(!detector<void, void, has_get_nested, Target, int>::value);
static_assert(
    detector<void, void, has_get_nested, Target, Ctx*, Span<float>::Nested>::value);

template <typename T>
  requires(sizeof(T) > 100)
struct Constrained {
  using type = T;
};

template <typename T>
using constrained_type = typename Constrained<T>::type;

static_assert(!detector<void, void, constrained_type, int>::value);

constexpr auto check_completed() -> bool {
  Vec<double> v;
  Span<double> s = v;
  double sum = 0;
  for (auto x : s) sum += x;
  Span<float>::Nested n;
  return sum == 3.0 && n.value() == 42;
}

static_assert(check_completed());

auto iterate_returned_span(const Target& target) -> double {
  double sum = 0;
  for (auto& element : target.get_span()) sum += element;
  return sum;
}
