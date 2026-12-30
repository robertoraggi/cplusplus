// RUN: %cxx -std=c++26 -fsyntax-only -verify %s
// expected-no-diagnostics

template <class T> T&& declval() noexcept;
template <class T> concept Sized = requires(T& t) { t.size(); };
template <Sized T> using SizeType = decltype(declval<T&>().size());
template <class T> using UnconstrainedSizeType = decltype(declval<T&>().size());

template <class T>
constexpr bool constrainedAlias = Sized<T> && requires(T& t, SizeType<T> n) {
  t.reserve(n);
};
template <class T>
constexpr bool alias = requires(T& t, UnconstrainedSizeType<T> n) {
  t.reserve(n);
};
template <class T>
constexpr bool memberType = requires(typename T::type n) { n; };
template <class T>
constexpr bool arrayParameter = requires(T (&array)[2]) { array; };
template <class T>
concept Reservable = requires(T& t, SizeType<T> n) { t.reserve(n); };

template <class T>
constexpr bool inFunction() {
  if constexpr (requires(T& t, SizeType<T> n) { t.reserve(n); })
    return true;
  return false;
}

struct Vector {
  using type = int;
  int size();
  void reserve(int);
};

static_assert(constrainedAlias<Vector>);
static_assert(alias<Vector>);
static_assert(memberType<Vector>);
static_assert(arrayParameter<int>);
static_assert(Reservable<Vector>);
static_assert(inFunction<Vector>());

static_assert(!constrainedAlias<int>);
static_assert(!alias<int>);
static_assert(!memberType<int>);
static_assert(!arrayParameter<void>);
static_assert(!Reservable<int>);
static_assert(!inFunction<int>());
