// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

template <class T>
struct Z {
  typedef typename T::x xx;
};

template <class T>
concept C = requires { typename T::A; };

template <class T>
constexpr int unnamed(T, typename Z<T>::xx)
  requires C<T>
{
  return 1;
}

template <class T>
constexpr int unnamed(T, long) {
  return 2;
}

static_assert(unnamed(42, 1L) == 2);

template <class T>
constexpr int named(T t, typename Z<T>::xx)
  requires(sizeof(t) > 8)
{
  return 1;
}

template <class T>
constexpr int named(T, long) {
  return 2;
}

static_assert(named(42, 1L) == 2);

template <class T>
constexpr int short_circuit(T, typename Z<T>::xx u)
  requires(C<T> && sizeof(u) > 1)
{
  return 1;
}

template <class T>
constexpr int short_circuit(T, long) {
  return 2;
}

static_assert(short_circuit(42, 1L) == 2);

template <class T>
constexpr int through_decltype(T a, decltype(a) b)
  requires(sizeof(b) > 1)
{
  return 1;
}

template <class T>
constexpr int through_decltype(T, ...) {
  return 2;
}

static_assert(through_decltype(1, 2) == 1);
static_assert(through_decltype('a', 'b') == 2);
