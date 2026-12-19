// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

template <class T>
struct tuple_size;

template <class T>
inline constexpr int tuple_size_v = tuple_size<T>::value;

template <class... T>
struct tuple {};

template <class... T>
struct tuple_size<tuple<T...>> {
  static constexpr int value = sizeof...(T);
};

template <class T>
inline constexpr bool is_tuple = false;

template <class... T>
inline constexpr bool is_tuple<tuple<T...>> = true;

template <class T>
inline constexpr bool is_int = false;

template <>
inline constexpr bool is_int<int> = true;

template <class T>
constexpr bool int_or_value = requires { requires(is_int<T> || T::value == 2); };

static_assert(int_or_value<int>);
static_assert(!int_or_value<long>);

template <class T>
constexpr bool pair_like = requires { requires(is_tuple<T> && tuple_size_v<T> == 2); };

static_assert(!pair_like<long>);
static_assert(pair_like<tuple<int, int>>);

template <class T>
constexpr bool in_order = requires {
  requires is_tuple<T>;
  requires tuple_size_v<T> == 2;
};

static_assert(!in_order<long>);
static_assert(in_order<tuple<int, int>>);

template <class... T>
constexpr bool all_pairs =
    requires { requires((is_tuple<T> && tuple_size_v<T> == 2) && ...); };

static_assert(!all_pairs<long>);
static_assert(all_pairs<tuple<int, int>>);

template <class T>
concept nested_in_concept = requires(T t) {
  requires(is_int<decltype(t)> || T::value == 2);
};

static_assert(nested_in_concept<int>);
static_assert(!nested_in_concept<long>);
