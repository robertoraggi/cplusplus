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
concept pair_like = (is_tuple<T> && tuple_size_v<T> == 2);

static_assert(!pair_like<long>);
static_assert(pair_like<tuple<int, int>>);
static_assert(!pair_like<tuple<int>>);

template <class T>
concept int_or_pair = (is_int<T> || (is_tuple<T> && tuple_size_v<T> == 2));

static_assert(int_or_pair<int>);
static_assert(!int_or_pair<long>);
static_assert(int_or_pair<tuple<int, int>>);

template <class T>
concept nested_parentheses = ((((is_tuple<T>)) && ((tuple_size_v<T> == 2))));

static_assert(!nested_parentheses<long>);
static_assert(nested_parentheses<tuple<int, int>>);

template <class T>
concept wraps_pair = (pair_like<T>);

static_assert(!wraps_pair<long>);
static_assert(wraps_pair<tuple<int, int>>);

template <class T>
constexpr int kind() {
  if constexpr (pair_like<T>)
    return 2;
  else
    return 0;
}

static_assert(kind<long>() == 0);
static_assert(kind<tuple<int, int>>() == 2);

template <pair_like T>
constexpr int pick(T) {
  return 2;
}

constexpr int pick(...) { return 0; }

static_assert(pick(1L) == 0);
static_assert(pick(tuple<int, int>{}) == 2);

constexpr int abbreviated(pair_like auto) { return 2; }
constexpr int abbreviated(auto) { return 0; }

static_assert(abbreviated(1L) == 0);
static_assert(abbreviated(tuple<int, int>{}) == 2);

template <class T>
struct formatter {
  static constexpr int value = 0;
};

template <pair_like T>
struct formatter<T> {
  static constexpr int value = 2;
};

static_assert(formatter<long>::value == 0);
static_assert(formatter<tuple<int, int>>::value == 2);
