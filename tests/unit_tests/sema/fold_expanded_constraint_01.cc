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

using pair = tuple<int, int>;

template <class... T>
concept all_pairs = ((is_tuple<T> && tuple_size_v<T> == 2) && ...);

static_assert(!all_pairs<long>);
static_assert(!all_pairs<pair, long>);
static_assert(all_pairs<pair, tuple<long, long>>);
static_assert(all_pairs<>);

template <class... T>
concept any_pair = (... || (is_tuple<T> && tuple_size_v<T> == 2));

static_assert(!any_pair<long>);
static_assert(any_pair<long, pair>);
static_assert(!any_pair<>);

template <class... T>
  requires((is_tuple<T> && tuple_size_v<T> == 2) && ...)
constexpr int count(T...) {
  return sizeof...(T);
}

constexpr int count(...) { return -1; }

static_assert(count(1L) == -1);
static_assert(count(pair{}, 1L) == -1);
static_assert(count(pair{}, pair{}) == 2);

template <class... T>
struct leading {
  static constexpr int value = 0;
};

template <class... T>
  requires(true && ... && (is_tuple<T> && tuple_size_v<T> == 2))
struct leading<T...> {
  static constexpr int value = 1;
};

static_assert(leading<long>::value == 0);
static_assert(leading<pair, long>::value == 0);
static_assert(leading<pair>::value == 1);
static_assert(leading<>::value == 1);

template <class... T>
struct trailing {
  static constexpr int value = 0;
};

template <class... T>
  requires(((is_tuple<T> && tuple_size_v<T> == 2) || ... || false))
struct trailing<T...> {
  static constexpr int value = 1;
};

static_assert(trailing<long>::value == 0);
static_assert(trailing<long, pair>::value == 1);
static_assert(trailing<>::value == 0);

template <class T>
concept pair_like = is_tuple<T> && tuple_size_v<T> == 2;

template <pair_like... T>
constexpr int pairs(T...) {
  return sizeof...(T);
}

constexpr int pairs(...) { return -1; }

static_assert(pairs(1L) == -1);
static_assert(pairs(pair{}, 1L) == -1);
static_assert(pairs(pair{}, pair{}) == 2);

template <class... T>
struct outer {
  template <class... U>
  struct same_sizes {
    static constexpr bool value = false;
  };

  template <class... U>
    requires((sizeof(T) == sizeof(U)) && ...)
  struct same_sizes<U...> {
    static constexpr bool value = true;
  };
};

static_assert(outer<int, int>::same_sizes<int, int>::value);
static_assert(!outer<int, int>::same_sizes<int>::value);
