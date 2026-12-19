// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

template <int N>
struct Array {
  int data[N];
  constexpr auto operator[](int i) const -> int { return data[i]; }
};

template <int... I>
struct Indices {};

template <int N>
struct Mapping {
  Array<N> strides;

  template <class T>
  constexpr Mapping(const T& values)
      : strides([&]<int... P>(Indices<P...>) {
          return Array<N>{static_cast<int>(values[P])...};
        }(Indices<0, 1>())) {}
};

struct Pair {
  int first;
  int second;

  constexpr Pair(const int& v)
      : first([&]<int P>() { return v + P; }.template operator()<1>()),
        second([&r = v]<int P>() { return r + P; }.template operator()<2>()) {}
};

constexpr bool test() {
  Array<2> values{{3, 4}};
  Mapping<2> mapping(values);
  Pair pair(1);
  return mapping.strides[1] == 4 && pair.first == 2 && pair.second == 3;
}

static_assert(test());
