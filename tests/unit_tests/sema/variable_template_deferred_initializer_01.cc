// RUN: %cxx -verify -fcheck %s
// expected-no-diagnostics

template <class T>
int vt = T::nope;

template <class T>
constexpr int good_vt = sizeof(T) * 2;

consteval auto make_consteval(int x) -> int { return x + 10; }

template <class T>
constexpr int consteval_vt = make_consteval(sizeof(T));

template <int N>
struct Box {
  int data[N];
};

void test() {
  static_assert(sizeof(vt<int>) == sizeof(int));
  using T = decltype(vt<int>);
  static_assert(__is_same(T, int));

  if constexpr (false) {
    (void)vt<int>;
  }

  static_assert(sizeof(Box<good_vt<int>>) == sizeof(int) * sizeof(int) * 2);
  static_assert(good_vt<short> == sizeof(short) * 2);
  static_assert(consteval_vt<int> == sizeof(int) + 10);
}
