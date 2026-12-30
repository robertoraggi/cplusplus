// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

template <class T>
struct Traits {
  using type = T;
};

template <class T>
constexpr int overloaded(decltype(typename Traits<T>::type())*) {
  return 1;
}

template <class T>
constexpr int overloaded(typename Traits<T>::type*) {
  return 2;
}

template <class T>
constexpr bool construct() {
  return typename Traits<T>::type(1) == typename Traits<T>::type{1};
}

static_assert(construct<int>());
static_assert(construct<long>());

template <class T>
constexpr int allocate() {
  auto pointer = new typename Traits<T>::type(3);
  auto value = *pointer;
  delete pointer;
  return value;
}

static_assert(allocate<int>() == 3);
