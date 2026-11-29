// RUN: %cxx -std=c++20 -verify -fsyntax-only %s
// expected-no-diagnostics

template <class T>
struct Z {
  typedef typename T::x xx;
};

template <class T>
concept C = requires { typename T::A; };

template <C T>
typename Z<T>::xx f(void*, T);

template <class T>
void f(int, T);

struct A {
} a;

struct ZZ {
  template <class T, class = typename Z<T>::xx>
  operator T*();
  operator int();
};

void draftExample() {
  ZZ zz;
  f(1, a);
  f(zz, 42);
}

namespace matchers {
template <class Iter>
int ElementsAreArray(Iter first, Iter last) {
  return 0;
}

template <class T>
auto ElementsAreArray(const T* pointer, unsigned long count)
    -> decltype(ElementsAreArray(pointer, pointer + count)) {
  return ElementsAreArray(pointer, pointer + count);
}

template <class T, unsigned long N>
auto ElementsAreArray(const T (&array)[N])
    -> decltype(ElementsAreArray(array, N)) {
  return ElementsAreArray(array, N);
}

struct Element {};
}  // namespace matchers

int recursiveReturnType() {
  matchers::Element elements[3];
  return matchers::ElementsAreArray(elements);
}

struct FromInt {
  FromInt(int) {}
};

template <class T>
int convertible(FromInt, T) {
  return 1;
}

template <class T>
int braced(FromInt, T) {
  return 2;
}

template <class T>
int dependentAfterExplicit(T, T) {
  return 3;
}

template <class... Ts>
int pack(int, Ts...) {
  return 4;
}

int conversionsStillAccepted() {
  return convertible(1, 'c') + braced({1}, 'c') +
         dependentAfterExplicit<double>(1, 2.0) + pack(1, 2, 3);
}
