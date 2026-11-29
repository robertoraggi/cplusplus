// RUN: %cxx -verify -fsyntax-only %s

namespace class_template_members {
template <class T>
struct S {
  // expected-error@+1 {{array declared with a negative size}}
  int field[-1];
  // expected-error@+1 {{array declared with a negative size}}
  using Alias = int[-2];
  // expected-error@+1 {{array declared with a negative size}}
  void parameter(int (&)[-3]);
  T value;
};
S<int> i;
S<char> c;
}  // namespace class_template_members

namespace function_template_body {
template <class T>
int f() {
  // expected-error@+1 {{array declared with a negative size}}
  int local[-1];
  return sizeof(local) + sizeof(T);
}
int i = f<int>();
int c = f<char>();
}  // namespace function_template_body

namespace variable_template {
template <class T>
// expected-error@+1 {{array declared with a negative size}}
T values[-1];
}  // namespace variable_template

namespace dependent_bound {
template <int N>
struct A {
  // expected-error@+1 {{array declared with a negative size}}
  int field[N];
};
// expected-note@+1 {{in instantiation of template class 'A<-1>' requested here}}
A<-1> negative;
A<2> positive;
static_assert(sizeof(A<2>) == 2 * sizeof(int));
}  // namespace dependent_bound

namespace substitution_failure {
template <class T>
char probe(int (*)[T::value]);
template <class T>
int probe(...);
struct Zero {
  static constexpr int value = 0;
};
struct Negative {
  static constexpr int value = -1;
};
struct Positive {
  static constexpr int value = 2;
};
static_assert(sizeof(probe<Zero>(nullptr)) == sizeof(int));
static_assert(sizeof(probe<Negative>(nullptr)) == sizeof(int));
static_assert(sizeof(probe<Positive>(nullptr)) == sizeof(char));
}  // namespace substitution_failure

namespace immediate_bound {
consteval int two() { return 2; }
int global[two()];
template <class T>
struct S {
  int field[two()];
  T value;
};
static_assert(sizeof(S<int>) == 3 * sizeof(int));
template <class T>
struct D {
  int field[sizeof(T) + two()];
};
static_assert(sizeof(D<char>) == 3 * sizeof(int));
}  // namespace immediate_bound
