// RUN: %cxx -verify -fsyntax-only %s

namespace out_of_class_definition {
template <class T>
struct B {
  static int a[];
};
template <class T>
// expected-error@+1 {{type 'int' cannot be used prior to '::' because it has no members}}
int B<T>::a[] = {T::error};
unsigned long n = sizeof(B<int>::a);
}  // namespace out_of_class_definition

namespace in_class_definition {
template <class T>
struct X {
  // expected-error@+1 {{type 'int' cannot be used prior to '::' because it has no members}}
  static inline int arr[] = {1, 2, T::error};
};
decltype(+X<int>::arr) r;
}  // namespace in_class_definition
