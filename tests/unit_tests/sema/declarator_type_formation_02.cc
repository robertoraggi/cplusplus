// RUN: %cxx -verify -fsyntax-only %s

struct S {};

namespace non_dependent {
template <class T, int N>
struct A {
  // expected-error@+1 {{reference to void type is not allowed}}
  void parameter(void&);
  // expected-error@+1 {{function returning array type 'int [2]' is not allowed}}
  auto returns() -> int[2];
  T value;
  int values[N];
};
A<int, 1> a;
A<char, 2> b;

template <class T>
void local() {
  // expected-error@+1 {{pointer to member of void type is not allowed}}
  void S::*member;
}
template void local<int>();
template void local<char>();
}  // namespace non_dependent

namespace dependent {
template <class T, int N>
struct A {
  // expected-error@+2 {{array element type 'int&' is a reference type}}
  // expected-error@+1 {{array element type 'int&' is a reference type}}
  int& references[N];
  // expected-error@+2 {{pointer to reference type 'int&' is not allowed}}
  // expected-error@+1 {{pointer to reference type 'char&' is not allowed}}
  T&* pointer;
};
// expected-note@+1 {{in instantiation of template class 'A<int, 1>' requested here}}
A<int, 1> a;
// expected-note@+1 {{in instantiation of template class 'A<char, 2>' requested here}}
A<char, 2> b;

template <class T>
struct B {
  // expected-error@+4 {{array element type 'int&' is a reference type}}
  // expected-error@+3 {{array element type 'void' is void}}
  // expected-error@+2 {{non-static data member has incomplete type 'void [2]'}}
  // expected-error@+1 {{array element type 'int ()' is a function type}}
  T elements[2];
  // expected-error@+1 {{pointer to reference type 'int&' is not allowed}}
  T* pointer;
  // expected-error@+2 {{pointer to member of reference type 'int&' is not allowed}}
  // expected-error@+1 {{pointer to member of void type is not allowed}}
  T S::*member;
  // expected-error@+1 {{function returning function type 'int ()' is not allowed}}
  T returns();
  // expected-error@+1 {{reference to void type is not allowed}}
  void parameter(T&);
};
// expected-note@+1 {{in instantiation of template class 'B<int&>' requested here}}
template struct B<int&>;
// expected-note@+1 {{in instantiation of template class 'B<void>' requested here}}
template struct B<void>;
// expected-note@+1 {{in instantiation of template class 'B<int ()>' requested here}}
template struct B<int()>;
template struct B<int>;

template <class T>
int local() {
  // expected-error@+1 {{array element type 'int&' is a reference type}}
  T elements[2];
  return sizeof(elements);
}
// expected-note@+1 {{in instantiation of function template specialization 'local<int&>' requested here}}
template int local<int&>();
template int local<int>();
}  // namespace dependent
