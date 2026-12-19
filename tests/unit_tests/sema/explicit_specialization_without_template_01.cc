// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

template <class T>
struct A {
  struct M;
  void mf();
  template <class U>
  struct MT;
};

template <>
struct A<int>::M {};
template <>
struct A<long>::M;
template <>
template <class U>
struct A<int>::MT {};
template <>
void A<int>::mf() {}

template <>
struct A<char> {
  struct M;
};

// expected-error@+2 {{an explicit specialization shall specialize a class template or a member class of a class template}}
template <>
struct A<char>::M {};

struct X;
// expected-error@+2 {{an explicit specialization shall specialize a class template or a member class of a class template}}
template <>
struct X;
// expected-error@+2 {{an explicit specialization shall specialize a class template or a member class of a class template}}
template <>
struct Y {};
// expected-error@+2 {{an explicit specialization shall specialize a class template or a member class of a class template}}
template <>
union U;

template <class T>
void tf(T);
void nf();

template <>
void tf(int);
// expected-error@+2 {{explicit specialization of 'tf' does not refer to a function template specialization}}
template <>
void tf(int, int);
// expected-error@+2 {{explicit specialization of 'tf' does not refer to a function template specialization}}
template <>
void tf<long>(long, long);
// expected-error@+2 {{explicit specialization of 'nf' does not refer to a function template specialization}}
template <>
void nf();
