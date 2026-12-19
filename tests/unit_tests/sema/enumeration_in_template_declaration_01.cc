// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

template <class T>
struct A {
  enum E : int;
  enum class F;
  enum G : int;
};

template <class T>
enum A<T>::E : int { x };
template <>
enum class A<int>::F;
template <>
enum class A<int>::F { z };
template <>
enum A<long>::G : int { w };

// expected-error@+2 {{the declaration in a template-declaration shall define a member enumeration of a class template or of a class nested within a class template}}
template <class T>
enum E1 : int;
// expected-error@+2 {{the declaration in a template-declaration shall define a member enumeration of a class template or of a class nested within a class template}}
template <class T>
enum E2 : int {};
// expected-error@+2 {{the declaration in a template-declaration shall define a member enumeration of a class template or of a class nested within a class template}}
template <class T>
enum class E3 {};
// expected-error@+2 {{the declaration in a template-declaration shall define a member enumeration of a class template or of a class nested within a class template}}
template <class T>
enum { U };
// expected-error@+2 {{an explicit specialization of an enumeration shall be a member enumeration of a class template}}
template <>
enum class E4;
// expected-error@+2 {{an explicit specialization of an enumeration shall be a member enumeration of a class template}}
template <>
enum E5 {};

// expected-error@+1 {{opaque enumeration declaration cannot have a qualified name}}
enum class A<char>::F;

static_assert(int(A<int>::F::z) == 0);
static_assert(A<long>::w == 0);
static_assert(A<short>::x == 0);
