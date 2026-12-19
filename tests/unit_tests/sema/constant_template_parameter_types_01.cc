// RUN: %cxx -verify -fsyntax-only %s

struct M {
  mutable int x;
};

struct P {
 private:
  int x = 0;
};

struct I;

template <class T>
struct W {
  T t;
  constexpr W(T t) : t(t) {}
};

// expected-error@+1 {{type 'M' is not permitted for a constant template parameter}}
template <M m>
struct X1 {};

// expected-error@+1 {{type 'P' is not permitted for a constant template parameter}}
template <P p>
struct X2 {};

// expected-error@+1 {{type 'int&&' is not permitted for a constant template parameter}}
template <int&& r>
struct X3 {};

// expected-error@+1 {{type 'I' is not permitted for a constant template parameter}}
template <I i>
struct X4 {};

template <float f>
struct Y1 {};
template <int a[3]>
struct Y2 {};
template <int f(int)>
struct Y3 {};
template <const int c>
struct Y4 {};
template <int& r>
struct Y5 {};
template <decltype(nullptr) n>
struct Y6 {};
template <int M::* pm>
struct Y7 {};
template <W w>
struct Y8 {};

Y1<1.5f> y1;
Y6<nullptr> y6;
Y8<1> y8;

template <class T, T v>
struct S {};

S<float, 1.0f> s1;

// expected-error@+1 {{type 'M' is not permitted for a constant template parameter}}
S<M, M{}> s2;

template <auto v>
struct A {};

constexpr M m{};

// expected-error@+1 {{type 'M' is not permitted for a constant template parameter}}
A<m> a1;

template <class T>
int f(S<T, T{}>*);

template <class T>
long f(...);

static_assert(__is_same(decltype(f<M>(nullptr)), long));
static_assert(__is_same(decltype(f<int>(nullptr)), int));

template <class T>
struct Outer {
  template <T v>
  struct Inner {};
};

Outer<int>::Inner<1> inner;
