// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

template <class T>
struct K {
  static const int s;
  template <class U>
  static const int m;
};

template <class T>
extern const int z;

struct C {
  template <class U>
  static const int c;
};

int early() { return K<long>::s + K<long>::m<int> + z<int> + C::c<int>; }

template <class T>
const int K<T>::s = 5;

template <class T>
template <class U>
const int K<T>::m = 8;

template <class T>
const int z = 6;

template <class U>
const int C::c = 7;

static_assert(K<long>::s == 5);
static_assert(K<long>::m<int> == 8);
static_assert(z<int> == 6);
static_assert(C::c<int> == 7);

struct P {
  int x;
};

template <class T>
struct L {
  static const int s;
  static const P p;
  static const T t;
};

template <class T>
const int L<T>::s = 5;

template <class T>
constexpr P L<T>::p{7};

template <class T>
const T L<T>::t = T(3);

static_assert(L<long>::s == 5);
static_assert(L<long>::t == 3);
static_assert(L<long>::p.x == 7);  // expected-error {{static assertion expression is not an integral constant expression}}

extern const int v;
const int v = 4;
static_assert(v == 4);

struct N {
  static const P q;
};

constexpr P N::q{9};
static_assert(N::q.x == 9);
