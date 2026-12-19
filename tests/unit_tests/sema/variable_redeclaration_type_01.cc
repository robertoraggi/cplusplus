// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

extern int w1;
auto w1 = 1;

extern const int w2;
const auto w2 = 2;

extern long w3;
auto w3 = 3;  // expected-error {{conflicting declaration of 'w3'}}

extern int w4;
extern auto w4 = 4;

extern const int z1;
constexpr auto z1 = 5;

extern const int a1[];
constexpr int a1[] = {1, 2};

extern const int a2[2];
constexpr int a2[] = {3, 4};

extern int a3[];
int a3[3];

extern volatile int v1;
int v1;  // expected-error {{conflicting declaration of 'v1'}}

extern int v2;
const int v2 = 1;  // expected-error {{conflicting declaration of 'v2'}}

extern int* const p1;
int* p1;  // expected-error {{conflicting declaration of 'p1'}}

struct S {
  static const int s1;
  static int s2;
  static int s3;
  static constexpr int s4[] = {1};
  static const int s5[];
  static constexpr int s6 = 6;
  template <class U>
  static int m1;
};

const int S::s1 = 1;
const int S::s2 = 2;  // expected-error {{conflicting declaration of 's2'}}
long S::s3 = 3;       // expected-error {{conflicting declaration of 's3'}}
constexpr int S::s4[];
constexpr int S::s5[] = {1};
const int S::s6;
template <class U>
long S::m1 = 7;  // expected-error {{conflicting declaration of 'm1'}}

template <class X>
extern const int t1;
template <class X>
constexpr int t1 = 1;

template <class X>
extern int t2;
template <class X>
const int t2 = 1;  // expected-error {{conflicting declaration of 't2'}}

template <class T>
struct K {
  static T k1;
  static const T k2;
};

template <class T>
T K<T>::k1 = T();
template <class T>
T K<T>::k2 = T();  // expected-error {{conflicting declaration of 'k2'}}

int uses() { return K<int>::k1 + K<int>::k2; }
