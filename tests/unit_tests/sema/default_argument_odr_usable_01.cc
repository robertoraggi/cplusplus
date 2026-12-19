// RUN: %cxx -verify -fsyntax-only %s

int a;
int f(int a, int b = a);  // expected-error {{parameter 'a' appears as a potentially-evaluated expression in a default argument}}
int h(int a, int b = sizeof(a));
int h2(int a, decltype(a) b = 1);

typedef int I;
// expected-error@+2 {{called object of type 'float' is not a function or function pointer}}
// expected-error@+1 {{parameter 'I' appears as a potentially-evaluated expression in a default argument}}
int g(float I, int b = I(2));

void local(int n) {
  int i = 1;
  constexpr int k = 3;
  const int c = 4;
  static int s = 5;
  void g1(int = n);  // expected-error {{parameter 'n' appears as a potentially-evaluated expression in a default argument}}
  extern void g2(int x = i);  // expected-error {{local entity 'i' is not odr-usable in a default argument}}
  extern void g3(int x = sizeof(i));
  extern void g4(int x = k + c + s);
  void g5(int = ([i] { return i; })());  // expected-error {{a lambda-expression appearing in a default argument cannot capture 'i'}}
  void g6(int = ([=] { return i; })());  // expected-error {{a lambda-expression appearing in a default argument cannot capture 'i'}}
  void g7(int = ([=] { return 0; })());
  void g8(int = ([x = i] { return x; })());  // expected-error {{local entity 'i' is not odr-usable in a default argument}}
  void g9(int = ([x = 1] { return x; })());
  void g10(int = ([] { return sizeof i; })());
  (void)[=](int m = n) { return m; };  // expected-error {{parameter 'n' appears as a potentially-evaluated expression in a default argument}}
}

struct S {
  // expected-error@+2 {{parameter 'c' appears as a potentially-evaluated expression in a default argument}}
  // expected-error@+1 {{parameter 'a' appears as a potentially-evaluated expression in a default argument}}
  int f(int a, int b = [](int c, int d = c) { return d; }(a));
};
