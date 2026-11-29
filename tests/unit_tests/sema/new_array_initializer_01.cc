// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct NoDef {  // expected-note {{candidate constructor not viable: requires 1 argument, but 0 were provided}}
  // expected-note@-1 {{candidate constructor not viable: requires 1 argument, but 0 were provided}}
  // expected-note@-2 {{candidate constructor not viable: requires 1 argument, but 0 were provided}}
  // expected-note@-3 {{candidate constructor not viable: requires 1 argument, but 0 were provided}}
  // expected-note@-4 {{candidate constructor not viable: requires 1 argument, but 0 were provided}}
  int x;
  constexpr NoDef(int v) : x(v) {}  // expected-note {{candidate constructor not viable: requires 1 argument, but 0 were provided}}
  // expected-note@-1 {{candidate constructor not viable: requires 1 argument, but 0 were provided}}
  // expected-note@-2 {{candidate constructor not viable: requires 1 argument, but 0 were provided}}
  // expected-note@-3 {{candidate constructor not viable: requires 1 argument, but 0 were provided}}
  // expected-note@-4 {{candidate constructor not viable: requires 1 argument, but 0 were provided}}
};

struct Exp {  // expected-note {{candidate constructor not viable: no known conversion from 'int' to 'const Exp&' for argument 1}}
  // expected-note@-1 {{candidate constructor not viable: no known conversion from 'int' to 'Exp&&' for argument 1}}
  // expected-note@-2 {{candidate constructor not viable: no known conversion from 'int' to 'const Exp&' for argument 1}}
  // expected-note@-3 {{candidate constructor not viable: no known conversion from 'int' to 'Exp&&' for argument 1}}
  int x;
  explicit Exp(int v) : x(v) {}
};

struct WithDef {
  int x;
  constexpr WithDef() : x(7) {}
  constexpr WithDef(int v) : x(v) {}
};

template <class T, class... Args>
T* makeBraced(Args... args) {
  return new T[]{args...};
}

template <class T, class... Args>
T* makeParen(Args... args) {
  return new T[](args...);
}

using IntArray = int[];

void ok(int n) {
  auto a = new int[]{1, 2, 3};
  auto b = new int[]{};
  auto c = new int[](4, 5);
  auto d = new char[]{"cde"};
  auto e = new char[]("gh");
  auto f = new char[4]("gh");
  auto g = new char[4](("ij"));
  auto h = new char[4]{("kl")};
  auto i = new int[][2]{1, 2, 3};
  auto j = new NoDef[2](1, 2);
  auto k = new NoDef[](1, 2);
  auto l = new NoDef[]{};
  auto m = new NoDef[0]{};
  auto o = new int[0]{};
  auto p = new int[0]();
  auto q = new int[n](1, 2);
  auto r = new char[n]("gh");
  auto s = new char[n]{"gh"};
  auto t = makeBraced<int>(1, 2, 3);
  auto u = makeParen<int>(4, 5);
  auto v = new IntArray{6, 7};
  auto w = new (int[]){8, 9};
  (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)h;
  (void)i; (void)j; (void)k; (void)l; (void)m; (void)o; (void)p; (void)q;
  (void)r; (void)s; (void)t; (void)u; (void)v; (void)w;
}

void bad(int n) {
  auto e1 = new int[];  // expected-error {{array size must be specified in new expression with no initializer}}
  auto e2 = new int[]();  // expected-error {{cannot determine allocated array size from initializer}}
  auto e3 = new int[][2](1);  // expected-error {{cannot initialize array element of type 'int [2]' with expression of type 'int'}}
  auto e4 = new int[2](1, 2, 3);  // expected-error {{excess elements in array initializer}}
  auto e5 = new int[0]{1};  // expected-error {{excess elements in array initializer}}
  auto e6 = new int[0](1);  // expected-error {{excess elements in array initializer}}
  auto e7 = new char[2]("gh");  // expected-error {{initializer-string for char array is too long}}
  auto e8 = new char[2]{"gh"};  // expected-error {{initializer-string for char array is too long}}
  auto e9 = new NoDef[3](1, 2);  // expected-error {{no matching constructor for initialization of 'NoDef'}}
  auto e10 = new NoDef[n](1, 2);  // expected-error {{no matching constructor for initialization of 'NoDef'}}
  auto e11 = new NoDef[n]{1, 2};  // expected-error {{no matching constructor for initialization of 'NoDef'}}
  auto e12 = new NoDef[0]();  // expected-error {{no matching constructor for initialization of 'NoDef'}}
  auto e13 = new NoDef[0];  // expected-error {{no matching constructor for initialization of 'NoDef'}}
  auto e14 = new Exp[](1);  // expected-error {{no viable conversion from 'int' to 'Exp'}}
  // expected-error@-1 {{cannot initialize array element of type 'Exp' with expression of type 'int'}}
  auto e15 = new Exp[]{1};  // expected-error {{no viable conversion from 'int' to 'Exp'}}
  // expected-error@-1 {{cannot initialize array element of type 'Exp' with expression of type 'int'}}
  (void)e1; (void)e2; (void)e3; (void)e4; (void)e5; (void)e6; (void)e7;
  (void)e8; (void)e9; (void)e10; (void)e11; (void)e12; (void)e13; (void)e14;
  (void)e15;
}

consteval int evalNewArray() {
  int* a = new int[]{1, 2, 3};
  int* b = new int[](4, 5);
  char* c = new char[]{"cde"};
  char* d = new char[]("gh");
  char* e = new char[4]("gh");
  int* f = new int[]{};
  auto g = new int[][2]{1, 2, 3};
  WithDef* h = new WithDef[3](10, 20);
  int r = a[2] + b[1] + c[2] + d[1] + e[1] + e[3] + g[1][0] + g[1][1] +
          h[0].x + h[1].x + h[2].x;
  delete[] a;
  delete[] b;
  delete[] c;
  delete[] d;
  delete[] e;
  delete[] f;
  delete[] g;
  delete[] h;
  return r;
}

static_assert(evalNewArray() == 3 + 5 + 'e' + 'h' + 'h' + 0 + 3 + 0 + 10 + 20 + 7);
