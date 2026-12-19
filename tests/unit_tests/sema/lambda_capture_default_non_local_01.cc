// RUN: %cxx -verify -fsyntax-only %s

auto x = [=] { return 1; };  // expected-error {{a lambda-expression whose innermost enclosing scope is not a block scope cannot have a capture-default}}
void h(int k = [=] { return 1; }());  // expected-error {{a lambda-expression whose innermost enclosing scope is not a block scope cannot have a capture-default}}

template <int N = [=] { return 1; }()>  // expected-error {{a lambda-expression whose innermost enclosing scope is not a block scope cannot have a capture-default}}
int t() {
  return N;
}

// expected-error@+2 {{a lambda-expression whose innermost enclosing scope is not a block scope cannot have a simple-capture}}
// expected-error@+1 {{a lambda-expression appearing in a default argument cannot capture 'a'}}
int z(int a, int b = [a] { return 1; }());

struct S {
  int v = 1;
  int m = [=] { return [=] { return v; }(); }();
  auto member() const -> decltype([&] { return 0; }());  // expected-error {{a lambda-expression whose innermost enclosing scope is not a block scope cannot have a capture-default}}
  int p = [this] { return v; }();
  int q = [&] { return v; }();
  int n = [](int k = [=] { return 1; }()) { return k; }(1);
  static inline int s = [=] { return 1; }();  // expected-error {{a lambda-expression whose innermost enclosing scope is not a block scope cannot have a capture-default}}
  int g(int k = [=] { return 1; }());  // expected-error {{a lambda-expression whose innermost enclosing scope is not a block scope cannot have a capture-default}}
  int f;
  S(int a) : f([a] { return a; }()) {}
  S() : f([=] { return 1; }()) {}
};

void local() {
  int i = 1;
  struct L {
    int m = [=] { return 1; }();
    void g(int k = [=] { return 1; }());  // expected-error {{a lambda-expression whose innermost enclosing scope is not a block scope cannot have a capture-default}}
  };
  extern void g4(int = ([=] { return 0; })());
  (void)[](int k = [=] { return 1; }()) { return k; };
  (void)[&]() noexcept(noexcept([i] { return i; }())) { return i; };
  (void)[&]() -> decltype([i] { return i; }()) { return i; };
  if (int y = [=] { return i; }()) (void)y;
}
