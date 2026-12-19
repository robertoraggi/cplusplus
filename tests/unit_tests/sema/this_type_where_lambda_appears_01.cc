// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

template <class A, class B>
constexpr bool same = false;
template <class A>
constexpr bool same<A, A> = true;

struct S {
  int x;

  void generic_lambda_declarator() const {
    auto l = [=]<class T>(T) -> decltype(this) { return this; };
    static_assert(same<decltype(l(0)), const S*>);
  }

  void lambda_declarator() volatile {
    auto l = [this](int) -> decltype(this) { return this; };
    static_assert(same<decltype(l(0)), volatile S*>);
  }

  void requires_parameters() const {
    static_assert(requires(int t) { requires same<decltype(this), const S*>; });
  }

  // expected-error@+1 {{invalid use of non-static data member 'x'}}
  int default_argument(int = [] { return x; }());
};
