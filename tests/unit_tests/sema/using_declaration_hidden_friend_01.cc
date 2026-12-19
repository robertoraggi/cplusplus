// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

namespace ns {
struct P {
  operator int() const;
  friend char select(const P&) { return 'c'; }
  friend char only(P) { return 'c'; }
  friend char revealed(P);
};
int select(int);
int revealed(int);

template <class T>
struct N {
  friend char exchange(N&, N&) { return 'c'; }
};
template <class T>
int exchange(T&, T&);
}  // namespace ns

using ns::only;  // expected-error {{using declaration refers to unresolved name 'only'}}

namespace earlier {
using ns::revealed;
using ns::select;
}  // namespace earlier

namespace ns {
char revealed(P);
}

namespace later {
using ns::revealed;
}

static_assert(__is_same(decltype(earlier::select(ns::P{})), int));
static_assert(__is_same(decltype(earlier::revealed(ns::P{})), int));
static_assert(__is_same(decltype(later::revealed(ns::P{})), char));
static_assert(__is_same(decltype(select(ns::P{})), char));

int (*named)(int) = earlier::select;
char (*hidden)(const ns::P&) = earlier::select;  // expected-error {{cannot initialize type 'char (*)(const ns::P&)' with expression of type 'int (int)'}}

template <class T>
auto exchangeInTemplate(T& a, T& b) {
  using ns::exchange;
  return exchange(a, b);
}

template <class T>
auto exchangeInLambda(T& a, T& b) {
  return [](auto& x, auto& y) {
    using ns::exchange;
    return exchange(x, y);
  }(a, b);
}

extern int i;
extern ns::N<int> n;
static_assert(__is_same(decltype(exchangeInTemplate(i, i)), int));
static_assert(__is_same(decltype(exchangeInLambda(i, i)), int));
static_assert(__is_same(decltype(exchangeInTemplate(n, n)), char));
static_assert(__is_same(decltype(exchangeInLambda(n, n)), char));
