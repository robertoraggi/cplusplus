// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

template <class T, class U>
constexpr bool same = false;
template <class T>
constexpr bool same<T, T> = true;

struct H {
  int x = 1;
  constexpr auto is_recr(int il) const -> bool { return il == x; }
};

struct K {
  int value;
  template <class F>
  constexpr K(F f) : value(f(1)) {}
};

struct S {
  H hparams;
  int a, b, c, d, e, f, g, h;
  K k;

  constexpr S(int v)
      : a([&](int il) { return !hparams.is_recr(il); }(0)),
        b([&](int) { return this->hparams.x; }(0)),
        c([&](int) { return [&](int) { return hparams.x + v; }(0); }(0)),
        d([=](int) {
          static_assert(same<decltype((v)), const int&>);
          return v;
        }(0)),
        e([=](int) {
          return [&](int) {
            static_assert(same<decltype((v)), const int&>);
            return v;
          }(0);
        }(0)),
        f([&](auto x) { return hparams.x + x; }(1)),
        g([&](int) { return [v] { return v; }(); }(0)),
        h([&](int) { return [this] { return hparams.x; }(); }(0)),
        k([&](int il) { return hparams.is_recr(il); }) {}

  auto member() const -> decltype([&](int) {
    static_assert(same<decltype(this), const S*>);
    return 0;
  }(0));
};

template <class T>
struct TS {
  T t;
  int k;
  constexpr TS(int v) : t(), k([&](int) { return t.x + v; }(0)) {}
  constexpr TS(char v)
      : t(), k([=](int) {
          static_assert(same<decltype((v)), const char&>);
          return t.x;
        }(0)) {}
};

static_assert(S(1).a == 1 && S(1).c == 2 && S(1).f == 2 && S(1).k.value);
static_assert(TS<H>(1).k == 2 && TS<H>('a').k == 1);
