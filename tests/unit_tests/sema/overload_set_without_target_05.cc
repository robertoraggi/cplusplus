// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

void f(int);
template <class T>
void f(T);
static_assert(__is_same(decltype(f), void(int)));

void g(int);
template <class T = int>
void g();
static_assert(__is_same(decltype(&g), void (*)(int)));

template <class T = int>
void defaulted();
static_assert(__is_same(decltype(&defaulted), void (*)()));

template <class... T>
void variadic(T...);
static_assert(__is_same(decltype(&variadic), void (*)()));

template <class T, class U = int>
void explicitArguments(T, U);
static_assert(__is_same(decltype(&explicitArguments<char>),
                        void (*)(char, int)));

template <class T>
void deduced(T);

template <class T, class U>
void incomplete(T, U);

template <class T>
void nullary();
template <class T>
void unary(int);

void selections() {
  f;
  g;
  defaulted;
  variadic;
  &explicitArguments<char>;
  deduced;
  // expected-error@-1 {{overload set 'deduced' does not select exactly one function}}
  &incomplete<int>;
  // expected-error@-1 {{overload set 'incomplete' does not select exactly one function}}
}
