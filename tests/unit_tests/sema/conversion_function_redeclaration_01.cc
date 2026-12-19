// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct Plain {
  template <class T>
  operator T();
  template <class T>
  operator T*();
  operator int();
  operator int() const;
  operator auto();
};
template <class U>
Plain::operator U() {
  return U();
}
template <class U>
Plain::operator U*() {
  return nullptr;
}
Plain::operator int() { return 1; }
Plain::operator int() const { return 2; }
Plain::operator auto() { return 'c'; }
Plain::operator long() { return 1; }
// expected-error@-1 {{qualified name 'operator long' does not correspond to any declaration nominable in 'Plain'}}

struct Traits {
  using type = int;
  static constexpr int n = 3;
};

template <class T>
struct Primary {
  operator typename T::type();
  operator decltype(T::n + 1)*();
  template <class U>
  operator decltype(U() + T::n)**();
  template <class U>
  operator U T::*();
};
template <class V>
Primary<V>::operator typename V::type() {
  return 1;
}
template <class V>
Primary<V>::operator decltype(V::n + 1)*() {
  return nullptr;
}
template <class V>
template <class W>
Primary<V>::operator decltype(W() + V::n)**() {
  return nullptr;
}
template <class V>
template <class W>
Primary<V>::operator W V::*() {
  return nullptr;
}

template <class T>
struct Primary<T*> {
  template <class U>
  operator U();
};
template <class T>
template <class U>
Primary<T*>::operator U() {
  return U();
}

template <>
struct Primary<int> {
  template <class T>
  operator T();
  template <class T>
  operator T*() const;
};
template <class T>
Primary<int>::operator T() {
  return T();
}
template <class T>
Primary<int>::operator T&() {
  throw 1;
}
// expected-error@-3 {{qualified name 'operator type template parameter&' does not correspond to any declaration nominable in 'Primary<int>'}}
template <class T>
Primary<int>::operator T*() {
  return nullptr;
}
// expected-error@-3 {{qualified name 'operator type template parameter*' does not correspond to any declaration nominable in 'Primary<int>'}}

void use(Plain plain, Primary<Traits> traits, Primary<int> number) {
  short s = static_cast<short>(plain);
  int i = traits;
  int* p = traits;
  long l = static_cast<long>(number);
}

struct Duplicates {
  template <class U>
  operator U();  // expected-note {{previous declaration is here}}
  template <class V>
  operator V();  // expected-error {{class member cannot be redeclared}}
  operator int();  // expected-note {{previous declaration is here}}
  operator int();  // expected-error {{class member cannot be redeclared}}
};

template <class T>
struct DependentDuplicates {
  operator decltype(T() + 1)();  // expected-note {{previous declaration is here}}
  operator decltype(T() + 1)();  // expected-error {{class member cannot be redeclared}}
  operator decltype(T() + 2)();
};
