// RUN: %cxx -verify -fsyntax-only %s

struct Base {
  virtual ~Base();
};

template <class T>
struct Derived : Base {
  T value;
};

template <class T>
struct Other : Base {};

template <class T>
struct Wrapper : Base {};

template <class T>
struct Declared;

Derived<int>* pointer(Base* b) { return dynamic_cast<Derived<int>*>(b); }

Other<int>& reference(Base& b) { return dynamic_cast<Other<int>&>(b); }

Base* upcast(Wrapper<int>* w) { return dynamic_cast<Base*>(w); }

static_assert(sizeof(Derived<int>) > sizeof(Base));

Declared<int>* declared(Base* b) {
  return dynamic_cast<Declared<int>*>(b);  // expected-error {{'Declared<int>' is an incomplete class type}}
}
