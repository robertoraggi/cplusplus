// RUN: %cxx -std=c++20 -verify -fsyntax-only %s

template <class Base>
struct Factory {
  template <class T>
  // expected-error@+1 {{base class 'Incomplete' is incomplete}}
  struct Register : Base {
    // expected-error@+2 {{'run' marked 'override' but does not override any member function}}
    // expected-error@+1 {{declaration of 'run' overrides a 'final' function}}
    void run() override {}
  };
};

struct NoVirtual : Factory<NoVirtual> {};
// expected-note@+1 {{in instantiation of template class 'Register<int>' requested here}}
NoVirtual::Register<int> missing;

struct FinalFunction : Factory<FinalFunction> {
  // expected-note@+1 {{overridden final function is here}}
  virtual void run() final {}
};
// expected-note@+1 {{in instantiation of template class 'Register<int>' requested here}}
FinalFunction::Register<int> overridesFinal;

struct Incomplete : Factory<Incomplete> {
  // expected-note@+1 {{in instantiation of template class 'Register<int>' requested here}}
  Register<int> tooEarly;
  virtual void run() {}
};

template <class B>
struct WithBase {
  template <class T>
  // expected-error@+2 {{cannot derive from 'final' class 'Sealed'}}
  // expected-error@+1 {{union 'Union' cannot be used as a base class}}
  struct Derived : B {};
};

struct Sealed final {};
// expected-note@+1 {{in instantiation of template class 'Derived<int>' requested here}}
WithBase<Sealed>::Derived<int> derivesFromFinal;

union Union {
  int member;
};
// expected-note@+1 {{in instantiation of template class 'Derived<int>' requested here}}
WithBase<Union>::Derived<int> derivesFromUnion;

struct FixedBase {
  virtual void accept(int) {}
};

template <class T>
struct WithParameter : FixedBase {
  // expected-error@+1 {{'accept' marked 'override' but does not override any member function}}
  void accept(T) override {}
};

// expected-note@+1 {{in instantiation of template class 'WithParameter<char>' requested here}}
WithParameter<char> wrongSignature;
