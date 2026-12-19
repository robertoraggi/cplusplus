// RUN: %cxx -verify -fsyntax-only -std=c++23 %s

struct Final {
  virtual void function(int) final;  // expected-note {{overridden final function is here}}
};

struct Overloaded : Final {
  template <class T>
  void function(T);
  void function(int);  // expected-error {{declaration of 'function' overrides a 'final' function}}
};

struct Base {
  virtual void function(int);
};

template <class U>
struct Enclosing : Base {
  void function(U) override;  // expected-error {{'function' marked 'override' but does not override any member function}}
  template <class T>
  void function(T);
};

template struct Enclosing<int>;
template struct Enclosing<char>;  // expected-note {{in instantiation of template class 'Enclosing<char>' requested here}}
