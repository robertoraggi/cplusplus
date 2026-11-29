// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct Member {
  void f() = default;  // expected-error {{an explicitly-defaulted function shall be a special member function, comparison operator function, or postfix increment or decrement operator function}}
};

void freeFunction() = default;  // expected-error {{an explicitly-defaulted function shall be a special member function, comparison operator function, or postfix increment or decrement operator function}}

struct OutOfClass {
  void f();
};
void OutOfClass::f() = default;  // expected-error {{an explicitly-defaulted function shall be a special member function, comparison operator function, or postfix increment or decrement operator function}}

struct Converting {
  Converting(int) = default;  // expected-error {{an explicitly-defaulted function shall be a special member function, comparison operator function, or postfix increment or decrement operator function}}
};

struct ConstructorTemplate {
  template <class T>
  ConstructorTemplate(T) = default;  // expected-error {{an explicitly-defaulted function shall be a special member function, comparison operator function, or postfix increment or decrement operator function}}
};

struct Prefix {
  int i;
  Prefix& operator++() = default;  // expected-error {{an explicitly-defaulted function shall be a special member function, comparison operator function, or postfix increment or decrement operator function}}
};

struct Plus {
  Plus operator+(const Plus&) const = default;  // expected-error {{an explicitly-defaulted function shall be a special member function, comparison operator function, or postfix increment or decrement operator function}}
};

struct OtherAssignment {
  OtherAssignment& operator=(int) = default;  // expected-error {{an explicitly-defaulted function shall be a special member function, comparison operator function, or postfix increment or decrement operator function}}
};

struct SpecialMembers {
  int i;
  SpecialMembers() = default;
  SpecialMembers(const SpecialMembers&) = default;
  SpecialMembers(SpecialMembers&&) = default;
  SpecialMembers& operator=(const SpecialMembers&) = default;
  SpecialMembers& operator=(SpecialMembers&&) = default;
  ~SpecialMembers() = default;
  bool operator==(const SpecialMembers&) const = default;
};

template <class T>
struct Templated {
  Templated(T) = default;  // expected-error {{an explicitly-defaulted function shall be a special member function, comparison operator function, or postfix increment or decrement operator function}}
};

Templated<int> templated(1);  // expected-note {{in instantiation of template class 'Templated<int>' requested here}}
