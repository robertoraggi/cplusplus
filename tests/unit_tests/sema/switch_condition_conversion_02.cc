// RUN: %cxx -verify -fsyntax-only %s

struct ValueAndReference {
  operator int();
  operator int&();
};

struct ConstAndPlain {
  operator const int();
  operator int();
};

struct CvOverloads {
  operator int() const;
  operator int();
};

struct ExplicitAndLong {
  explicit operator int();
  operator long();
};

struct DoubleAndInt {
  operator double();
  operator int();
};

struct Template {
  template <class T>
  operator T();
};

struct RvalueReference {
  operator int&&();
};

struct Base {
  operator int();
};

struct Derived : Base {
  operator long();
};

struct Hiding : Base {
  operator int();
};

void accepted(CvOverloads a, ExplicitAndLong b, DoubleAndInt c,
              RvalueReference d, Hiding e) {
  switch (a) {
  }
  switch (b) {
  }
  switch (c) {
  }
  switch (d) {
  }
  switch (e) {
  }
}

void rejected(ValueAndReference a, ConstAndPlain b, Template c, Derived d) {
  switch (a) {  // expected-error {{condition of type 'ValueAndReference' is not of integral or enumeration type}}
  }
  switch (b) {  // expected-error {{condition of type 'ConstAndPlain' is not of integral or enumeration type}}
  }
  switch (c) {  // expected-error {{condition of type 'Template' is not of integral or enumeration type}}
  }
  switch (d) {  // expected-error {{condition of type 'Derived' is not of integral or enumeration type}}
  }
}
