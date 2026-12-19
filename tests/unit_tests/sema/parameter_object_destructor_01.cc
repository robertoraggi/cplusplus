// RUN: %cxx -std=c++20 -verify -fsyntax-only %s

class Private {
  ~Private();

 public:
  Private();
  Private(int);
  Private operator-() const;
};

Private make();
Private& lvalue();

struct ByValue {
  ByValue(Private);
  ByValue(int, Private);
};
struct ByReference {
  ByReference(const Private&);
};
struct ByEllipsis {
  ByEllipsis(...);
};

ByValue value1(make());  // expected-error {{calling a private destructor of class 'Private'}}
ByValue value2{make()};  // expected-error {{calling a private destructor of class 'Private'}}
ByValue value3 = make();  // expected-error {{calling a private destructor of class 'Private'}}
ByValue value4(1, 2);  // expected-error {{calling a private destructor of class 'Private'}}
ByValue value5{1, {}};  // expected-error {{calling a private destructor of class 'Private'}}
ByReference reference1(make());  // expected-error {{calling a private destructor of class 'Private'}}
ByReference reference2{make()};  // expected-error {{calling a private destructor of class 'Private'}}
ByReference reference3 = make();  // expected-error {{calling a private destructor of class 'Private'}}
ByReference reference4 = lvalue();
ByEllipsis ellipsis1 = make();  // expected-error {{calling a private destructor of class 'Private'}}
ByEllipsis ellipsis2 = lvalue();  // expected-error {{calling a private destructor of class 'Private'}}

void takesValue(ByValue);
void takesReference(const ByReference&);
void takesEllipsis(...);

void calls() {
  new ByValue(make());  // expected-error {{calling a private destructor of class 'Private'}}
  takesValue(make());  // expected-error {{calling a private destructor of class 'Private'}}
  takesReference(make());  // expected-error {{calling a private destructor of class 'Private'}}
  takesReference(lvalue());
  takesEllipsis(make());  // expected-error {{calling a private destructor of class 'Private'}}
  takesEllipsis(lvalue());  // expected-error {{calling a private destructor of class 'Private'}}
  auto lambda = [](const Private&) {};
  lambda(make());  // expected-error {{calling a private destructor of class 'Private'}}
}

struct Derived : ByValue {
  Derived() : ByValue(make()) {}  // expected-error {{calling a private destructor of class 'Private'}}
};

struct Member {
  ByValue value;
  Member() : value(make()) {}  // expected-error {{calling a private destructor of class 'Private'}}
};

ByValue array[1] = {make()};  // expected-error {{calling a private destructor of class 'Private'}}

struct Aggregate {
  ByValue value;
};

Aggregate aggregate = {make()};  // expected-error {{calling a private destructor of class 'Private'}}

struct DefaultArgument {
  DefaultArgument(const Private& = make());  // expected-error {{calling a private destructor of class 'Private'}}
};

DefaultArgument defaultArgument;
