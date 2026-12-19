// RUN: %cxx -std=c++20 -verify -fsyntax-only %s

class Private {
  ~Private();

 public:
  Private();
  Private(int);
  int member;
  int function() const;
  operator int() const;
};

Private make();
void byReference(const Private&);
void byRvalueReference(Private&&);

void discarded(bool condition) {
  make();  // expected-error {{calling a private destructor of class 'Private'}}
  (void)make();  // expected-error {{calling a private destructor of class 'Private'}}
  make(), 1;  // expected-error {{calling a private destructor of class 'Private'}}
  1, make();  // expected-error {{calling a private destructor of class 'Private'}}
  condition ? make() : make();  // expected-error {{calling a private destructor of class 'Private'}}
  for (make(); false;) {  // expected-error {{calling a private destructor of class 'Private'}}
  }
}

void memberAccess() {
  (void)make().member;  // expected-error {{calling a private destructor of class 'Private'}}
  make().function();  // expected-error {{calling a private destructor of class 'Private'}}
}

void referenceBinding() {
  const Private& reference1 = make();  // expected-error {{calling a private destructor of class 'Private'}}
  Private&& reference2 = 1;  // expected-error {{calling a private destructor of class 'Private'}}
  Private&& reference3{make()};  // expected-error {{calling a private destructor of class 'Private'}}
  byReference(make());  // expected-error {{calling a private destructor of class 'Private'}}
  byReference(1);  // expected-error {{calling a private destructor of class 'Private'}}
  byRvalueReference(make());  // expected-error {{calling a private destructor of class 'Private'}}
  (void)static_cast<const Private&>(make());  // expected-error {{calling a private destructor of class 'Private'}}
  (void)static_cast<const Private&>(1);  // expected-error {{calling a private destructor of class 'Private'}}
}

void conversionFunction() {
  int value = make();  // expected-error {{calling a private destructor of class 'Private'}}
  const int& reference = make();  // expected-error {{calling a private destructor of class 'Private'}}
  if (make()) {  // expected-error {{calling a private destructor of class 'Private'}}
  }
  switch (make()) {  // expected-error {{calling a private destructor of class 'Private'}}
    default:
      break;
  }
}

void unevaluated() {
  (void)sizeof(make());  // expected-error {{calling a private destructor of class 'Private'}}
  (void)noexcept(make());  // expected-error {{calling a private destructor of class 'Private'}}
  static_assert(requires { make(); });  // expected-error {{calling a private destructor of class 'Private'}}
  using Type1 = decltype(make());
  using Type2 = decltype((make()));
  using Type3 = decltype(0, make());
  using Type4 = decltype(make().member);  // expected-error {{calling a private destructor of class 'Private'}}
}

Private* allocated() { return new Private(); }

struct Deleted {
  ~Deleted() = delete;
  int member;
};

Deleted makeDeleted();
void byReference(const Deleted&);

void deleted() {
  makeDeleted();  // expected-error {{attempt to use a deleted destructor}}
  (void)makeDeleted().member;  // expected-error {{attempt to use a deleted destructor}}
  byReference(makeDeleted());  // expected-error {{attempt to use a deleted destructor}}
  const Deleted& reference = makeDeleted();  // expected-error {{attempt to use a deleted destructor}}
}

struct Base {
 protected:
  ~Base();
};

struct Derived : Base {};

Derived makeDerived();
void byReference(const Base&);

void boundToBase() {
  const Base& reference = makeDerived();
  byReference(makeDerived());
}
