// RUN: %cxx -std=c++20 -verify -fsyntax-only %s

struct ProtectedBase {
  ProtectedBase(char*);

 protected:
  ProtectedBase(int);
};

struct InheritsProtected : ProtectedBase {
  using ProtectedBase::ProtectedBase;
  static void inside() { InheritsProtected object(1); }
};

InheritsProtected outside(1);  // expected-error {{calling a protected constructor of class 'ProtectedBase'}}

void allocate() {
  new InheritsProtected(1);  // expected-error {{calling a protected constructor of class 'ProtectedBase'}}
}

void take(InheritsProtected);

void convert() {
  take(1);  // expected-error {{calling a protected constructor of class 'ProtectedBase'}}
}

struct DerivedAgain : InheritsProtected {
  DerivedAgain() : InheritsProtected(1) {}
};

class PrivateBase {
  PrivateBase(int);
  friend void befriended();

 public:
  PrivateBase();
};

struct InheritsPrivate : PrivateBase {
  using PrivateBase::PrivateBase;
};

void befriended() { InheritsPrivate object(1); }

void unrelated() {
  InheritsPrivate object(1);  // expected-error {{calling a private constructor of class 'PrivateBase'}}
}

struct PublicBase {
  PublicBase(int);
};

struct PrivateUsingDeclaration : PublicBase {
 private:
  using PublicBase::PublicBase;
};

PrivateUsingDeclaration accessIgnored(1);

template <class T>
concept ConstructibleFromInt = requires { T(1); };

static_assert(!ConstructibleFromInt<InheritsProtected>);
static_assert(!ConstructibleFromInt<InheritsPrivate>);
static_assert(ConstructibleFromInt<PrivateUsingDeclaration>);
static_assert(!__is_constructible(InheritsProtected, int));
static_assert(!__is_convertible(int, InheritsProtected));
