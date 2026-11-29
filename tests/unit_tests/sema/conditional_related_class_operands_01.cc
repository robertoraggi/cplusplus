// RUN: %cxx -verify -fsyntax-only %s

struct Base {
  Base(const char*) {}
};

struct Derived : Base {
  Derived(Base value) : Base(value) {}
};

Derived make();

Base prvalue(bool condition) { return condition ? Base("") : make(); }

Base reversed(bool condition) { return condition ? make() : Base(""); }

class Private : public Base {
  Private(Base value) : Base(value) {}
  friend Private make_private();
};

Private make_private();

Base inaccessible(bool condition) {
  return condition ? Base("") : make_private();
}

struct Left;

struct Right {
  Right(Left);
};

struct Left {
  Left(Right);
};

void unrelated(bool condition, Left left, Right right) {
  // expected-error@2 {{ambiguous conversion between conditional operands}}
  // expected-error@1 {{left operand to ? is 'Left', but right operand is of type 'Right'}}
  (void)(condition ? left : right);
}
