// RUN: %cxx --target=arm64-apple-macosx -verify -fsyntax-only %s
// RUN: %cxx --target=aarch64-linux-gnu -verify -fsyntax-only %s

// clang-format off

struct A {
  friend void befriended(A);
};

void declaresUnseen() { void unseen(); }
void callsUnseen() { unseen(); }
// expected-error@-1 {{use of undeclared identifier 'unseen'}}

void declaresHidden() { void hidden(int); }
void redeclaresHidden() { void hidden(int); }
void callsHidden() { hidden(1); }
// expected-error@-1 {{use of undeclared identifier 'hidden'}}

void declaresByArgument() { void byArgument(A); }
void callsByArgument() { byArgument(A{}); }
// expected-error@-1 {{use of undeclared identifier 'byArgument'}}

void declaresVisible() { void visible(int); }
void visible(int);
void redeclaresVisible() { void visible(int); }
void callsVisible() { visible(1); }

void redeclaresBefriended() { void befriended(A); }
void callsBefriended() { befriended(A{}); }
void namesBefriended() { void (*function)(A) = befriended; }
// expected-error@-1 {{use of undeclared identifier 'befriended'}}

struct Number {
  int value;
};

constexpr auto sumInBlock(Number number) -> int {
  constexpr auto operator+(Number, int) -> int;
  constexpr auto operator+(Number, long) -> int;
  return number + 1;
}

constexpr auto operator+(Number, int) -> int { return 3; }
constexpr auto operator+(Number, long) -> int { return 4; }
static_assert(sumInBlock(Number{}) == 3);
