// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

void deleted() = delete;
void defined();

template <void (&F)()>
struct X {};

void (*pointer)() = deleted;
// expected-error@-1 {{use of deleted function 'deleted'}}
void (&reference)() = deleted;
// expected-error@-1 {{use of deleted function 'deleted'}}
X<deleted> argument;
// expected-error@-1 {{use of deleted function 'deleted'}}

void choose(bool b) {
  auto p = b ? deleted : defined;
  // expected-error@-1 {{use of deleted function 'deleted'}}
}

struct S {
  static void shared() = delete;
};

void access(S s) {
  void (*p)() = s.shared;
  // expected-error@-1 {{use of deleted function 'shared'}}
}
