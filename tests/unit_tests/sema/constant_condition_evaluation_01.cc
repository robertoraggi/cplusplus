// RUN: %cxx -verify -fsyntax-only %s

constexpr bool jump(bool value) {
  if (value) goto done;
  return false;
done:
  return true;
}

constexpr bool assembly(bool value) {
  if (value) asm volatile("" ::: "memory");
  return true;
}

static_assert(!jump(false));
static_assert(assembly(false));
static_assert(jump(true));      // expected-error {{static assertion expression is not an integral constant expression}}
static_assert(assembly(true));  // expected-error {{static assertion expression is not an integral constant expression}}

constexpr bool same_address(int& left, int& right) {
  return &left == &right;
}

int object;
int other;
static_assert(same_address(object, object));
static_assert(!same_address(object, other));
