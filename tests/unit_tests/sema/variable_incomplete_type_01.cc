// RUN: %cxx -verify -fsyntax-only -std=c++26 %s

struct Incomplete;

// expected-error@+1 {{variable has incomplete type 'Incomplete'}}
Incomplete namespace_scope;

extern Incomplete declared_only;
Incomplete* pointer;
Incomplete& reference = *pointer;

// expected-error@+1 {{variable has incomplete type 'void'}}
void void_variable;

// expected-error@+1 {{variable has incomplete type 'int []'}}
int unknown_bound[];

int deduced_bound[] = {1, 2, 3};
static_assert(sizeof(deduced_bound) == 3 * sizeof(int));

// expected-error@+1 {{invalid application of 'sizeof' to an incomplete type 'int []'}}
static_assert(sizeof(int[]) > 0);
// expected-error@-1 {{static assertion expression is not an integral constant expression}}

template <class T>
struct Wrapper {
  T value;
};

Wrapper<int> instantiated;

void block_scope() {
  // expected-error@+1 {{variable has incomplete type 'Incomplete'}}
  Incomplete local;
  // expected-error@+1 {{variable has incomplete type 'Incomplete [2]'}}
  Incomplete array[2];
}
