// RUN: %cxx -std=c++20 -verify -fsyntax-only %s

alignas(16) char buffer[16];
struct alignas(32) Aligned {
  alignas(8) int member;
};

// expected-error@+1 {{'alignas' attribute cannot be applied to an enumeration}}
enum class alignas(8) Scoped : int { a };
// expected-error@+1 {{'alignas' attribute cannot be applied to an enumeration}}
enum alignas(8) Unscoped { b };
// expected-error@+1 {{'alignas' attribute cannot be applied to an enumeration}}
enum class alignas(8) Opaque : int;

struct BitField {
  // expected-error@+1 {{'alignas' attribute cannot be applied to a bit-field}}
  alignas(8) int bits : 3;
};

// expected-error@+1 {{'alignas' attribute cannot be applied to a function parameter}}
void parameter(alignas(8) int p);

// expected-error@+1 {{'alignas' attribute cannot be applied to a function}}
alignas(8) void function();

// expected-error@+1 {{'alignas' attribute cannot be applied to a typedef-name}}
alignas(8) typedef int Typedef;

// expected-error@+1 {{'alignas' attribute cannot be applied to a typedef-name}}
using Alias alignas(8) = int;

// expected-error@+1 {{'alignas' attribute cannot be applied to a type}}
int alignas(8) typed;

// expected-error@+1 {{'alignas' attribute cannot be applied to a namespace}}
namespace alignas(8) N {}

void statement() {
  // expected-error@+1 {{'alignas' attribute cannot be applied to a statement}}
  alignas(8);
}

struct Members {
  // expected-warning@+1 {{an attribute-specifier-seq shall not appear in a member-declaration without a member-declarator-list}}
  [[maybe_unused]];
  // expected-error@+1 {{'alignas' attribute cannot be applied to a function}}
  alignas(8) static void f();
};

// expected-error@+1 {{an attribute-specifier-seq cannot precede a type-specifier-seq}}
using Cacheline = alignas(64) char[64];
