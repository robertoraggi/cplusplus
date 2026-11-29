// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

#include <typeinfo>

void deleted() = delete;

void use() {
  deleted;
  // expected-error@-1 {{use of deleted function 'deleted'}}
  (void)deleted;
  // expected-error@-1 {{use of deleted function 'deleted'}}
}

using Type = decltype(deleted);
// expected-error@-1 {{use of deleted function 'deleted'}}
bool nothrow = noexcept(deleted);
// expected-error@-1 {{use of deleted function 'deleted'}}
const std::type_info& info = typeid(deleted);
// expected-error@-1 {{use of deleted function 'deleted'}}
