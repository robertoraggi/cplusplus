// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

#include <typeinfo>

auto declared();

using Type = decltype(declared);
// expected-error@-1 {{cannot name 'declared' while its placeholder type is undeduced}}
unsigned long size = sizeof(&declared);
// expected-error@-1 {{cannot name 'declared' while its placeholder type is undeduced}}
bool nothrow = noexcept(declared);
// expected-error@-1 {{cannot name 'declared' while its placeholder type is undeduced}}
const std::type_info& info = typeid(declared);
// expected-error@-1 {{cannot name 'declared' while its placeholder type is undeduced}}
