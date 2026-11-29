// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

auto self = (self);
// expected-error@-1 {{cannot name 'self' while its placeholder type is undeduced}}
