// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct Unrelated {
  Unrelated(int);
};

struct BadDerived {
  using Alias = Unrelated;
  using Alias::Unrelated;  // expected-error {{'Unrelated' is not a direct base class of 'BadDerived'}}
};

struct GrandBase {
  GrandBase() = default;
  GrandBase(int);
};

struct MidBase : GrandBase {};

struct Indirect : MidBase {
  using MidBase::GrandBase;
  Indirect() = default;  // expected-note {{candidate constructor not viable: requires 0 arguments, but 1 was provided}}
  Indirect(const Indirect&) = delete;  // expected-note {{candidate constructor not viable: no known conversion from 'int' to 'const Indirect&' for argument 1}}
};

Indirect indirect(1);  // expected-error {{no matching constructor for initialization of 'Indirect'}}
