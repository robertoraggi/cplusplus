// RUN: %cxx -std=c++20 -verify -fsyntax-only %s

struct Abstract {
  virtual void f() = 0;
};

struct Concrete : Abstract {
  void f() override {}
};

struct Incomplete;

void parameter(Abstract) {}  // expected-error {{parameter type 'Abstract' of a function definition is abstract}}
Abstract result() { throw 1; }  // expected-error {{return type 'Abstract' of a function definition is abstract}}

void declaration(Abstract);
Abstract declared();
void deleted(Abstract) = delete;
void indirect(Abstract*, Abstract&) {}
void concrete(Concrete) {}

auto lambdaParameter = [](Abstract) {};  // expected-error {{parameter type 'Abstract' of a function definition is abstract}}
auto lambdaIncomplete = [](Incomplete) {};  // expected-error {{parameter type 'Incomplete' of a function definition is incomplete}}
auto lambdaResult = []() -> Abstract { throw 1; };  // expected-error {{return type 'Abstract' of a function definition is abstract}}
auto lambdaIndirect = [](Abstract*, Incomplete&) {};

template <class T>
void dependent(T) {}
