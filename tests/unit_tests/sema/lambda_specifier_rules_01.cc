// RUN: %cxx -std=c++26 -fsyntax-only -verify %s

auto repeated = [](int) mutable mutable {};               // expected-error {{duplicate 'mutable' in a lambda-declarator}}
auto constant = [](int) constexpr consteval {};           // expected-error {{a lambda cannot be both 'constexpr' and 'consteval'}}
auto mutableStatic = [] static mutable {};                // expected-error {{a lambda cannot be both 'mutable' and 'static'}}
auto explicitMutable = [](this auto self) mutable {};     // expected-error {{a lambda with an explicit object parameter cannot be 'mutable'}}
auto explicitStatic = [](this auto self) static {};       // expected-error {{a lambda with an explicit object parameter cannot be 'static'}}

void captures() {
  int value = 0;
  auto capture = [value] static {};         // expected-error {{a 'static' lambda cannot have captures}}
  auto captureDefault = [&] static {};      // expected-error {{a 'static' lambda cannot have captures}}
}

auto constantMutable = [](int) constexpr mutable {};
auto staticConstant = [](auto) static constexpr {};
template <class T>
void instantiated(T value) {
  [value](T) mutable constexpr {}(value);
}
template void instantiated(int);
