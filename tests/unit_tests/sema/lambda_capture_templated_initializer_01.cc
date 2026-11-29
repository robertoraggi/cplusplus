// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

template <class T>
int variable = [] {
  int local = 1;
  auto lambda = [local] { return local; };
  return lambda();
}();

template <class T>
struct Holder {
  static inline int member = [] {
    int local = 2;
    auto lambda = [local] { return local; };
    return lambda();
  }();
};

int use = variable<int> + Holder<int>::member;
