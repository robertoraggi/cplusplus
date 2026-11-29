// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

namespace before_def {
namespace impl {
int create();
}

int wrapper() { return impl::create(); }

namespace impl {
template <typename Derived>
struct Base {
  friend int create() { return Derived::value; }
};
}  // namespace impl

struct Derived : impl::Base<Derived> {
  static constexpr int value = 42;
};
}  // namespace before_def

namespace after_def {
namespace impl {
constexpr int compute();
template <typename Derived>
struct Base {
  friend constexpr int compute() { return Derived::value; }
};
}  // namespace impl

struct Derived : impl::Base<Derived> {
  static constexpr int value = 99;
};

namespace impl {
constexpr int compute();
}

static_assert(impl::compute() == 99);
}  // namespace after_def

namespace unused_friend {
namespace impl {
int never_called();
template <typename T>
struct Base {
  friend int never_called() { return T::nonexistent_member; }
};
}  // namespace impl

struct Derived : impl::Base<Derived> {};
Derived d;
}  // namespace unused_friend
