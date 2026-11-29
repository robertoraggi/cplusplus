// RUN: %cxx -verify -fcheck %s

template <class T>
struct BadDefaultVBase {
  BadDefaultVBase() {
    T::does_not_exist();  // expected-error {{type 'int' cannot be used prior to '::' because it has no members}}
  }
};

struct UsedDefault : virtual BadDefaultVBase<int> {
  UsedDefault() = default;
};

void use() {
  UsedDefault u;
  (void)u;
}
