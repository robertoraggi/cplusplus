// RUN: %cxx -verify -fcheck %s
// expected-no-diagnostics

template <class T>
struct BadDefaultVBase {
  BadDefaultVBase() { T::does_not_exist(); }
  BadDefaultVBase(int) {}
};

struct UnusedExplicitDefault : virtual BadDefaultVBase<int> {
  UnusedExplicitDefault() = default;
  UnusedExplicitDefault(int) : BadDefaultVBase<int>(0) {}
};

struct UnusedImplicitDefault : virtual BadDefaultVBase<int> {};

struct ExplicitVBaseInit : virtual BadDefaultVBase<int> {
  ExplicitVBaseInit(int) : BadDefaultVBase<int>(0) {}
};

struct DelegatingBeforeTarget : virtual BadDefaultVBase<int> {
  DelegatingBeforeTarget() : DelegatingBeforeTarget(1) {}
  DelegatingBeforeTarget(int) : BadDefaultVBase<int>(0) {}
};

struct Desc {
  const char* text;
  Desc(const char* text) : text(text) {}
};

struct Option {
  const char* text;
  template <class... Args>
  Option(int, Args&&... args) : text(firstText(args...)) {}
  static auto firstText(const Desc& d) -> const char* { return d.text; }
};

struct VBase {};

struct Outer {
  struct InnerExplicit : virtual VBase {
    Option opt{k, Desc("explicit")};
    int value = k;
    InnerExplicit() = default;
  };

  struct InnerImplicit : virtual VBase {
    Option opt{k, Desc("implicit")};
    int value = k;
  };

  static constexpr int k = 7;
};

void use() {
  UnusedExplicitDefault a(1);
  ExplicitVBaseInit b(2);
  DelegatingBeforeTarget c;
  Outer::InnerExplicit d;
  Outer::InnerImplicit e;
  (void)a;
  (void)b;
  (void)c;
  (void)d;
  (void)e;
}
