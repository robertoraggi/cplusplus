// RUN: %cxx -std=c++20 -verify -fsyntax-only %s
// expected-no-diagnostics

template <class Base>
struct Factory {
  template <class T>
  struct Register : Base {
    constexpr int value() const override { return sizeof(T); }
    ~Register() override = default;
    using Result = typename Base::Result;
  };
};

struct Used : Factory<Used> {
  using Result = int;
  virtual constexpr int value() const { return 0; }
  virtual ~Used() = default;
};

struct Unused : Factory<Unused> {};
Unused::Register<int>* pointer;

static_assert(__has_virtual_destructor(Used::Register<int>));
static_assert(__is_same(Used::Register<int>::Result, int));

template struct Factory<Used>::Register<int>;

template <class Base>
struct Selected {
  template <class T>
  struct Register : Base {
    void absent() override {}
  };

  template <class T>
  struct Register<T*>;
};

template <class Base>
template <class T>
struct Selected<Base>::Register<T*> : Base {
  int value() const override { return sizeof(T); }
};

struct SelectBase : Selected<SelectBase> {
  virtual int value() const { return 0; }
};

SelectBase::Register<char*> selected;

struct FixedBase {
  virtual void accept(int) {}
};

template <class Outer>
struct FixedFactory {
  template <class Parameter>
  struct Register : FixedBase {
    void accept(Parameter) override {}
  };
};

FixedFactory<void>::Register<int> matchingSignature;
