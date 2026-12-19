// RUN: %cxx -verify -fsyntax-only -std=c++23 %s
// expected-no-diagnostics

struct Pure {
  virtual void function(int) = 0;
};

struct Deduced : Pure {
  template <class T>
  void function(T) {}
};

struct Explicit : Pure {
  template <class T>
  void function(int) {}
};

template <class U>
struct Enclosing : Pure {
  template <class T>
  void function(U) {}
};

void call(Deduced& deduced, Explicit& nonDeduced, Enclosing<int>& enclosing) {
  deduced.function(1);
  deduced.function<int>(1);
  nonDeduced.function<char>(1);
  enclosing.function<char>(1);
}

static_assert(__is_abstract(Deduced));
static_assert(__is_abstract(Explicit));
static_assert(__is_abstract(Enclosing<int>));

struct Final {
  virtual void function(int) final {}
  virtual int result(int) { return 0; }
  virtual void statically(int) {}
};

struct Derived : Final {
  template <class T>
  void function(T) {}
  template <class T>
  void result(T) {}
  template <class T>
  static int statically(T) {
    return 1;
  }
};

template void Derived::function<int>(int);

template <>
void Derived::function<int*>(int*) {}

void call(Derived& derived) {
  derived.function(1);
  derived.function<int>(1);
  derived.result(1);
  derived.statically(1);
  Derived::statically<int>(1);
}

template <class U>
struct OutOfClass : Final {
  template <class T>
  void function(T);
};

template <class U>
template <class T>
void OutOfClass<U>::function(T) {}

template <>
template <>
void OutOfClass<char>::function<int>(int) {}

template <>
template <class T>
void OutOfClass<long>::function(T) {}

void call(OutOfClass<int>& primary, OutOfClass<char>& specialization,
          OutOfClass<long>& memberTemplate) {
  primary.function(1);
  specialization.function(1);
  memberTemplate.function(1);
}

struct Immediate {
  virtual consteval int value(int) const { return 1; }
};

struct Constant : Immediate {
  template <class T>
  consteval int value(int) const {
    return 2;
  }
};

constexpr Constant constant;

static_assert(constant.value<char>(1) == 2);
static_assert(static_cast<const Immediate&>(constant).value(1) == 1);

template <class T>
int local() {
  struct Local : Pure {
    void function(int) override {}
  };
  static_assert(!__is_abstract(Local));
  Local object;
  Pure& base = object;
  base.function(1);
  return 0;
}

int instantiated = local<int>();
