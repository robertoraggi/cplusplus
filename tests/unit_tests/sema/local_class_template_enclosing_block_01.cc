// RUN: %cxx -verify -fcheck %s
// expected-no-diagnostics

template <class T>
struct Traits {
  using value_type = T;
};

template <class T>
struct Traits<T*> {
  using value_type = T;
};

template <class T>
struct Hasher {
  constexpr auto operator()(T value) const -> int {
    return static_cast<int>(value) * 3;
  }
};

template <class Iter, class Hash>
struct Adapter {
  Hash hash;
  constexpr auto apply(Iter it) const -> int { return hash(it); }
};

template <class Iter>
constexpr auto compute(Iter it) -> int {
  using Value = typename Traits<Iter>::value_type;
  static constexpr int scale = sizeof(Value);
  enum Tag { kBonus = sizeof(Value) + 1 };
  struct Helper {
    static constexpr auto add(Value v) -> int {
      return static_cast<int>(v) + scale;
    }
  };
  {
    using InnerValue = Value;
    struct LocalHash {
      constexpr auto operator()(Iter i) const -> int {
        using ParamType = decltype(it);
        static_assert(sizeof(ParamType) == sizeof(Iter));
        return Hasher<InnerValue>{}(*i) + Helper::add(*i) + kBonus;
      }
    };
    Adapter<Iter, LocalHash> adapter{};
    return adapter.apply(it);
  }
}

template <class T>
struct Outer {
  static constexpr int offset = sizeof(T);

  static constexpr auto run(const T* ptr) -> int {
    using Value = typename Traits<const T*>::value_type;
    struct Local {
      constexpr auto operator()(const T* p) const -> int {
        return Hasher<Value>{}(*p) + offset;
      }
    };
    return Local{}(ptr);
  }
};

constexpr int kInt = 5;
constexpr short kShort = 4;

static_assert(compute(&kInt) == 5 * 3 + (5 + sizeof(int)) + (sizeof(int) + 1));
static_assert(compute(&kShort) ==
              4 * 3 + (4 + sizeof(short)) + (sizeof(short) + 1));
static_assert(Outer<int>::run(&kInt) == 5 * 3 + sizeof(int));
static_assert(Outer<short>::run(&kShort) == 4 * 3 + sizeof(short));
