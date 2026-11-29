// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics
// [temp.point]/1, [temp.point]/7

struct StorageBase {
  int tag = 0;
};

struct LaterStorage;

template <typename Concrete, typename Storage>
struct Uniquer {
  template <typename T>
  static auto get_with_storage(StorageBase* base) -> T {
    auto* derived = static_cast<typename T::ImplType*>(base);
    return T{{}, derived->initialize()};
  }

  template <typename... Args>
  static auto get_checked(StorageBase* base, Args&&...) -> Concrete {
    return get_with_storage<Concrete>(base);
  }
};

struct Handle : Uniquer<Handle, LaterStorage> {
  using ImplType = LaterStorage;
  int value = 0;
};

struct Parser {
  template <typename T, typename... Args>
  auto get_checked(StorageBase* base, Args&&... args) {
    return T::get_checked(base, static_cast<Args&&>(args)...);
  }
};

auto parse_before_storage_definition(Parser& parser, StorageBase* base)
    -> Handle {
  return parser.get_checked<Handle>(base, 1);
}

template <typename T>
auto deduce_chain(Parser& parser, StorageBase* base) {
  return parser.get_checked<T>(base, 2);
}

auto parse_via_auto_chain(Parser& parser, StorageBase* base) -> Handle {
  return deduce_chain<Handle>(parser, base);
}

struct LaterStorage : StorageBase {
  auto initialize() const -> int { return tag + 42; }
};
