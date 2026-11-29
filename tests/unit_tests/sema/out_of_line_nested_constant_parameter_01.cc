// RUN: %cxx -std=c++20 -verify -fsyntax-only %s
// expected-no-diagnostics

template <class P>
struct Simulation {
  enum class Direction { forward = 1, reverse = 2 };
  using Forwarding = Direction;

  template <Forwarding Order>
  constexpr auto add(int level) -> bool;

  template <Direction... Orders>
  static constexpr int sum();

  struct State {
    Direction current;

    constexpr Direction direction() const { return current; }
  };

  template <Direction State::* Member>
  static constexpr int read(State state);

  template <Direction (State::*Member)() const>
  static constexpr int read(State state);

  template <template <Direction> class Carrier>
  static constexpr int load();

  constexpr bool run() { return add<Direction::forward>(0); }
};

template <class T>
template <typename Simulation<T>::Direction Order>
constexpr auto Simulation<T>::add(int level) -> bool {
  return Order == Direction::forward && level == 0;
}

template <class T>
template <Simulation<T>::Direction... Orders>
constexpr int Simulation<T>::sum() {
  return (int(Orders) + ... + 0);
}

template <class T>
template <typename Simulation<T>::Direction Simulation<T>::State::* Member>
constexpr int Simulation<T>::read(State state) {
  return int(state.*Member);
}

template <class T>
template <typename Simulation<T>::Direction (Simulation<T>::State::*Member)()
              const>
constexpr int Simulation<T>::read(State state) {
  return int((state.*Member)());
}

template <class T>
template <template <typename Simulation<T>::Direction> class Carrier>
constexpr int Simulation<T>::load() {
  return Carrier<Direction::reverse>::value;
}

struct Model {};
template struct Simulation<Model>;
static_assert(Simulation<Model>{}.run());
using Direction = Simulation<Model>::Direction;
static_assert(Simulation<Model>::sum<Direction::forward, Direction::reverse>() ==
              3);
using State = Simulation<Model>::State;
static_assert(Simulation<Model>::read<&State::current>({Direction::forward}) == 1);
static_assert(Simulation<Model>::read<&State::direction>({Direction::reverse}) ==
              2);

template <Direction Value>
struct Carrier {
  static constexpr int value = int(Value);
};

static_assert(Simulation<Model>::load<Carrier>() == 2);

template <class T>
struct Address {
  static T object;

  template <T* Pointer>
  static constexpr int kind() { return 1; }

  template <T& Reference>
  static constexpr int kind() { return 2; }
};

template <class T>
T Address<T>::object;

static_assert(Address<int>::kind<&Address<int>::object>() == 1);
static_assert(Address<int>::kind<Address<int>::object>() == 2);
