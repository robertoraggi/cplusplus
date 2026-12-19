// RUN: %cxx -verify -fsyntax-only -std=c++20 %s

struct Incomplete;

template <class T>
struct Pointer {
  T* object;
  Pointer(T* object) : object(object) { object->retain(); }
  ~Pointer() { object->release(); }
};

template <class T>
int get(T* object) {
  return object->get();
}

template <class T>
struct Holder {
  static int value;
};

template <class T>
int Holder<T>::value = T::value;

template <class T>
constexpr int seven() {
  return 7;
}

template <class T>
constexpr int wrong() {
  return T::value;  // expected-error {{type 'int' cannot be used prior to '::' because it has no members}}
}

void byValue(Pointer<Incomplete> = nullptr);
void byReference(const Pointer<Incomplete>& = nullptr);
void call(int = get((Incomplete*)nullptr));
void discarded(int = (get((Incomplete*)nullptr), 1));
void variable(int = Holder<Incomplete>::value);
void unevaluated(int = sizeof(get((Incomplete*)nullptr)));
void notNarrowing(char = {seven<Incomplete>()});
void narrowing(char = {wrong<int>()});  // expected-error {{narrowing conversion from 'int' to 'char' in braced-init-list}}

struct Members {
  Pointer<Incomplete> object = nullptr;
  int number = get((Incomplete*)nullptr);
  int other = Holder<Incomplete>::value;
  Members(int);
  Members(char, Pointer<Incomplete> = nullptr);
};

struct Defaulted {
  int number = get((Incomplete*)nullptr);
  Defaulted() = default;
};

struct Overridden {
  int number = get((Incomplete*)nullptr);
  Overridden() : number(1) {}
};

struct Aggregate {
  int number = get((Incomplete*)nullptr);
};

Aggregate aggregate{1};

void use() {
  discarded(1);
  call(2);
  unevaluated();
  notNarrowing();
}

struct Complete {
  static constexpr int value = 3;
  void retain();
  void release();
  int get();
};

void completedLater(Pointer<Complete> = nullptr,
                    int = get((Complete*)nullptr),
                    int = Holder<Complete>::value);

void useCompleted() { completedLater(); }
