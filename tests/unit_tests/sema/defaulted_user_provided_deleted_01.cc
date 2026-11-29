// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct NoDefault {
  NoDefault() = delete;
};

struct DefaultConstructor {
  NoDefault n;
  DefaultConstructor();
};
DefaultConstructor::DefaultConstructor() = default;  // expected-error {{a user-provided explicitly-defaulted function shall not be implicitly defined as deleted}}

struct NoCopy {
  NoCopy() = default;
  NoCopy(const NoCopy&) = delete;
};

struct CopyConstructor {
  NoCopy n;
  CopyConstructor(const CopyConstructor&);
};
CopyConstructor::CopyConstructor(const CopyConstructor&) = default;  // expected-error {{a user-provided explicitly-defaulted function shall not be implicitly defined as deleted}}

struct NoMove {
  NoMove() = default;
  NoMove(NoMove&&) = delete;
};

struct MoveConstructor {
  NoMove n;
  MoveConstructor(MoveConstructor&&);
};
MoveConstructor::MoveConstructor(MoveConstructor&&) = default;  // expected-error {{a user-provided explicitly-defaulted function shall not be implicitly defined as deleted}}

struct CopyAssignment {
  int& r;
  CopyAssignment& operator=(const CopyAssignment&);
};
CopyAssignment& CopyAssignment::operator=(const CopyAssignment&) = default;  // expected-error {{a user-provided explicitly-defaulted function shall not be implicitly defined as deleted}}

struct MoveAssignment {
  const int c = 0;
  MoveAssignment& operator=(MoveAssignment&&);
};
MoveAssignment& MoveAssignment::operator=(MoveAssignment&&) = default;  // expected-error {{a user-provided explicitly-defaulted function shall not be implicitly defined as deleted}}

union Union {
  int i;
  bool operator==(const Union&) const;
};
bool Union::operator==(const Union&) const = default;  // expected-error {{a user-provided explicitly-defaulted function shall not be implicitly defined as deleted}}

struct Usable {
  int i;
  Usable();
  Usable(const Usable&);
  Usable& operator=(const Usable&);
};
Usable::Usable() = default;
Usable::Usable(const Usable&) = default;
Usable& Usable::operator=(const Usable&) = default;

template <class T>
struct Templated {
  T t;
  Templated();
};

template <class T>
Templated<T>::Templated() = default;  // expected-error {{a user-provided explicitly-defaulted function shall not be implicitly defined as deleted}}

Templated<int> usableTemplated;
Templated<NoDefault> deletedTemplated;  // expected-note {{in instantiation of member function 'Templated<NoDefault>::Templated' requested here}}
