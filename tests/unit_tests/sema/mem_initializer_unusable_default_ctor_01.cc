// RUN: %cxx -verify -fsyntax-only %s

// clang-format off

struct Deleted {
  Deleted() = delete;
  Deleted(int);
};

struct Private {
  Private(int);
 private:
  Private();
  friend struct FriendOfPrivate;
};

struct Protected {
  Protected(int);
 protected:
  Protected();
};

struct Ambiguous {
  // expected-note@+4 {{candidate constructor 'void (int)'}}
  // expected-note@+3 {{candidate constructor 'void (int)'}}
  // expected-note@+3 {{candidate constructor 'void (long)'}}
  // expected-note@+2 {{candidate constructor 'void (long)'}}
  Ambiguous(int = 0); // expected-note {{candidate constructor 'void (int)'}}
  Ambiguous(long = 0); // expected-note {{candidate constructor 'void (long)'}}
};

struct DefaultArgument {
  DefaultArgument(int = 5);
};

struct Explicit {
  explicit Explicit();
};

struct BaseDeleted : Deleted {
  BaseDeleted() {} // expected-error {{use of deleted function 'Deleted'}}
  BaseDeleted(int x) : Deleted(x) {}
};

struct BasePrivate : Private {
  BasePrivate() {} // expected-error {{calling a private constructor of class 'Private'}}
};

struct BaseProtected : Protected {
  BaseProtected() {}
};

struct BaseAmbiguous : Ambiguous {
  BaseAmbiguous() {} // expected-error {{call to constructor of 'Ambiguous' is ambiguous}}
};

struct VirtualDeleted : virtual Deleted {
  VirtualDeleted() {} // expected-error {{use of deleted function 'Deleted'}}
  VirtualDeleted(int x) : Deleted(x) {}
};

struct IndirectVirtualDeleted : VirtualDeleted {
  IndirectVirtualDeleted() : VirtualDeleted(1) {} // expected-error {{use of deleted function 'Deleted'}}
  IndirectVirtualDeleted(int x) : Deleted(x), VirtualDeleted(x) {}
};

struct VirtualPrivate : virtual Private {
  VirtualPrivate() {} // expected-error {{calling a private constructor of class 'Private'}}
};

struct VirtualProtected : virtual Protected {};

struct IndirectVirtualProtected : VirtualProtected {
  IndirectVirtualProtected() {}
};

struct VirtualAmbiguous : virtual Ambiguous {
  VirtualAmbiguous() {} // expected-error {{call to constructor of 'Ambiguous' is ambiguous}}
};

struct AbstractVirtualPrivate : virtual Private {
  AbstractVirtualPrivate() {}
  virtual void f() = 0;
};

struct ConcreteVirtualPrivate : AbstractVirtualPrivate {
  ConcreteVirtualPrivate() : Private(1) {}
  void f() override {}
};

struct MemberDeleted {
  Deleted member;
  MemberDeleted() {} // expected-error {{use of deleted function 'Deleted'}}
};

struct MemberPrivate {
  Private member;
  MemberPrivate() {} // expected-error {{calling a private constructor of class 'Private'}}
};

struct MemberProtected {
  Protected member;
  MemberProtected() {} // expected-error {{calling a protected constructor of class 'Protected'}}
};

struct MemberAmbiguous {
  Ambiguous member;
  MemberAmbiguous() {} // expected-error {{call to constructor of 'Ambiguous' is ambiguous}}
};

struct ArrayMemberDeleted {
  Deleted members[2];
  ArrayMemberDeleted() {} // expected-error {{use of deleted function 'Deleted'}}
};

struct FriendOfPrivate {
  Private member;
  FriendOfPrivate() {}
};

struct UsableMembers {
  DefaultArgument member;
  DefaultArgument members[3];
  Explicit explicitMember;
  const DefaultArgument constMember;
  UsableMembers() {}
};

template <class T>
struct DerivesFrom : T {
  DerivesFrom() {} // expected-error {{use of deleted function 'Deleted'}}
};

template <class T>
struct Holds {
  T member;
  Holds() {} // expected-error {{use of deleted function 'Deleted'}}
};

DerivesFrom<Protected> derivesFromProtected;
DerivesFrom<Deleted> derivesFromDeleted; // expected-note {{in instantiation of member function 'DerivesFrom<Deleted>::DerivesFrom' requested here}}
Holds<DefaultArgument> holdsDefaultArgument;
Holds<Deleted> holdsDeleted; // expected-note {{in instantiation of member function 'Holds<Deleted>::Holds' requested here}}
