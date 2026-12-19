// RUN: %cxx -std=c++20 -verify -fsyntax-only %s

struct Deleted {
  ~Deleted() = delete;
};

struct Private {
 private:
  ~Private();
};

struct Protected {
 protected:
  ~Protected();
};

struct NonTrivial {
  NonTrivial();
  ~NonTrivial();
};

struct Member {
  Deleted d;
  Member() {}  // expected-error {{attempt to use a deleted destructor}}
};

struct WrittenMember {
  Deleted d;
  WrittenMember(int) : d() {}  // expected-error {{attempt to use a deleted destructor}}
};

struct ArrayMember {
  Deleted a[2];
  ArrayMember() {}  // expected-error {{attempt to use a deleted destructor}}
};

struct PrivateBase : Private {
  PrivateBase() {}  // expected-error {{calling a private destructor of class 'Private'}}
};

struct ProtectedBase : Protected {
  ProtectedBase() {}
};

struct VirtualBase : virtual Private {
  VirtualBase() {}  // expected-error {{calling a private destructor of class 'Private'}}
};

struct AbstractVirtualBase : virtual Private {
  virtual void f() = 0;
  AbstractVirtualBase() {}
};

struct Delegating {
  ~Delegating() = delete;
  Delegating(int) {}
  Delegating() : Delegating(1) {}  // expected-error {{attempt to use a deleted destructor}}
};

struct AnonymousUnion {
  union {
    Deleted d;
  };
  AnonymousUnion() {}
  ~AnonymousUnion() {}
};

union Variant {
  Deleted d;
  NonTrivial n;
  Variant() {}
  ~Variant() {}
};

struct InitializedAnonymousUnionMember {
  union {
    Deleted d;
    int i;
  };
  InitializedAnonymousUnionMember() : d() {}  // expected-error {{attempt to use a deleted destructor}}
};

union InitializedVariant {
  Deleted d;
  int i;
  InitializedVariant() : d() {}  // expected-error {{attempt to use a deleted destructor}}
};

union DefaultInitializedVariant {
  Deleted d = Deleted();  // expected-error {{attempt to use a deleted destructor}}
  int i;
  DefaultInitializedVariant() {}
  ~DefaultInitializedVariant() {}
};

union OtherVariantInitialized {
  Deleted d;
  int i;
  OtherVariantInitialized() : i(0) {}
};

struct Reference {
  Deleted& r;
  Reference(Deleted& d) : r(d) {}
};

struct Friend;

struct FriendOnly {
  friend struct Friend;

 private:
  ~FriendOnly();
};

struct Friend {
  FriendOnly f;
  Friend() {}
};

template <class T>
struct Holder {
  T t;
  Holder() {}  // expected-error {{attempt to use a deleted destructor}}
};

Holder<int> fine;
Holder<Deleted>* held = new Holder<Deleted>;  // expected-note {{in instantiation of member function 'Holder<Deleted>::Holder' requested here}}
