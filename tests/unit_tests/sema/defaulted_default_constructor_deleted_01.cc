// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct NoDefault {
  NoDefault() = delete;
};

struct DeletedSubobject {
  NoDefault n;
  DeletedSubobject() = default;
};
static_assert(!__is_constructible(DeletedSubobject));

struct DeletedBase : NoDefault {
  DeletedBase() = default;
};
static_assert(!__is_constructible(DeletedBase));

struct ReferenceMember {
  int& r;
  ReferenceMember() = default;
};
static_assert(!__is_constructible(ReferenceMember));

struct ConstMember {
  const int c;
  ConstMember() = default;
};
static_assert(!__is_constructible(ConstMember));

struct NoDestructor {
  ~NoDestructor() = delete;
};

struct DeletedSubobjectDestructor {
  NoDestructor n;
  DeletedSubobjectDestructor() = default;
};
static_assert(!__is_constructible(DeletedSubobjectDestructor));

struct OnlyInt {
  OnlyInt(int) {}
};

int global;

struct InitializedMembers {
  int& r = global;
  const int c = 1;
  OnlyInt n{1};
  InitializedMembers() = default;
};
static_assert(__is_constructible(InitializedMembers));

template <class T>
struct Wrapper {
  T t;
  Wrapper() = default;
};
static_assert(!__is_constructible(Wrapper<NoDefault>));
static_assert(__is_constructible(Wrapper<int>));

void use() {
  DeletedSubobject d;  // expected-error {{call to implicitly-deleted default constructor of 'DeletedSubobject'}}
}
