// RUN: %cxx -std=c++20 -verify -fsyntax-only %s

namespace lib {
template <class T, class U = int>
struct Template {
  ~Template();
  struct Nested {
    ~Nested();
  };
};
using Alias = Template<char>;
struct Class {
  ~Class();
  typedef Class Self;
  typedef int Integer;
};
typedef Class ClassAlias;
}  // namespace lib

typedef int Integer;
typedef int OtherInteger;
typedef long Long;

struct Base {
  ~Base();
};
struct Derived : Base {
  ~Derived();
};
struct Unrelated {
  ~Unrelated();
};
typedef Base BaseAlias;

void qualifiedByNamespace(lib::Class* object, int* integer) {
  object->~Class();
  object->~Self();
  object->lib::Class::~Class();
  object->lib::Class::~ClassAlias();
  object->lib::ClassAlias::~Class();
  object->lib::ClassAlias::~ClassAlias();
  integer->lib::Class::Integer::~Integer();
}

void templates(lib::Template<int>* object, lib::Alias& alias,
               lib::Template<int>::Nested* nested) {
  object->~Template();
  object->~Template<int>();
  object->lib::Template<int>::~Template();
  object->lib::Template<int>::~Template<int>();
  alias.lib::Alias::~Alias();
  alias.lib::Alias::~Template();
  alias.lib::Template<char>::~Alias();
  nested->~Nested();
  nested->lib::Template<int>::Nested::~Nested();
}

void bases(Derived* derived, BaseAlias* base) {
  derived->~Derived();
  derived->Base::~Base();
  derived->BaseAlias::~Base();
  derived->::Base::~Base();
  base->BaseAlias::~BaseAlias();
  base->~BaseAlias();
  derived->~Base();  // expected-error {{the type of object expression does not match the type being destroyed}}
  derived->Base::~Derived();  // expected-error {{the type of object expression does not match the type being destroyed}}
  derived->Derived::~Base();  // expected-error {{the type of object expression does not match the type being destroyed}}
  derived->Unrelated::~Unrelated();  // expected-error {{'Unrelated::~Unrelated' is not a member of a base class of 'Derived'}}
}

void scalars(int* integer, const int* constant, int** pointer) {
  typedef const int Constant;
  typedef int* Pointer;
  integer->~Integer();
  integer->Integer::~OtherInteger();
  integer->~Constant();
  constant->~Integer();
  pointer->~Pointer();
  integer->~Long();  // expected-error {{the type of object expression does not match the type being destroyed}}
  integer->Long::~Integer();  // expected-error {{the type of object expression does not match the type being destroyed}}
  integer->~Base();  // expected-error {{the type of object expression does not match the type being destroyed}}
  integer->~Integer(1);  // expected-error {{too many arguments to destructor, expected 0}}
}

void decltypes(Base& base) {
  base.~decltype(Base())();
  base.~decltype(base)();  // expected-error {{the type of object expression does not match the type being destroyed}}
}

void arguments(Base* base) { base->~Base(1); }  // expected-error {{too many arguments to destructor, expected 0}}

void foundByUnqualifiedLookup(lib::Class* object) {
  typedef lib::Class Local;
  object->Local::~Local();
  object->lib::Class::~Local();  // expected-warning {{'Local' is not found in the scope nominated by the nested-name-specifier}}
}

struct Incomplete;
void incomplete(Incomplete* object) { object->~Incomplete(); }  // expected-error {{incomplete type 'Incomplete' where a complete type is required}}

struct Deleted {
  ~Deleted() = delete;
};
void deleted(Deleted* object) { object->~Deleted(); }  // expected-error {{use of deleted function '~Deleted'}}

struct Left : Base {};
struct Right : Base {};
struct Join : Left, Right {};
void ambiguous(Join* object) { object->Base::~Base(); }  // expected-error {{'Base' is an ambiguous base class of 'Join'}}

struct Protected {
 protected:
  ~Protected();
};
struct Accessing : Protected {
  void members(Accessing* derived, Protected* base) {
    derived->Protected::~Protected();
    this->Protected::~Protected();
    Protected::~Protected();
    base->~Protected();  // expected-error {{'~Protected' is a protected member of 'Protected'}}
  }
};

template <class T>
struct Holder {
  ~Holder();
  void members(T* value) {
    value->~T();
    value->T::~T();
    this->~Holder();
    this->Holder::~Holder();
    this->~Holder<T>();
    this->Holder<T>::~Holder();
  }
};
template struct Holder<int>;
template struct Holder<lib::Class>;
template struct Holder<lib::Alias>;
template struct Holder<Holder<int>>;

template <class T, class U>
void destroyBase(T& object) {
  object.U::~U();
}
template void destroyBase<Derived, Base>(Derived&);
template void destroyBase<int, int>(int&);
