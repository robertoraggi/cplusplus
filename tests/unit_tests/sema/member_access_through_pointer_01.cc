// RUN: %cxx -std=c++26 -fsyntax-only -verify %s

struct Base {
  int inherited;
};
struct Object : Base {
  int field;
  static int shared;
  int function();
  enum Kind { kFirst };
  template <class T>
  T convert();
};

int field(Object* object) { return object.field; }          // expected-error {{member reference type 'Object*' is a pointer; did you mean to use '->'?}}
int inherited(Object* object) { return object.inherited; }  // expected-error {{member reference type 'Object*' is a pointer; did you mean to use '->'?}}
int shared(Object* object) { return object.shared; }        // expected-error {{member reference type 'Object*' is a pointer; did you mean to use '->'?}}
int kind(Object* object) { return object.kFirst; }          // expected-error {{member reference type 'Object*' is a pointer; did you mean to use '->'?}}
int function(Object* object) { return object.function(); }  // expected-error {{member reference type 'Object*' is a pointer; did you mean to use '->'?}}

int arrow(Object* object) {
  return object->field + object->inherited + object->shared + object->kFirst +
         object->function() + object->convert<int>();
}

template <class T>
concept HasField = requires(T t) { t.field; };
static_assert(HasField<Object>);
static_assert(HasField<Object&>);
static_assert(!HasField<Object*>);
static_assert(!HasField<Object*&>);

struct Incomplete;
template <class T>
struct Holder {
  T value;
};
template <class T>
concept HasBegin = requires(T t) { t.begin(); };
static_assert(!HasBegin<Holder<Incomplete>*>);

template <class T>
auto select(T t, int) -> decltype(t.field);
template <class T>
char* select(T t, long);
static_assert(__is_same(decltype(select(static_cast<Object*>(nullptr), 0)), char*));
