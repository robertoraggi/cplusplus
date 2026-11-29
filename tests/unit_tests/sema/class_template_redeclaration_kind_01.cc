// RUN: %cxx -verify -fsyntax-only %s

namespace non_template_then_template {
// expected-note@+1 {{previous declaration is here}}
class X;
// expected-error@+2 {{non-template class 'X' redeclared as a class template}}
template <class T>
class X;
}  // namespace non_template_then_template

namespace template_then_non_template {
// expected-note@+2 {{previous declaration is here}}
template <class T>
class X;
// expected-error@+1 {{class template 'X' redeclared as a non-template class}}
class X;
}  // namespace template_then_non_template

namespace non_template_then_template_definition {
// expected-note@+1 {{previous declaration is here}}
class X;
// expected-error@+2 {{non-template class 'X' redeclared as a class template}}
template <class T>
class X {};
}  // namespace non_template_then_template_definition

namespace template_then_non_template_definition {
// expected-note@+2 {{previous declaration is here}}
template <class T>
class X;
// expected-error@+1 {{class template 'X' redeclared as a non-template class}}
class X {};
}  // namespace template_then_non_template_definition

namespace member_class_and_member_template {
struct O {
  // expected-note@+1 {{previous declaration is here}}
  class X;
  // expected-error@+2 {{non-template class 'X' redeclared as a class template}}
  template <class T>
  class X;
};
}  // namespace member_class_and_member_template

namespace member_template_defined_as_class {
struct O {
  // expected-note@+2 {{previous declaration is here}}
  template <class T>
  class X;
};
// expected-error@+1 {{class template 'X' redeclared as a non-template class}}
class O::X {};
}  // namespace member_template_defined_as_class

namespace friend_class_names_class_template {
// expected-note@+2 {{previous declaration is here}}
template <class T>
class X;
class Y {
  // expected-error@+1 {{class template 'X' redeclared as a non-template class}}
  friend class X;
};
}  // namespace friend_class_names_class_template

namespace friend_template_names_class {
// expected-note@+1 {{previous declaration is here}}
class X;
class Y {
  // expected-error@+2 {{non-template class 'X' redeclared as a class template}}
  template <class T>
  friend class X;
};
}  // namespace friend_template_names_class

namespace friend_template_then_class {
struct S {
  // expected-note@+2 {{previous declaration is here}}
  template <class U>
  friend class Z;
};
// expected-error@+1 {{class template 'Z' redeclared as a non-template class}}
class Z;
}  // namespace friend_template_then_class

namespace friend_class_then_template {
struct S {
  // expected-note@+1 {{previous declaration is here}}
  friend class Z;
};
// expected-error@+2 {{non-template class 'Z' redeclared as a class template}}
template <class U>
class Z;
}  // namespace friend_class_then_template

namespace class_then_dependent_friend_template {
// expected-note@+1 {{previous declaration is here}}
class Z;
template <class T>
struct S {
  // expected-error@+2 {{non-template class 'Z' redeclared as a class template}}
  template <class U>
  friend class Z;
};
S<int> s;
}  // namespace class_then_dependent_friend_template

namespace dependent_friend_template_then_class {
template <class T>
struct S {
  // expected-error@+2 {{non-template class 'Z' redeclared as a class template}}
  template <class U>
  friend class Z;
};
// expected-note@+1 {{previous declaration is here}}
class Z;
// expected-note@+1 {{in instantiation of template class 'S<int>' requested here}}
S<int> s;
}  // namespace dependent_friend_template_then_class

namespace uninstantiated_friend_template_then_class {
template <class T>
struct S {
  template <class U>
  friend class Z;
};
class Z;
}  // namespace uninstantiated_friend_template_then_class

namespace explicit_specialization_member_class {
template <class T>
struct Q;
template <>
struct Q<int> {
  // expected-note@+1 {{previous declaration is here}}
  struct In;
};
// expected-error@+2 {{non-template class 'In' redeclared as a class template}}
template <class U>
struct Q<int>::In {};
}  // namespace explicit_specialization_member_class

namespace explicit_specialization_member_template {
template <class T>
struct Q;
template <>
struct Q<int> {
  // expected-note@+2 {{previous declaration is here}}
  template <class U>
  struct M;
};
// expected-error@+1 {{class template 'M' redeclared as a non-template class}}
struct Q<int>::M {};
}  // namespace explicit_specialization_member_template

namespace friend_template_of_class_template {
template <class T>
class X;
class Y {
  static int s;
  template <class T>
  friend class X;
};
int Y::s = 1;
template <class T>
class X {
 public:
  static int get() { return Y::s; }
};
int use() { return X<int>::get(); }
}  // namespace friend_template_of_class_template

namespace friend_member_class_template {
struct Outer {
  template <class U>
  struct Inner {
    static int get();
  };
};
class Y {
  static int s;
  template <class U>
  friend struct Outer::Inner;
};
int Y::s = 1;
template <class U>
int Outer::Inner<U>::get() {
  return Y::s;
}
int use() { return Outer::Inner<int>::get(); }
}  // namespace friend_member_class_template

namespace injected_class_name_friend {
template <class T>
class It {
  friend class It;
};
It<int> it;
}  // namespace injected_class_name_friend

namespace explicit_specialization_members {
template <class T>
struct O {
  template <class U>
  struct I;
  struct N;
};
template <>
template <class U>
struct O<int>::I {
  int a;
};
template <>
template <>
struct O<char>::I<char> {
  int b;
};
template <>
struct O<short>::N {
  int c;
};
template <class T>
template <class U>
struct O<T>::I {
  int d;
};
template <class T>
struct O<T>::N {
  int e;
};
static_assert(O<int>::I<char>{1}.a == 1);
static_assert(O<char>::I<char>{2}.b == 2);
static_assert(O<short>::N{3}.c == 3);
static_assert(O<long>::I<int>{4}.d == 4);
static_assert(O<long>::N{5}.e == 5);
}  // namespace explicit_specialization_members

namespace explicit_specialization_redeclared_member {
template <class T>
struct Q {
  struct In;
};
template <>
struct Q<char>::In;
template <>
struct Q<char>::In {
  int v;
};
struct Q<char>::In* p;
template <class T>
struct Q<T>::In {
  int w;
};
static_assert(Q<char>::In{1}.v == 1);
static_assert(Q<int>::In{2}.w == 2);
}  // namespace explicit_specialization_redeclared_member

namespace member_conflicts_of_class_template {
template <class T>
struct S {
  // expected-note@+1 {{previous declaration is here}}
  class X;
  // expected-error@+2 {{non-template class 'X' redeclared as a class template}}
  template <class U>
  class X;
  // expected-note@+2 {{previous declaration is here}}
  template <class U>
  class Y;
  // expected-error@+1 {{class template 'Y' redeclared as a non-template class}}
  class Y {};
};
S<int> i;
S<char> c;
}  // namespace member_conflicts_of_class_template

namespace friend_conflict_of_class_template {
// expected-note@+1 {{previous declaration is here}}
class Z;
template <class T>
struct S {
  // expected-error@+2 {{non-template class 'Z' redeclared as a class template}}
  template <class U>
  friend class Z;
};
S<int> i;
S<char> c;
}  // namespace friend_conflict_of_class_template
