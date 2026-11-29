// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

#include <compare>

struct RvalueParameter {
  int v;
  bool operator==(RvalueParameter&&) const = default;  // expected-error {{a defaulted comparison operator function for class 'RvalueParameter' shall have two parameters of type 'const RvalueParameter&' or two parameters of type 'RvalueParameter'}}
};

struct NonConst {
  int v;
  bool operator==(const NonConst&) = default;  // expected-error {{a defaulted comparison operator function for class 'NonConst' shall have two parameters of type 'const NonConst&' or two parameters of type 'NonConst'}}
};

struct ByValueMember {
  int v;
  bool operator==(ByValueMember) const = default;  // expected-error {{a defaulted comparison operator function for class 'ByValueMember' shall have two parameters of type 'const ByValueMember&' or two parameters of type 'ByValueMember'}}
};

struct RvalueQualified {
  int v;
  bool operator==(const RvalueQualified&) const&& = default;  // expected-error {{a defaulted comparison operator function for class 'RvalueQualified' shall have two parameters of type 'const RvalueQualified&' or two parameters of type 'RvalueQualified'}}
};

struct Volatile {
  int v;
  bool operator==(const Volatile&) const volatile = default;  // expected-error {{a defaulted comparison operator function for class 'Volatile' shall have two parameters of type 'const Volatile&' or two parameters of type 'Volatile'}}
};

struct ExplicitObjectMixed {
  int v;
  bool operator==(this const ExplicitObjectMixed&, ExplicitObjectMixed) = default;  // expected-error {{a defaulted comparison operator function for class 'ExplicitObjectMixed' shall have two parameters of type 'const ExplicitObjectMixed&' or two parameters of type 'ExplicitObjectMixed'}}
};

struct FriendMixed {
  int v;
  friend bool operator==(FriendMixed, const FriendMixed&) = default;  // expected-error {{a defaulted comparison operator function for class 'FriendMixed' shall have two parameters of type 'const FriendMixed&' or two parameters of type 'FriendMixed'}}
};

struct Other {};

struct FriendOfOther {
  int v;
  friend bool operator==(const Other&, const Other&) = default;  // expected-error {{a defaulted comparison operator function for class 'FriendOfOther' shall have two parameters of type 'const FriendOfOther&' or two parameters of type 'FriendOfOther'}}
};

struct NotAFriend {
  int v;
};

bool operator==(const NotAFriend&, const NotAFriend&) = default;  // expected-error {{a defaulted comparison operator function shall be a non-static member or friend of some class}}

struct Template {
  int v;
  template <class T>
  bool operator==(const T&) const = default;  // expected-error {{a defaulted comparison operator function shall be a non-template function}}
};

struct EqualityReturn {
  int v;
  int operator==(const EqualityReturn&) const = default;  // expected-error {{a defaulted equality operator function shall have a declared return type 'bool'}}
};

struct EqualityAuto {
  int v;
  auto operator==(const EqualityAuto&) const = default;  // expected-error {{a defaulted equality operator function shall have a declared return type 'bool'}}
};

struct SecondaryReturn {
  int v;
  auto operator<=>(const SecondaryReturn&) const = default;
  int operator<(const SecondaryReturn&) const = default;  // expected-error {{a defaulted secondary comparison operator function shall have a declared return type 'bool'}}
};

struct ThreeWayReference {
  int v;
  auto& operator<=>(const ThreeWayReference&) const = default;  // expected-error {{the declared return type of a defaulted three-way comparison operator function shall be 'auto' or shall not contain a placeholder type}}
};

struct ThreeWayDecltypeAuto {
  int v;
  decltype(auto) operator<=>(const ThreeWayDecltypeAuto&) const = default;  // expected-error {{the declared return type of a defaulted three-way comparison operator function shall be 'auto' or shall not contain a placeholder type}}
};

struct DefaultArgument {
  int v;
  friend bool operator==(const DefaultArgument&, const DefaultArgument& = DefaultArgument{}) = default;  // expected-error {{an explicitly-defaulted function shall not have default arguments}}
};

struct DefaultedConstructorDefaultArgument {
  DefaultedConstructorDefaultArgument(int = 0) = default;  // expected-error {{an explicitly-defaulted function shall not have default arguments}}
};

struct DeletedAfterFirstDeclaration {
  int& r;
  bool operator==(const DeletedAfterFirstDeclaration&) const;
};

bool DeletedAfterFirstDeclaration::operator==(const DeletedAfterFirstDeclaration&) const = default;  // expected-error {{a user-provided explicitly-defaulted function shall not be implicitly defined as deleted}}

template <class T>
struct InstantiatedReturn {
  T v;
  T operator==(const InstantiatedReturn&) const = default;  // expected-error {{a defaulted equality operator function shall have a declared return type 'bool'}}
};

InstantiatedReturn<bool> fine;
// expected-note@+1 {{in instantiation of template class 'InstantiatedReturn<int>' requested here}}
InstantiatedReturn<int> invalid;

struct Valid {
  int v;
  bool operator==(const Valid&) const& = default;
  friend bool operator==(Valid, Valid) = default;
  auto operator<=>(const Valid&) const = default;
  bool operator<(const Valid&) const = default;
};

struct ValidExplicitObject {
  int v;
  bool operator==(this ValidExplicitObject, ValidExplicitObject) = default;
};

struct DeletedThreeWay {
  int v;
  int operator<=>(const DeletedThreeWay&) const = default;
};
