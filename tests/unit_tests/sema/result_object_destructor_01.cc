// RUN: %cxx -std=c++20 -verify -fsyntax-only %s

class Private {
  ~Private();

 public:
  Private();
  Private(const Private&);
  friend Private befriended();
};

Private& lvalue();

Private returnsPrvalue() { return Private(); }  // expected-error {{calling a private destructor of class 'Private'}}
Private returnsLvalue() { return lvalue(); }  // expected-error {{calling a private destructor of class 'Private'}}
Private returnsList() { return {}; }  // expected-error {{calling a private destructor of class 'Private'}}
const Private returnsConst() { return lvalue(); }  // expected-error {{calling a private destructor of class 'Private'}}
Private& returnsReference() { return lvalue(); }
Private befriended() { return lvalue(); }
Private declared();

auto lambda1 = []() -> Private { return lvalue(); };  // expected-error {{calling a private destructor of class 'Private'}}
auto lambda2 = [] { return lvalue(); };  // expected-error {{calling a private destructor of class 'Private'}}

template <class T>
T returnsDependent(T& value) {
  return value;  // expected-error {{calling a private destructor of class 'Private'}}
}
template Private returnsDependent<Private>(Private&);  // expected-note {{in instantiation of function template specialization 'returnsDependent<Private>' requested here}}

void throwsPrvalue() { throw Private(); }  // expected-error {{calling a private destructor of class 'Private'}}
void throwsLvalue() { throw lvalue(); }  // expected-error {{calling a private destructor of class 'Private'}}
void throwsPointer() { throw &lvalue(); }

template <class T>
void throwsDependent(T& value) {
  throw value;  // expected-error {{calling a private destructor of class 'Private'}}
}
template void throwsDependent<Private>(Private&);  // expected-note {{in instantiation of function template specialization 'throwsDependent<Private>' requested here}}

struct Deleted {
  ~Deleted() = delete;
};

Deleted& deleted();

Deleted returnsDeleted() { return deleted(); }  // expected-error {{attempt to use a deleted destructor}}
Deleted returnsDeletedList() { return {}; }  // expected-error {{attempt to use a deleted destructor}}
void throwsDeleted() { throw deleted(); }  // expected-error {{attempt to use a deleted destructor}}

struct Base {
  Base();
  Base(const Base&);

 protected:
  ~Base();
};

struct Derived : Base {
  static Base returnsBase(Base& base) { return base; }  // expected-error {{calling a protected destructor of class 'Base'}}
  static void throwsBase(Base& base) { throw base; }  // expected-error {{calling a protected destructor of class 'Base'}}
};
