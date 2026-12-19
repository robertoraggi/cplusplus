// RUN: %cxx -std=c++20 -verify -fsyntax-only %s

// expected-note@5 {{candidate constructor not viable: no known conversion from 'double' to 'const FromPointer&' for argument 1}}
// expected-note@4 {{candidate constructor not viable: no known conversion from 'double' to 'FromPointer&&' for argument 1}}
// expected-note@3 {{candidate constructor not viable: no known conversion from 'Source' to 'const FromPointer&' for argument 1}}
// expected-note@2 {{candidate constructor not viable: no known conversion from 'Source' to 'FromPointer&&' for argument 1}}
// expected-note@1 {{candidate constructor not viable: no known conversion from 'double' to 'const FromPointer&' for argument 1}}
struct FromPointer {  // expected-note {{candidate constructor not viable: no known conversion from 'double' to 'FromPointer&&' for argument 1}}
  // expected-note@2 {{candidate constructor not viable: no known conversion from 'double' to 'int*' for argument 1}}
  // expected-note@1 {{candidate constructor not viable: no known conversion from 'Source' to 'int*' for argument 1}}
  FromPointer(int*);  // expected-note {{candidate constructor not viable: no known conversion from 'double' to 'int*' for argument 1}}
};
// expected-note@3 {{candidate constructor not viable: no known conversion from 'int' to 'const ExplicitOnly&' for argument 1}}
// expected-note@2 {{candidate constructor not viable: no known conversion from 'int' to 'ExplicitOnly&&' for argument 1}}
// expected-note@1 {{candidate constructor not viable: no known conversion from 'int' to 'const ExplicitOnly&' for argument 1}}
struct ExplicitOnly {  // expected-note {{candidate constructor not viable: no known conversion from 'int' to 'ExplicitOnly&&' for argument 1}}
  explicit ExplicitOnly(int);
};
struct Ambiguous {
  Ambiguous(long);
  Ambiguous(char);
};
struct DeletedConversion {
  DeletedConversion(int) = delete;
};
class PrivateConversion {
  PrivateConversion(int);
};
struct Source {
  operator int() const;
};

int* pointer;

FromPointer array1[1] = {1.5};  // expected-error {{no viable conversion from 'double' to 'FromPointer'}}
FromPointer array2[1] = {Source{}};  // expected-error {{no viable conversion from 'Source' to 'FromPointer'}}
FromPointer array3[2] = {pointer, nullptr};
ExplicitOnly array4[1] = {1};  // expected-error {{no viable conversion from 'int' to 'ExplicitOnly'}}
Ambiguous array5[1] = {1};  // expected-error {{conversion from 'int' to 'Ambiguous' is ambiguous}}
DeletedConversion array6[1] = {1};  // expected-error {{use of deleted function 'DeletedConversion'}}
PrivateConversion array7[1] = {1};  // expected-error {{calling a private constructor of class 'PrivateConversion'}}

struct Members {
  FromPointer first;
  ExplicitOnly second;
};

Members members1 = {pointer, ExplicitOnly(1)};
Members members2 = {1.5, ExplicitOnly(1)};  // expected-error {{no viable conversion from 'double' to 'FromPointer'}}
Members members3 = {pointer, 2};  // expected-error {{no viable conversion from 'int' to 'ExplicitOnly'}}
