// RUN: %cxx -verify -fsyntax-only %s

struct S {
  int m;
};

using Int = int;
using IntRef = int&;
using Function = int();
using Array = int[2];
using Unbounded = int[];

extern int value;

// expected-error@+1 {{pointer to reference type 'int&' is not allowed}}
extern int&* pointer_to_reference;
// expected-error@+1 {{pointer to reference type 'int&' is not allowed}}
extern IntRef* pointer_to_alias_reference;
// expected-error@+1 {{reference to reference type 'int&' is not allowed}}
int& (&reference_to_reference) = value;
IntRef& collapsed_reference = value;
// expected-error@+1 {{reference to void type is not allowed}}
using ReferenceToVoid = void&;

// expected-error@+1 {{array element type 'int&' is a reference type}}
using ArrayOfReferences = int& [2];
// expected-error@+1 {{array element type 'int ()' is a function type}}
using ArrayOfFunctions = Function[2];
// expected-error@+1 {{array element type 'int []' is an array of unknown bound}}
using ArrayOfUnknownBound = Unbounded[2];
// expected-error@+1 {{array element type 'void' is void}}
using ArrayOfVoid = void[2];
using ArrayOfArrays = Array[2];

// expected-error@+1 {{function returning array type 'int [2]' is not allowed}}
Array returns_array();
// expected-error@+1 {{function returning function type 'int ()' is not allowed}}
Function returns_function();
// expected-error@+1 {{function returning array type 'int [3]' is not allowed}}
auto trailing_array() -> int[3];
// expected-error@+1 {{function returning array type 'int [3]' is not allowed}}
int (*pointer_to_function_returning_array)()[3];
int (*returns_pointer_to_array())[3];

// expected-error@+1 {{pointer to member of reference type 'int&' is not allowed}}
int& S::*member_pointer_to_reference;
// expected-error@+1 {{pointer to member of void type is not allowed}}
void S::*member_pointer_to_void;
Int S::*member_pointer = &S::m;
