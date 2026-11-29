// RUN: %cxx --target=arm64-apple-macosx -std=c23 -verify -fsyntax-only %s

unsigned long strlen(const char*);
unsigned char bytes[8];
signed char signed_bytes[8];

unsigned long length(void) {
  return strlen(bytes);  // expected-warning {{converting 'unsigned char*' to 'const char*' changes the signedness of the pointed-to type}}
}

unsigned long signed_length(void) {
  return strlen(signed_bytes);  // expected-warning {{converting 'signed char*' to 'const char*' changes the signedness of the pointed-to type}}
}

char* to_plain(unsigned char* p) {
  return p;  // expected-warning {{converting 'unsigned char*' to 'char*' changes the signedness of the pointed-to type}}
}

int* to_signed(unsigned* p) {
  return p;  // expected-warning {{converting 'unsigned int*' to 'int*' changes the signedness of the pointed-to type}}
}

const void* to_void(unsigned char* p) { return p; }
char* explicit_cast(unsigned char* p) { return (char*)p; }

long* to_long(int* p) {
  return p;  // expected-error {{cannot initialize return value of type 'long*' with an expression of type 'int*'}}
}
