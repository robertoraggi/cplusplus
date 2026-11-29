// RUN: %cxx -verify -fsyntax-only %s
// [over.over]/1

void ovl(int);
void ovl(double);

template <typename T>
void tmpl(T);

struct Host {
  void mf(int);
  void mf(double);
};

void accept_ref_to_fn(void (&)(int));      // expected-note {{candidate function not viable: no known conversion from 'overloaded function ovl*' to 'void (&)(int)' for argument 1}}
                                           // expected-note@-1 {{candidate function not viable: no known conversion from 'void (*)(int)' to 'void (&)(int)' for argument 1}}
void accept_rref_to_fn(void (&&)(int));    // expected-note {{candidate function not viable: no known conversion from 'overloaded function ovl*' to 'void (&&)(int)' for argument 1}}
void accept_lref_to_fnptr(void (*&)(int)); // expected-note {{candidate function not viable: no known conversion from 'overloaded function ovl*' to 'void (*&)(int)' for argument 1}}
                                           // expected-note@-1 {{candidate function not viable: no known conversion from 'void (*)(int)' to 'void (*&)(int)' for argument 1}}
void accept_lref_to_mfnptr(void (Host::*&)(int)); // expected-note {{candidate function not viable: no known conversion from 'overloaded function Host::mf*' to 'void (Host::*&)(int)' for argument 1}}

void test_rejected() {
  accept_ref_to_fn(&ovl);        // expected-error {{no matching function for call to 'accept_ref_to_fn'}}
  accept_ref_to_fn(&tmpl<int>);  // expected-error {{no matching function for call to 'accept_ref_to_fn'}}
  accept_rref_to_fn(&ovl);       // expected-error {{no matching function for call to 'accept_rref_to_fn'}}
  accept_lref_to_fnptr(&ovl);    // expected-error {{no matching function for call to 'accept_lref_to_fnptr'}}
  accept_lref_to_fnptr(&tmpl<int>); // expected-error {{no matching function for call to 'accept_lref_to_fnptr'}}
  accept_lref_to_mfnptr(&Host::mf); // expected-error {{no matching function for call to 'accept_lref_to_mfnptr'}}
}
