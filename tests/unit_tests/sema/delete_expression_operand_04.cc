// RUN: %cxx -verify -fsyntax-only %s

namespace std {
struct destroying_delete_t {
  explicit destroying_delete_t() = default;
};
inline constexpr destroying_delete_t destroying_delete{};
}  // namespace std

struct DeletedDestructor {
  ~DeletedDestructor() = delete;
};

struct DestroyingPrivate {
  void operator delete(DestroyingPrivate* p, std::destroying_delete_t);

 private:
  ~DestroyingPrivate();
};

struct DestroyingDeleted {
  void operator delete(DestroyingDeleted* p, std::destroying_delete_t);
  ~DestroyingDeleted() = delete;
};

void destroy(DeletedDestructor* a, DestroyingPrivate* b,
             DestroyingDeleted* c) {
  delete a;  // expected-error {{attempt to use a deleted destructor}}
  delete b;
  delete c;
}
