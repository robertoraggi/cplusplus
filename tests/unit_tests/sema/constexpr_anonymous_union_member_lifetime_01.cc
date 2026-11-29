// RUN: %cxx -verify -fcheck -std=c++26 %s

#include <memory>
#include <string>

struct Value {
  union {
    int integer;
    float real;
  };
  constexpr Value() {}
  constexpr ~Value() {}
};

consteval bool construct_inactive_member() {
  Value value;
  std::construct_at(&value.integer, 7);
  return value.integer == 7;
}
static_assert(construct_inactive_member());

consteval bool placement_new_inactive_member() {
  Value value;
  ::new (&value.real) float(2.5f);
  return value.real == 2.5f;
}
static_assert(placement_new_inactive_member());

consteval bool switch_active_member() {
  Value value;
  std::construct_at(&value.integer, 1);
  std::construct_at(&value.real, 2.0f);
  return value.real == 2.0f;
}
static_assert(switch_active_member());

consteval bool construct_member_of_array_element() {
  Value values[2];
  std::construct_at(&values[1].integer, 6);
  return values[1].integer == 6;
}
static_assert(construct_member_of_array_element());

struct Link {
  Link* next;
  constexpr Link(Link* next) : next(next) {}
};

struct Node : Link {
  union {
    std::string text;
  };
  constexpr Node(Link* next) : Link(next) {}
  constexpr ~Node() {}
};

consteval bool construct_node_value() {
  std::allocator<Node> allocator;
  Node* node = allocator.allocate(1);
  std::construct_at(node, nullptr);
  std::construct_at(&node->text, 40, 'x');
  bool constructed = node->text.size() == 40 && !node->next;
  std::destroy_at(&node->text);
  std::destroy_at(node);
  allocator.deallocate(node, 1);
  return constructed;
}
static_assert(construct_node_value());

struct Nested {
  struct {
    union {
      int integer;
      float real;
    };
    int tag;
  };
  constexpr Nested() : tag(4) {}
};

consteval bool construct_nested_member() {
  Nested nested;
  std::construct_at(&nested.real, 1.5f);
  return nested.real == 1.5f && nested.tag == 4;
}
static_assert(construct_nested_member());

consteval bool read_other_member() {
  Value value;
  std::construct_at(&value.integer, 1);
  return value.real == 0;
}
static_assert(read_other_member()); // expected-error {{static assertion expression is not an integral constant expression}}

consteval bool assign_through_pointer_to_inactive_member() {
  Value value;
  int* integer = &value.integer;
  *integer = 7;
  return value.integer == 7;
}
static_assert(assign_through_pointer_to_inactive_member()); // expected-error {{static assertion expression is not an integral constant expression}}
