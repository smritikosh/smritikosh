(call function: (identifier) @name) @call

(call
  function: (attribute
    object: (identifier) @receiver
    attribute: (identifier) @name)) @call

(call
  function: (attribute
    object: [(call) (parenthesized_expression)] @result
    attribute: (identifier) @name)) @call

(assignment left: (identifier) @local) @binding
(assignment left: [(pattern_list) (tuple_pattern) (list_pattern)] @targets) @unpack
(parameters (identifier) @local @binding)
(default_parameter name: (identifier) @local) @binding
(typed_parameter (identifier) @local) @binding
(typed_default_parameter name: (identifier) @local) @binding
(for_statement left: (identifier) @item right: (_) @iterable body: (block) @loop)

((assignment
   left: (attribute
     object: (identifier) @_self
     attribute: (identifier) @field)) @binding
 (#eq? @_self "self"))

(call
  function: (attribute
    object: (attribute object: (identifier)) @result
    attribute: (identifier) @name)) @call

(import_statement name: (dotted_name) @module) @import

(import_statement
  name: (aliased_import
    name: (dotted_name) @module
    alias: (identifier) @alias)) @import

(import_from_statement
  module_name: (_) @module
  name: (dotted_name) @name) @import

(import_from_statement
  module_name: (_) @module
  name: (aliased_import
    name: (dotted_name) @name
    alias: (identifier) @alias)) @import
