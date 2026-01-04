// Package numeric provides generic numeric constraints shared across the library.
package numeric

// Float is satisfied by any floating point type.
type Float interface {
	~float32 | ~float64
}
