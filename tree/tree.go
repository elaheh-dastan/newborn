// Package tree provides decision-tree based classifiers.
package tree

import "github.com/elaheh-dastan/newborn/numeric"

// DecisionTree is a CART-style binary decision tree classifier: each
// internal node splits on a single feature/threshold, chosen to minimize
// Gini impurity, down to maxDepth.
type DecisionTree[F numeric.Float, L comparable] struct {
	maxDepth int
	root     *node[F, L]
}

type node[F numeric.Float, L comparable] struct {
	isLeaf    bool
	label     L
	feature   int
	threshold F
	left      *node[F, L]
	right     *node[F, L]
}

// New returns an untrained DecisionTree that stops splitting at maxDepth.
func New[F numeric.Float, L comparable](maxDepth int) *DecisionTree[F, L] {
	return &DecisionTree[F, L]{maxDepth: maxDepth}
}

// gini returns the Gini impurity of a set of labels: 0 when all labels are
// the same, approaching 1 as they get more evenly spread across classes.
func gini[L comparable](labels []L) float64 {
	if len(labels) == 0 {
		return 0
	}

	counts := make(map[L]int)
	for _, l := range labels {
		counts[l]++
	}

	impurity := 1.0
	for _, c := range counts {
		p := float64(c) / float64(len(labels))
		impurity -= p * p
	}

	return impurity
}

func majorityLabel[L comparable](labels []L) L {
	counts := make(map[L]int)

	var best L
	bestCount := 0

	for _, l := range labels {
		counts[l]++
		if counts[l] > bestCount {
			bestCount = counts[l]
			best = l
		}
	}

	return best
}
