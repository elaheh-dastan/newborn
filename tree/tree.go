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

type split[F numeric.Float] struct {
	feature   int
	threshold F
	gain      float64
}

// bestSplit searches, over every feature and every distinct value of that
// feature seen in the data, for the (feature, threshold <=) split that
// maximizes the reduction in Gini impurity. found is false if no split
// improves on the parent's impurity (e.g. all rows are identical).
func bestSplit[F numeric.Float, L comparable](features [][]F, labels []L) (split[F], bool) {
	parentImpurity := gini(labels)
	numFeatures := len(features[0])

	best := split[F]{}
	found := false

	for j := range numFeatures {
		thresholds := make(map[F]bool)
		for _, row := range features {
			thresholds[row[j]] = true
		}

		for threshold := range thresholds {
			var leftLabels, rightLabels []L
			for i, row := range features {
				if row[j] <= threshold {
					leftLabels = append(leftLabels, labels[i])
				} else {
					rightLabels = append(rightLabels, labels[i])
				}
			}

			if len(leftLabels) == 0 || len(rightLabels) == 0 {
				continue
			}

			weightedImpurity := (float64(len(leftLabels))*gini(leftLabels) +
				float64(len(rightLabels))*gini(rightLabels)) / float64(len(labels))
			gain := parentImpurity - weightedImpurity

			if gain > best.gain {
				best = split[F]{feature: j, threshold: threshold, gain: gain}
				found = true
			}
		}
	}

	return best, found
}

func build[F numeric.Float, L comparable](features [][]F, labels []L, depth int, maxDepth int) *node[F, L] {
	if depth >= maxDepth || gini(labels) == 0 {
		return &node[F, L]{isLeaf: true, label: majorityLabel(labels)}
	}

	s, found := bestSplit(features, labels)
	if !found {
		return &node[F, L]{isLeaf: true, label: majorityLabel(labels)}
	}

	var leftFeatures, rightFeatures [][]F
	var leftLabels, rightLabels []L
	for i, row := range features {
		if row[s.feature] <= s.threshold {
			leftFeatures = append(leftFeatures, row)
			leftLabels = append(leftLabels, labels[i])
		} else {
			rightFeatures = append(rightFeatures, row)
			rightLabels = append(rightLabels, labels[i])
		}
	}

	return &node[F, L]{
		feature:   s.feature,
		threshold: s.threshold,
		left:      build(leftFeatures, leftLabels, depth+1, maxDepth),
		right:     build(rightFeatures, rightLabels, depth+1, maxDepth),
	}
}

// Fit grows the tree from features/labels.
func (t *DecisionTree[F, L]) Fit(features [][]F, labels []L) {
	if len(features) != len(labels) {
		panic("features and labels must have the same length")
	}

	t.root = build(features, labels, 0, t.maxDepth)
}

// Predict returns the predicted label for a single row of features.
func (t *DecisionTree[F, L]) Predict(features []F) L {
	n := t.root
	for !n.isLeaf {
		if features[n.feature] <= n.threshold {
			n = n.left
		} else {
			n = n.right
		}
	}

	return n.label
}
