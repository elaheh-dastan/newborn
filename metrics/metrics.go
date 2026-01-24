// Package metrics provides basic evaluation metrics for classification and
// regression models.
package metrics

import "github.com/elahe-dastan/newborn/numeric"

// Accuracy returns the fraction of predicted labels that match the actual
// labels.
func Accuracy[L comparable](predicted []L, actual []L) float64 {
	if len(predicted) != len(actual) {
		panic("predicted and actual must have the same length")
	}

	if len(actual) == 0 {
		return 0
	}

	correct := 0
	for i := range actual {
		if predicted[i] == actual[i] {
			correct++
		}
	}

	return float64(correct) / float64(len(actual))
}

// MSE returns the mean squared error between predicted and actual values.
func MSE[F numeric.Float](predicted []F, actual []F) float64 {
	if len(predicted) != len(actual) {
		panic("predicted and actual must have the same length")
	}

	if len(actual) == 0 {
		return 0
	}

	sum := float64(0)
	for i := range actual {
		d := float64(predicted[i] - actual[i])
		sum += d * d
	}

	return sum / float64(len(actual))
}
