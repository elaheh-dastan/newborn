// Package metrics provides basic evaluation metrics for classification and
// regression models.
package metrics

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
