// Package bayes provides Naive Bayes classifiers.
package bayes

import "github.com/elahe-dastan/newborn/numeric"

type classStats struct {
	prior    float64
	mean     []float64
	variance []float64
}

// GaussianNB is a Gaussian Naive Bayes classifier: it assumes each feature,
// within a class, is normally distributed and independent of the others.
type GaussianNB[F numeric.Float, L comparable] struct {
	classes map[L]*classStats
}

// New returns an untrained GaussianNB classifier.
func New[F numeric.Float, L comparable]() *GaussianNB[F, L] {
	return &GaussianNB[F, L]{}
}

// Fit estimates, for every class present in labels, the prior probability
// and the per-feature mean/variance.
func (nb *GaussianNB[F, L]) Fit(features [][]F, labels []L) {
	if len(features) != len(labels) {
		panic("features and labels must have the same length")
	}

	numFeatures := len(features[0])

	byClass := make(map[L][][]F)
	for i, row := range features {
		byClass[labels[i]] = append(byClass[labels[i]], row)
	}

	nb.classes = make(map[L]*classStats, len(byClass))

	for label, rows := range byClass {
		mean := make([]float64, numFeatures)
		for _, row := range rows {
			for j, v := range row {
				mean[j] += float64(v)
			}
		}
		for j := range mean {
			mean[j] /= float64(len(rows))
		}

		variance := make([]float64, numFeatures)
		for _, row := range rows {
			for j, v := range row {
				d := float64(v) - mean[j]
				variance[j] += d * d
			}
		}
		for j := range variance {
			variance[j] /= float64(len(rows))
		}

		nb.classes[label] = &classStats{
			prior:    float64(len(rows)) / float64(len(features)),
			mean:     mean,
			variance: variance,
		}
	}
}
