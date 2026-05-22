// Package bayes provides Naive Bayes classifiers.
package bayes

import (
	"math"

	"github.com/elaheh-dastan/newborn/numeric"
)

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
			// add a small smoothing term so a feature that's constant
			// within a class doesn't produce a zero variance (and thus
			// a divide-by-zero in the Gaussian density).
			variance[j] = variance[j]/float64(len(rows)) + 1e-9
		}

		nb.classes[label] = &classStats{
			prior:    float64(len(rows)) / float64(len(features)),
			mean:     mean,
			variance: variance,
		}
	}
}

// Predict returns the class with the highest posterior probability for
// features, computed (in log space, for numerical stability) as
// log(prior) + sum_j log(N(feature_j; mean_j, variance_j)).
func (nb *GaussianNB[F, L]) Predict(features []F) L {
	var best L
	bestScore := math.Inf(-1)

	for label, stats := range nb.classes {
		score := math.Log(stats.prior)
		for j, f := range features {
			score += gaussianLogPDF(float64(f), stats.mean[j], stats.variance[j])
		}

		if score > bestScore {
			bestScore = score
			best = label
		}
	}

	return best
}

func gaussianLogPDF(x, mean, variance float64) float64 {
	return -0.5*math.Log(2*math.Pi*variance) - (x-mean)*(x-mean)/(2*variance)
}
