package regression

import (
	"math"

	"github.com/elaheh-dastan/newborn/numeric"
)

// Logistic is a binary logistic regression classifier: predicts
// P(y=1|x) = sigmoid(Bias + Weights . x), trained by gradient descent on
// cross-entropy loss.
type Logistic[F numeric.Float] struct {
	Bias    F
	Weights []F
}

// NewLogistic returns a Logistic model with zero-initialized weights.
func NewLogistic[F numeric.Float]() *Logistic[F] {
	return &Logistic[F]{}
}

func sigmoid(z float64) float64 {
	return 1 / (1 + math.Exp(-z))
}

// PredictProba returns P(y=1|features).
func (l *Logistic[F]) PredictProba(features []F) float64 {
	z := float64(l.Bias)
	for i, f := range features {
		z += float64(l.Weights[i] * f)
	}
	return sigmoid(z)
}

// Predict returns 1 if P(y=1|features) >= 0.5, otherwise 0.
func (l *Logistic[F]) Predict(features []F) int {
	if l.PredictProba(features) >= 0.5 {
		return 1
	}
	return 0
}

// Train fits Bias and Weights to features/labels (each label 0 or 1) using
// batch gradient descent on cross-entropy loss, for the given number of
// steps. The gradient of cross-entropy loss w.r.t. the linear score has the
// same form as for linear regression: (prediction - label).
func (l *Logistic[F]) Train(features [][]F, labels []F, learningRate F, steps int) {
	if len(features) != len(labels) {
		panic("number of data and number of labels should be the same")
	}

	l.Weights = make([]F, len(features[0]))

	m := F(len(features))

	for step := 0; step < steps; step++ {
		dBias := F(0)
		dWeights := make([]F, len(l.Weights))

		for i, row := range features {
			errI := F(l.PredictProba(row)) - labels[i]
			dBias += errI
			for j, f := range row {
				dWeights[j] += errI * f
			}
		}

		l.Bias -= learningRate * dBias / m
		for j := range l.Weights {
			l.Weights[j] -= learningRate * dWeights[j] / m
		}
	}
}
