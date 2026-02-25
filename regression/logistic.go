package regression

import (
	"math"

	"github.com/elahe-dastan/newborn/numeric"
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
