package regression

import "github.com/elahe-dastan/newborn/numeric"

// Linear is a multivariate linear regression model: y = Bias + Weights . x,
// trained by gradient descent on mean squared error.
type Linear[F numeric.Float] struct {
	Bias    F
	Weights []F
}

// NewLinear returns a Linear model with zero-initialized weights.
func NewLinear[F numeric.Float]() *Linear[F] {
	return &Linear[F]{}
}

// Predict returns the model's estimate for a single row of features.
func (l *Linear[F]) Predict(features []F) F {
	v := l.Bias
	for i, f := range features {
		v += l.Weights[i] * f
	}
	return v
}
