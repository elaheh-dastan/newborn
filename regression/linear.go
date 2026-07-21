package regression

import "github.com/elaheh-dastan/newborn/numeric"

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

// Train fits Bias and Weights to features/values using batch gradient
// descent on mean squared error, for the given number of steps. lambda is
// the L2 (Ridge) regularization strength; pass 0 for plain linear
// regression.
func (l *Linear[F]) Train(features [][]F, values []F, learningRate F, steps int, lambda F) {
	if len(features) != len(values) {
		panic("number of data and number of values should be the same")
	}

	l.Weights = make([]F, len(features[0]))

	m := F(len(features))

	for range steps {
		dBias := F(0)
		dWeights := make([]F, len(l.Weights))

		for i, row := range features {
			errI := l.Predict(row) - values[i]
			dBias += errI
			for j, f := range row {
				dWeights[j] += errI * f
			}
		}

		l.Bias -= learningRate * dBias / m
		for j := range l.Weights {
			l.Weights[j] -= learningRate * (dWeights[j] + lambda*l.Weights[j]) / m
		}
	}
}
