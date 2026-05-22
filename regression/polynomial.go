package regression

import (
	"math"
	"math/rand/v2"

	"github.com/elaheh-dastan/newborn/numeric"
)

type Polynomial[F numeric.Float] struct {
	Bias         F
	Coefficients [][]F
}

func New[F numeric.Float]() *Polynomial[F] {
	return &Polynomial[F]{}
}

// The model starts to learn
func (p *Polynomial[F]) Train(features [][]F, values []F, degree int, learningRate F, steps int, lambda F) {
	if len(features) != len(values) {
		panic("number of data and number of values should be the same")
	}

	// length of features[0] shows the number of variables
	p.setRandomVariables(degree, len(features[0]))

	for i := 0; i < steps; i++ {
		p.gradientDescent(features, values, learningRate, lambda)
	}

}

func (p *Polynomial[F]) derivativeOfCostFunction(features [][]F, values []F, lambda F) (F, [][]F) {
	m := len(features)

	sigma := F(0)
	for i := 0; i < m; i++ {
		sigma += p.valueOfCurve(features[i]) - values[i]
	}

	dBias := F(1) / F(m) * sigma

	derivatives := make([][]F, len(p.Coefficients))

	for k := range derivatives {
		d := make([]F, len(p.Coefficients[0]))
		for j := range d {
			sigma := F(0)
			for i := 0; i < m; i++ {
				sigma += (p.valueOfCurve(features[i]) - values[i]) * F(math.Pow(float64(features[i][j]), float64(k+1)))
			}
			d[j] = F(1) / F(m) * (sigma + lambda*p.Coefficients[k][j])
		}
		derivatives[k] = d
	}

	return dBias, derivatives
}

func (p *Polynomial[F]) valueOfCurve(features []F) F {
	v := p.Bias

	for i, c := range p.Coefficients {
		for j, f := range features {
			v += c[j] * F(math.Pow(float64(f), float64(i+1)))
		}
	}

	return v
}

func (p *Polynomial[F]) setRandomVariables(degree int, numOfVariables int) {
	// bias is set to a random number between -10 and 10
	bias := F(rand.IntN(20) - 10)

	coefficients := make([][]F, degree)
	for i := range coefficients {
		c := make([]F, numOfVariables)
		for j := range c {
			c[j] = F(rand.IntN(20) - 10)
		}
		coefficients[i] = c
	}

	p.Bias = bias
	p.Coefficients = coefficients
}

func (p *Polynomial[F]) gradientDescent(features [][]F, values []F, learningRate F, lambda F) {
	dBias, dCoefficients := p.derivativeOfCostFunction(features, values, lambda)
	p.Bias -= learningRate * dBias

	for m, c := range p.Coefficients {
		for n := range c {
			p.Coefficients[m][n] -= learningRate * dCoefficients[m][n]
		}
	}
}
