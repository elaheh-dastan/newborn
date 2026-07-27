// Package preprocessing provides helpers for preparing data before training
// a model: splitting into train/test sets and scaling features.
package preprocessing

import (
	"math"
	"math/rand/v2"

	"github.com/elaheh-dastan/newborn/numeric"
)

// TrainTestSplit shuffles features/labels together (deterministically, given
// seed) and splits them into a train and a test set. testRatio must be in
// (0, 1) and is the fraction of rows that go into the test set.
func TrainTestSplit[F numeric.Float, L comparable](features [][]F, labels []L, testRatio float64, seed uint64) (trainX [][]F, trainY []L, testX [][]F, testY []L) {
	if len(features) != len(labels) {
		panic("features and labels must have the same length")
	}

	if testRatio <= 0 || testRatio >= 1 {
		panic("testRatio must be between 0 and 1")
	}

	n := len(features)

	indices := make([]int, n)
	for i := range indices {
		indices[i] = i
	}

	r := rand.New(rand.NewPCG(seed, seed))
	r.Shuffle(n, func(i, j int) {
		indices[i], indices[j] = indices[j], indices[i]
	})

	testSize := int(float64(n) * testRatio)

	testX = make([][]F, 0, testSize)
	testY = make([]L, 0, testSize)
	trainX = make([][]F, 0, n-testSize)
	trainY = make([]L, 0, n-testSize)

	for i, idx := range indices {
		if i < testSize {
			testX = append(testX, features[idx])
			testY = append(testY, labels[idx])
		} else {
			trainX = append(trainX, features[idx])
			trainY = append(trainY, labels[idx])
		}
	}

	return trainX, trainY, testX, testY
}

// Standardize returns a copy of data scaled per column to zero mean and unit
// variance (z-score normalization).
func Standardize[F numeric.Float](data [][]F) [][]F {
	if len(data) == 0 {
		return nil
	}

	numCols := len(data[0])
	means := make([]float64, numCols)
	stddevs := make([]float64, numCols)

	for _, row := range data {
		for j, v := range row {
			means[j] += float64(v)
		}
	}
	for j := range means {
		means[j] /= float64(len(data))
	}

	for _, row := range data {
		for j, v := range row {
			d := float64(v) - means[j]
			stddevs[j] += d * d
		}
	}
	for j := range stddevs {
		stddevs[j] = math.Sqrt(stddevs[j] / float64(len(data)))
	}

	result := make([][]F, len(data))
	for i, row := range data {
		scaled := make([]F, numCols)
		for j, v := range row {
			if stddevs[j] == 0 {
				scaled[j] = 0
				continue
			}
			scaled[j] = F((float64(v) - means[j]) / stddevs[j])
		}
		result[i] = scaled
	}

	return result
}

// KFold splits n items into k roughly-equal folds (shuffled deterministically
// given seed) and returns, for each fold, the training indices (every other
// fold) and the validation indices (that fold), so a caller can index its
// own features/labels slices for cross-validation.
func KFold(n int, k int, seed uint64) [][2][]int {
	if k <= 1 || k > n {
		panic("k must be between 2 and n")
	}

	indices := make([]int, n)
	for i := range indices {
		indices[i] = i
	}

	r := rand.New(rand.NewPCG(seed, seed))
	r.Shuffle(n, func(i, j int) {
		indices[i], indices[j] = indices[j], indices[i]
	})

	folds := make([][]int, k)
	for i, idx := range indices {
		folds[i%k] = append(folds[i%k], idx)
	}

	result := make([][2][]int, k)
	for i := range folds {
		var train []int
		for j, fold := range folds {
			if j == i {
				continue
			}
			train = append(train, fold...)
		}
		result[i] = [2][]int{train, folds[i]}
	}

	return result
}

// MinMaxScale returns a copy of data scaled per column into the [0, 1] range.
func MinMaxScale[F numeric.Float](data [][]F) [][]F {
	if len(data) == 0 {
		return nil
	}

	numCols := len(data[0])
	mins := make([]float64, numCols)
	maxs := make([]float64, numCols)
	for j := range mins {
		mins[j] = float64(data[0][j])
		maxs[j] = float64(data[0][j])
	}

	for _, row := range data {
		for j, v := range row {
			f := float64(v)
			if f < mins[j] {
				mins[j] = f
			}
			if f > maxs[j] {
				maxs[j] = f
			}
		}
	}

	result := make([][]F, len(data))
	for i, row := range data {
		scaled := make([]F, numCols)
		for j, v := range row {
			rangeJ := maxs[j] - mins[j]
			if rangeJ == 0 {
				scaled[j] = 0
				continue
			}
			scaled[j] = F((float64(v) - mins[j]) / rangeJ)
		}
		result[i] = scaled
	}

	return result
}
