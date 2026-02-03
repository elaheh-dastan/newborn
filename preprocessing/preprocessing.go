// Package preprocessing provides helpers for preparing data before training
// a model: splitting into train/test sets and scaling features.
package preprocessing

import (
	"math/rand/v2"

	"github.com/elahe-dastan/newborn/numeric"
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
