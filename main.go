package main

import (
	"fmt"
	"strconv"

	"github.com/elaheh-dastan/newborn/data"
	"github.com/elaheh-dastan/newborn/knn"
)

func main() {
	//headers, content := data.ReadCSVData("./data/dataset_test.csv")
	//fmt.Println(headers)
	//
	//x, err := data.ParseColumn[float64](content[headers[0]])
	//if err != nil {
	//	log.Fatal(err)
	//}
	//
	//y, err := data.ParseColumn[float64](content[headers[1]])
	//if err != nil {
	//	log.Fatal(err)
	//}
	//
	//data.ScatterPlot(x, y, headers[0], headers[1], "example")

	//headers, content := data.ReadCSVData("./regression/dataset_test.csv")
	//features := make([][]float64, len(content[headers[0]]))
	//for i := range features {
	//	f := make([]float64, len(headers)-1)
	//	for j := range f {
	//		f[j], _ = strconv.ParseFloat(content[headers[j]][i], 64)
	//	}
	//	features[i] = f
	//}
	//
	//values, err := data.ParseColumn[float64](content[headers[len(headers)-1]])
	//if err != nil {
	//	log.Fatal(err)
	//}

	//p := &regression.Polynomial[float64]{
	//	Bias: 2,
	//	Coefficients: [][]float64{
	//		{3, 2, 1},
	//		{7, 1, 8},
	//		{4, 6, 2}},
	//}

	//p := regression.New[float64]()
	//features := [][]float64{
	//	{1, 4},
	//	{2, 6},
	//	{3, 8},
	//	{4, 2},
	//	{5, 9},
	//	{6, 1},
	//	{7, 4},
	//	{8, 4},
	//	{9, 3},
	//	{10, 6},
	//	{11, 7},
	//	{12, 0},
	//}
	//
	//// 3x1 + 2x2^2
	//values := []float64{35, 78, 137, 20, 177, 20, 53, 56, 45, 102, 131, 36}
	//
	//p.Train(features, values, 2, 0.00028, 4000, 0)
	//fmt.Println(p.Bias)
	//fmt.Println(p.Coefficients)

	//l := regression.NewLinear[float64]()
	//l.Train([][]float64{{1}, {2}, {3}, {4}, {5}}, []float64{3, 5, 7, 9, 11}, 0.01, 10000, 0)
	//fmt.Println(l.Predict([]float64{6}))

	//lg := regression.NewLogistic[float64]()
	//lg.Train([][]float64{{-3}, {-2}, {-1}, {1}, {2}, {3}}, []float64{0, 0, 0, 1, 1, 1}, 0.1, 5000)
	//fmt.Println(lg.Predict([]float64{5}))

	//km := cluster.New[float64](2)
	//assignments := km.Fit([][]float64{{0, 0}, {0.5, -0.5}, {10, 10}, {10.5, 9.5}}, 100)
	//fmt.Println(assignments)

	//nb := bayes.New[float64, string]()
	//nb.Fit([][]float64{{-1}, {0}, {1}, {9}, {10}, {11}}, []string{"low", "low", "low", "high", "high", "high"})
	//fmt.Println(nb.Predict([]float64{0.2}))

	//dt := tree.New[float64, string](3)
	//dt.Fit([][]float64{{1}, {2}, {3}, {8}, {9}, {10}}, []string{"low", "low", "low", "high", "high", "high"})
	//fmt.Println(dt.Predict([]float64{2.5}))

	//fmt.Println(stats.Mean([]float64{2, 4, 4, 4, 5, 5, 7, 9}))
	//fmt.Println(linalg.Dot([]float64{1, 2, 3}, []float64{4, 5, 6}))
	//fmt.Println(distance.Manhattan([]float64{0, 0}, []float64{3, 4}))

	headers, content := data.ReadCSVData("./knn/dataset_test.csv")
	currentData := make([][]float64, len(content[headers[0]]))
	for i := range currentData {
		f := make([]float64, len(headers)-1)
		for j := range f {
			f[j], _ = strconv.ParseFloat(content[headers[j]][i], 64)
		}
		currentData[i] = f
	}

	labels := make([]int, len(content[headers[0]]))
	for i := range labels {
		labels[i], _ = strconv.Atoi(content[headers[len(headers)-1]][i])
	}

	newData := []float64{57.0, 1.0, 4.0, 140.0, 192.0, 0.0, 0.0, 148.0, 0.0, 0.4, 2.0, 0.0, 6.0}

	label := knn.KNN(currentData, labels, newData, 3)
	fmt.Println(label)
}
