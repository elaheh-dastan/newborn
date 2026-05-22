package data

import (
	"encoding/csv"
	"log"
	"os"
	"strconv"

	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"

	"github.com/elaheh-dastan/newborn/numeric"
)

// Reads CSV data from the path given and returns the headers and data
func ReadCSVData(path string) ([]string, map[string][]string) {
	f, err := os.Open(path)
	if err != nil {
		panic(err)
	}

	defer func() {
		_ = f.Close()
	}()

	records, err := csv.NewReader(f).ReadAll()
	if err != nil {
		panic(err)
	}

	headers := records[0]
	rows := records[1:]

	content := make(map[string][]string, len(headers))
	for _, h := range headers {
		content[h] = make([]string, len(rows))
	}

	for i, row := range rows {
		for j, h := range headers {
			content[h][i] = row[j]
		}
	}

	return headers, content
}

// ParseColumn converts a column of strings, such as one returned by
// ReadCSVData, into a numeric slice of type F.
func ParseColumn[F numeric.Float](values []string) ([]F, error) {
	result := make([]F, len(values))

	for i, v := range values {
		f, err := strconv.ParseFloat(v, 64)
		if err != nil {
			return nil, err
		}

		result[i] = F(f)
	}

	return result, nil
}

// Gets x and y array, plot it and saves it to a png a file with the name given
func ScatterPlot[F numeric.Float](x []F, y []F, xAxisName string, yAxisName string, name string) {
	if len(x) != len(y) {
		panic("len of x array and y array should be the same")
	}

	pts := make(plotter.XYs, len(x))
	for i := range pts {
		pts[i].X = float64(x[i])
		pts[i].Y = float64(y[i])
	}

	p := plot.New()

	p.Title.Text = "ML dataset"
	p.X.Label.Text = xAxisName
	p.Y.Label.Text = yAxisName

	s, err := plotter.NewScatter(pts)
	if err != nil {
		log.Fatal(err)
	}

	p.Add(s)
	p.Legend.Add("scatter", s)

	size := vg.Length(4)

	if err := p.Save(size*vg.Inch, size*vg.Inch, name+".png"); err != nil {
		panic(err)
	}
}
