package data_test

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/elaheh-dastan/newborn/data"
)

func TestReadCSVData(t *testing.T) {
	headers, content := data.ReadCSVData("./dataset_test.csv")

	assert.Equal(t, []string{"x", "y"}, headers)
	assert.Equal(t, []string{"0.010", "0.014", "0.018", "0.022", "0.027", "0.031", "0.035", "0.039", "0.043", "0.047"}, content[headers[0]])
}

func TestReadCSVData_TrailingNewline(t *testing.T) {
	path := filepath.Join(t.TempDir(), "data.csv")
	assert.NoError(t, os.WriteFile(path, []byte("x,y\n1,2\n3,4\n"), 0o644))

	headers, content := data.ReadCSVData(path)

	assert.Equal(t, []string{"x", "y"}, headers)
	assert.Equal(t, []string{"1", "3"}, content["x"])
	assert.Equal(t, []string{"2", "4"}, content["y"])
}

func TestParseColumn(t *testing.T) {
	parsed, err := data.ParseColumn[float64]([]string{"1.5", "2.5", "3.5"})

	assert.NoError(t, err)
	assert.Equal(t, []float64{1.5, 2.5, 3.5}, parsed)
}

func TestParseColumn_Error(t *testing.T) {
	_, err := data.ParseColumn[float64]([]string{"1.5", "not-a-number"})

	assert.Error(t, err)
}
