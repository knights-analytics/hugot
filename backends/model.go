package backends

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"

	"github.com/gomlx/compute-onnx/support/protos"

	"github.com/knights-analytics/hugot/backends/modelconfig"
	"github.com/knights-analytics/hugot/options"
	"github.com/knights-analytics/hugot/util/fileutil"
)

type Model struct {
	Backend               Backend
	OnnxReader            io.ReadCloser
	IDLabelMap            map[int]string
	ORTModel              *ORTModel
	GoMLXModel            *GoMLXModel
	GoMLXGenerative       *GoMLXGenerativeModel
	TransformerModel      bool
	Tokenizer             *Tokenizer
	Pipelines             map[string]Pipeline
	loadOptions           *options.Options
	graphTransform        GraphTransform
	graphs                map[string]*Model
	ID                    string
	Path                  string
	OnnxFilename          string
	OnnxPath              string
	UnknownToken          string
	SeparatorToken        string
	InputsMeta            []InputOutputInfo
	OutputsMeta           []InputOutputInfo
	MaxPositionEmbeddings int
	ContextLength         int
	ImageSize             int
	closeMu               sync.Mutex
	IsGenerative          bool
	closed                bool
}

// ValidateMultimodalSession rejects engine scheduling before loading media.
// Audio and any-to-any generation require a session; vision turns can use an engine.
func (model *Model) ValidateMultimodalSession() error {
	if model == nil || !model.IsGenerative {
		return errors.New("multimodal generation requires a GenAI model")
	}
	if model.UsesStreamingASR() {
		return errors.New("streaming speech packages require the automatic speech recognition pipeline")
	}
	if model.loadOptions != nil && model.loadOptions.ORTOptions != nil && model.loadOptions.ORTOptions.UseEngine {
		return errors.New("audio and any-to-any generation require the ORT GenAI session path; WithGenerativeEngine supports text and images")
	}
	return nil
}

// UsesStreamingASR reports whether the model was loaded as a streaming speech package.
func (model *Model) UsesStreamingASR() bool {
	return model != nil && model.loadOptions != nil && model.loadOptions.ORTOptions != nil && model.loadOptions.ORTOptions.UseStreamingASR
}

// GraphTransform rewrites a model's ONNX graph after its config is read and before the graph is
// built. It may also update the model, e.g. its IDLabelMap to match a resized classifier head.
type GraphTransform func(model *Model, graph *protos.ModelProto) error

// LoadModelWithGraphTransform loads a non-generative model like LoadModel, rewriting its ONNX graph
// with transform before it is built. Only the GoMLX backends (Go, XLA, and ORT with WithGoMLX)
// support it, as the native ORT backend hands the file to the runtime unparsed.
func LoadModelWithGraphTransform(ctx context.Context, path string, onnxFilename string, opts *options.Options, transform GraphTransform) (*Model, error) {
	if transform == nil {
		return nil, errors.New("a graph transform is required")
	}
	if opts.Backend == options.BackendORT && !opts.UseGoMLX {
		return nil, errors.New("graph transforms require a GoMLX backend; create the ORT session with options.WithGoMLX()")
	}
	return loadModel(ctx, path, onnxFilename, opts, false, transform)
}

func LoadModel(ctx context.Context, path string, onnxFilename string, opts *options.Options, isGenerative bool) (*Model, error) {
	return loadModel(ctx, path, onnxFilename, opts, isGenerative, nil)
}

func loadModel(ctx context.Context, path string, onnxFilename string, opts *options.Options, isGenerative bool, transform GraphTransform) (*Model, error) {
	model := &Model{
		graphTransform: transform,
		ID:             path + ":" + onnxFilename,
		Path:           path,
		OnnxFilename:   onnxFilename,
		IsGenerative:   isGenerative,
		Pipelines:      map[string]Pipeline{},
		loadOptions:    opts,
	}
	backend, backendErr := newBackend(opts)
	if backendErr != nil {
		return nil, backendErr
	}
	model.Backend = backend

	if isGenerative {
		useGoMLX := opts.Backend != options.BackendORT || opts.UseGoMLX
		if useGoMLX {
			if onnxFilename != "" {
				return nil, errors.New("GoMLX generative models do not accept an ONNX filename")
			}
			hasGGUF, err := hasGGUFModel(ctx, path)
			if err != nil {
				return nil, err
			}
			hasONNX, err := hasONNXModel(ctx, path)
			if err != nil {
				return nil, err
			}
			forceTransformer := opts.GoMLXOptions != nil && opts.GoMLXOptions.TransformerModel
			if hasGGUF && hasONNX && !forceTransformer {
				return nil, errors.New("model directory contains both ONNX and GGUF files; select GoMLX transformer loading with options.WithGoMLXTransformer()")
			}
			if hasGGUF && (!hasONNX || forceTransformer) {
				if err := createGoMLXGenerativeModel(model, opts); err != nil {
					return nil, errors.Join(err, model.Close())
				}
				return model, nil
			}
			return nil, errors.New("GoMLX ONNX GenAI decoding is available in the GoMLX generation benchmark but is not exposed as a reusable Hugot backend yet")
		}
		if err := loadModelConfig(ctx, model); err != nil {
			return nil, errors.Join(err, model.Close())
		}
		if err := loadGenerativeModelConfig(ctx, model); err != nil {
			return nil, errors.Join(err, model.Close())
		}
		// creation of the session. Only one output (either token or sentence embedding).
		if opts.Backend != options.BackendORT {
			return nil, fmt.Errorf("generative models are only supported with ORT backend currently")
		}
		if onnxFilename != "" {
			return nil, fmt.Errorf("onnx filename should not be provided for generative models as we currently rely on genai_config for the onnx backend")
		}

		err := createORTGenerativeSession(ctx, model, opts)
		if err != nil {
			return nil, errors.Join(err, model.Close())
		}
	} else {
		// GoMLX can load Hugging Face transformer checkpoints directly when no
		// ONNX graph is present. Native ORT remains ONNX-only.
		hasOnnx, onnxErr := hasONNXModel(ctx, path)
		if onnxErr != nil {
			return nil, errors.Join(onnxErr, model.Close())
		}
		forceTransformer := opts.GoMLXOptions != nil && opts.GoMLXOptions.TransformerModel
		useTransformer := (opts.Backend != options.BackendORT || opts.UseGoMLX) && (forceTransformer || !hasOnnx)
		if useTransformer {
			if err := createGoMLXTransformerBackend(model, opts); err != nil {
				return nil, errors.Join(err, model.Close())
			}
		} else {
			if err := loadModelConfig(ctx, model); err != nil {
				return nil, errors.Join(err, model.Close())
			}
			if err := CreateModelBackend(ctx, model, opts); err != nil {
				return nil, errors.Join(err, model.Close())
			}
		}
		if err := LoadTokenizer(ctx, model); err != nil {
			return nil, errors.Join(err, model.Close())
		}
	}

	return model, nil
}

func hasONNXModel(ctx context.Context, path string) (bool, error) {
	files, err := getOnnxFiles(ctx, path)
	return len(files) > 0, err
}

// Close releases all resources owned by the model. It is safe to call more
// than once, which makes session and pipeline cleanup composable.
func (model *Model) Close() error {
	model.closeMu.Lock()
	defer model.closeMu.Unlock()
	if model.closed {
		return nil
	}
	model.closed = true

	var closeErr error
	for _, graph := range model.graphs {
		closeErr = errors.Join(closeErr, graph.Close())
	}
	model.graphs = nil
	if model.Tokenizer != nil {
		closeErr = errors.Join(closeErr, model.Tokenizer.Close())
		model.Tokenizer = nil
	}
	if model.OnnxReader != nil {
		closeErr = errors.Join(closeErr, model.OnnxReader.Close())
		model.OnnxReader = nil
	}
	if model.ORTModel != nil {
		closeErr = errors.Join(closeErr, model.ORTModel.Close())
		model.ORTModel = nil
	}
	if model.GoMLXGenerative != nil {
		closeErr = errors.Join(closeErr, model.GoMLXGenerative.Close())
		model.GoMLXGenerative = nil
	}
	if model.GoMLXModel != nil {
		model.GoMLXModel.Close()
		model.GoMLXModel = nil
	}
	return closeErr
}

func hasGGUFModel(ctx context.Context, path string) (bool, error) {
	found := false
	err := fileutil.WalkDir(ctx, path, func(ctx context.Context, _ string, _ string, info os.FileInfo, _ io.Reader) (bool, error) {
		if err := ctx.Err(); err != nil {
			return false, err
		}
		if strings.EqualFold(filepath.Ext(info.Name()), ".gguf") {
			found = true
		}
		return !found, nil
	})
	return found, err
}

func GetOnnxModelPath(ctx context.Context, model *Model) error {
	onnxFiles, err := getOnnxFiles(ctx, model.Path)
	if err != nil {
		return err
	}
	if len(onnxFiles) == 0 {
		return fmt.Errorf("no .onnx file detected at %s. There should be exactly .onnx file", model.Path)
	}
	if model.OnnxFilename != "" {
		for i := range onnxFiles {
			if onnxFiles[i][1] == model.OnnxFilename || fileutil.PathJoinSafe(onnxFiles[i]...) == fileutil.PathJoinSafe(model.OnnxFilename) {
				model.OnnxPath = fileutil.PathJoinSafe(onnxFiles[i]...)
				return nil
			}
		}
		return fmt.Errorf("file %s not found at %s", model.OnnxFilename, model.Path)
	}
	if len(onnxFiles) > 1 {
		return fmt.Errorf("multiple .onnx file detected at %s and no OnnxFilename specified", model.Path)
	}
	model.OnnxPath = fileutil.PathJoinSafe(onnxFiles[0]...)
	return nil
}

func getOnnxFiles(ctx context.Context, path string) ([][]string, error) {
	var onnxFiles [][]string
	walker := func(ctx context.Context, _ string, parent string, info os.FileInfo, _ io.Reader) (toContinue bool, err error) {
		if ctx.Err() != nil {
			return false, ctx.Err()
		}
		if strings.HasSuffix(info.Name(), ".onnx") {
			onnxFiles = append(onnxFiles, []string{parent, info.Name()})
		}
		return true, nil
	}
	err := fileutil.WalkDir(ctx, path, walker)
	return onnxFiles, err
}

func loadModelConfig(ctx context.Context, model *Model) error {
	// load config.json if it exists, to determine max_position_embeddings
	configPath := fileutil.PathJoinSafe(model.Path, "config.json")
	exists, err := fileutil.FileExists(ctx, configPath)
	if err != nil {
		return err
	}
	if exists {
		configBytes, readErr := fileutil.ReadFileBytes(ctx, configPath)
		if readErr != nil {
			return readErr
		}
		var configMap modelconfig.Config
		readErr = json.Unmarshal(configBytes, &configMap)
		if readErr != nil {
			return readErr
		}
		// Some multimodal models store text model config under text_config, so standardise that now
		if configMap.TextConfig != nil {
			configMap.MaxPositionEmbeddings = configMap.TextConfig.MaxPositionEmbeddings
			if configMap.TextConfig.ContextLength > 0 {
				configMap.ContextLength = configMap.TextConfig.ContextLength
			}
			if configMap.TextConfig.ID2Label != nil {
				configMap.ID2Label = configMap.TextConfig.ID2Label
			}
		}
		if configMap.MaxPositionEmbeddings > 0 {
			model.MaxPositionEmbeddings = configMap.MaxPositionEmbeddings
		}
		model.ContextLength = configMap.ContextLength
		if model.ContextLength <= 0 {
			model.ContextLength = configMap.MaxPositionEmbeddings
		}
		if configMap.ImageSize > 0 {
			model.ImageSize = configMap.ImageSize
		}
		if configMap.VisionConfig != nil && configMap.VisionConfig.ImageSize > 0 {
			model.ImageSize = configMap.VisionConfig.ImageSize
		}
		if configMap.ID2Label != nil {
			model.IDLabelMap = map[int]string{}
			for k, label := range configMap.ID2Label {
				kInt, kErr := strconv.Atoi(k)
				if kErr != nil {
					return fmt.Errorf("invalid id2label key %q: %w", k, kErr)
				}
				model.IDLabelMap[kInt] = label
			}
		}
	}
	specialTokensPath := fileutil.PathJoinSafe(model.Path, "special_tokens_map.json")
	exists, err = fileutil.FileExists(ctx, specialTokensPath)
	if err != nil {
		return err
	}
	if exists {
		configBytes, readErr := fileutil.ReadFileBytes(ctx, specialTokensPath)
		if readErr != nil {
			return readErr
		}
		var configMap modelconfig.SpecialTokensConfig
		readErr = json.Unmarshal(configBytes, &configMap)
		if readErr != nil {
			return readErr
		}

		if configMap.SepToken.Content != "" {
			model.SeparatorToken = configMap.SepToken.Content
		}
	}
	// Fallback 1: tokenizer_config.json may contain sep_token (common in HF models).
	if model.SeparatorToken == "" {
		tokenizerConfigPath := fileutil.PathJoinSafe(model.Path, "tokenizer_config.json")
		tcExists, tcErr := fileutil.FileExists(ctx, tokenizerConfigPath)
		if tcErr != nil {
			return tcErr
		}
		if tcExists {
			tcBytes, tcReadErr := fileutil.ReadFileBytes(ctx, tokenizerConfigPath)
			if tcReadErr != nil {
				return tcReadErr
			}
			var tcMap modelconfig.TokenizerConfig
			if tcReadErr = json.Unmarshal(tcBytes, &tcMap); tcReadErr != nil {
				return tcReadErr
			}
			if tcMap.SepToken.Content != "" {
				model.SeparatorToken = tcMap.SepToken.Content
			}
			if tcMap.UnknownToken.Content != "" {
				model.UnknownToken = tcMap.UnknownToken.Content
			}
		}
	}
	// Fallback 2: tokenizer.json post_processor.special_tokens may list the separator.
	// We recognise the two canonical HF separators: [SEP] (BERT family) and </s> (RoBERTa family).
	if model.SeparatorToken == "" {
		tokenizerPath := fileutil.PathJoinSafe(model.Path, "tokenizer.json")
		tjExists, tjErr := fileutil.FileExists(ctx, tokenizerPath)
		if tjErr != nil {
			return tjErr
		}
		if tjExists {
			tjBytes, tjReadErr := fileutil.ReadFileBytes(ctx, tokenizerPath)
			if tjReadErr != nil {
				return tjReadErr
			}
			var tjMap modelconfig.TokenizerJSONConfig
			if tjReadErr = json.Unmarshal(tjBytes, &tjMap); tjReadErr != nil {
				return tjReadErr
			}
			for _, candidate := range []string{"[SEP]", "</s>"} {
				if _, found := tjMap.PostProcessor.SpecialTokens[candidate]; found {
					model.SeparatorToken = candidate
					break
				}
			}
		}
	}
	return nil
}

func loadGenerativeModelConfig(ctx context.Context, model *Model) error {
	configPath := fileutil.PathJoinSafe(model.Path, "genai_config.json")
	exists, err := fileutil.FileExists(ctx, configPath)
	if err != nil {
		return fmt.Errorf("checking generative model config: %w", err)
	}
	if !exists {
		return nil
	}
	configBytes, err := fileutil.ReadFileBytes(ctx, configPath)
	if err != nil {
		return fmt.Errorf("reading generative model config: %w", err)
	}
	var config struct {
		Model struct {
			ContextLength int `json:"context_length"`
		} `json:"model"`
	}
	if err := json.Unmarshal(configBytes, &config); err != nil {
		return fmt.Errorf("decoding generative model config: %w", err)
	}
	if config.Model.ContextLength > 0 {
		model.ContextLength = config.Model.ContextLength
	}
	return nil
}

func ReshapeOutput[T float32 | int64 | int32 | string](input []T, meta InputOutputInfo, batchSize int, paddingMask [][]bool) any {
	return reshapeOutput(input, meta.Dimensions, batchSize, paddingMask)
}

func reshapeOutput[T float32 | int64 | int32 | string](input []T, dimensions Shape, batchSize int, paddingMask [][]bool) any {
	var outArray any
	dimensionsInt := dimensions.ValuesInt()
	lenDimensions := len(dimensionsInt)
	switch lenDimensions {
	case 1:
		// The input may be backed by memory owned by a runtime tensor. Copy it
		// before the tensor is closed by the caller.
		outArray = make([]T, len(input))
		copy(outArray.([]T), input)
	case 2:
		outArray = flatDataTo2D(input, batchSize, dimensionsInt[lenDimensions-1])
	case 3:
		// Use the padding mask only when it describes this output's sequence axis.
		maskSequenceLength := dimensionsInt[1]
		usePaddingMask := len(paddingMask) == batchSize && maskSequenceLength > 0 && dimensionsInt[2] > 0 && len(input) == batchSize*maskSequenceLength*dimensionsInt[2]
		if usePaddingMask {
			for _, mask := range paddingMask {
				if len(mask) != maskSequenceLength {
					usePaddingMask = false
					break
				}
			}
		}
		if !usePaddingMask {
			outArray = flatDataTo3DGeneric(input, batchSize, dimensionsInt[lenDimensions-1])
		} else {
			outArray = flatDataTo3D(input, paddingMask, maskSequenceLength, dimensionsInt[lenDimensions-1])
		}
	case 4:
		outArray = flatDataTo4D(input, paddingMask, batchSize, dimensionsInt[1], dimensionsInt[2], dimensionsInt[3])
	}
	return outArray
}

func flatDataTo2D[T float32 | int64 | int32 | string](input []T, batchSize int, dimension int) [][]T {
	// Input string, token, dimension
	output := make([][]T, batchSize)
	if dimension == -1 {
		// it can happen in principle that the embedding dimension is -1 if it was so exported from onnx even though there
		// is a fixed out dimension so we do this.
		dimension = len(input) / batchSize
	}
	counter := 0
	for batchIndex := range batchSize {
		inputEmbedding := make([]T, dimension)
		for i := 0; i < dimension; i++ {
			inputEmbedding[i] = input[counter]
			counter++
		}
		output[batchIndex] = inputEmbedding
	}
	return output
}

func flatDataTo3D[T float32 | int64 | int32 | string](input []T, paddingMask [][]bool, sequenceLength int, dimension int) [][][]T {
	// Input string, token, dimension
	output := make([][][]T, len(paddingMask))
	counter := 0
	for batchIndex, mask := range paddingMask {
		tokenEmbeddings := make([][]T, 0, sequenceLength)
		for _, isValid := range mask {
			if !isValid {
				// skip whole token
				counter = counter + dimension
				continue
			}
			// valid token, create embedding
			embedding := make([]T, dimension)
			for i := range dimension {
				embedding[i] = input[counter]
				counter++
			}
			tokenEmbeddings = append(tokenEmbeddings, embedding)
		}
		output[batchIndex] = tokenEmbeddings
	}
	return output
}

// flatDataTo3DGeneric reshapes flat data into [batchSize][N][dimension] inferring N.
func flatDataTo3DGeneric[T float32 | int64 | int32 | string](input []T, batchSize int, dimension int) [][][]T {
	if dimension == -1 {
		// cannot infer without last dimension; return empty
		return make([][][]T, batchSize)
	}
	total := len(input)
	if batchSize <= 0 || dimension <= 0 || total == 0 {
		return make([][][]T, batchSize)
	}
	perBatch := total / batchSize
	if perBatch%dimension != 0 {
		// fallback: best-effort
		perBatch = (perBatch / dimension) * dimension
	}
	n := perBatch / dimension
	output := make([][][]T, batchSize)
	idx := 0
	for b := range batchSize {
		seq := make([][]T, n)
		for i := range n {
			vec := make([]T, dimension)
			for d := range dimension {
				vec[d] = input[idx]
				idx++
			}
			seq[i] = vec
		}
		output[b] = seq
	}
	return output
}

func flatDataTo4D[T float32 | int64 | int32 | string](input []T, paddingMask [][]bool, batchSize, groupSize, height, width int) [][][][]T {
	if len(paddingMask) > 0 {
		batchSize = len(paddingMask)
	}
	if batchSize == 0 || groupSize <= 0 || height <= 0 || width <= 0 {
		return make([][][][]T, batchSize)
	}
	output := make([][][][]T, batchSize)
	counter := 0
	for b := range batchSize {
		group := make([][][]T, groupSize) // A
		for a := range groupSize {
			sequence := make([][]T, height)
			for y := range height {
				vector := make([]T, width)
				for x := range width {
					if counter < len(input) {
						vector[x] = input[counter]
					}
					counter++
				}
				sequence[y] = vector
			}
			group[a] = sequence
		}
		output[b] = group
	}
	return output
}
