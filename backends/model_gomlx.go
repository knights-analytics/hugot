package backends

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"sort"
	"strings"
	"sync"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/go-huggingface/tokenizers/bucket"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	mlmodel "github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/onnx-gomlx/onnx"
	"github.com/gomlx/onnx-gomlx/onnx/parser"
	"github.com/knights-analytics/hugot/options"
	"github.com/knights-analytics/hugot/util/fileutil"
	"golang.org/x/sync/errgroup"
	"google.golang.org/protobuf/proto"
)

// Default shape buckets for batch size and sequence length.
// These provide a good balance between padding overhead and JIT cache size.
var (
	defaultBatchBuckets    []int
	defaultSequenceBuckets []int
)

type GoMLXModel struct {
	execMu             sync.RWMutex
	Backend            compute.Backend
	OnnxModel          onnx.Model
	Scope              *mlmodel.Scope
	Store              *mlmodel.Store
	Exec               *mlmodel.Exec
	Call               func(scope *mlmodel.Scope, inputs []*graph.Node) []*graph.Node
	inputShapes        []shapes.Shape
	DynamicAxes        [][]string
	DynamicAxesEnabled bool
	PaddingEnabled     bool
	BatchBuckets       []int // BatchBuckets defines bucket sizes for batch dimension padding.
	SequenceBuckets    []int // SequenceBuckets defines bucket sizes for sequence length padding.
	MaxCache           int   // MaxCache sets the maximum number of unique input shapes to cache.
}

func (m *GoMLXModel) Close() {
	if m == nil {
		return
	}
	if m.Exec != nil {
		m.Exec.Finalize()
	}
	if m.Store != nil {
		m.Store.Finalize()
	}
	if m.Backend != nil {
		m.Backend.Finalize()
	}
	if m.OnnxModel != nil {
		_ = m.OnnxModel.Close()
	}
}

// ResetExec rebuilds the inference executor, dropping its cached graphs. On a backend that embeds
// variables as constants (the Go backend), each cached graph holds the weights it was built with,
// so after training changes the weights, inference only sees them once the executor is reset.
func (m *GoMLXModel) ResetExec() error {
	m.execMu.Lock()
	defer m.execMu.Unlock()
	return m.resetExecLocked()
}

func (m *GoMLXModel) resetExecLocked() error {
	exec, err := mlmodel.NewExec(m.Backend, m.Store, m.Call)
	if err != nil {
		return err
	}
	if m.DynamicAxesEnabled {
		configureDynamicAxes(exec, m.Backend, m.DynamicAxes)
	}
	exec.SetMaxCache(m.MaxCache)
	if m.Exec != nil {
		m.Exec.Finalize()
	}
	m.Exec = exec
	return nil
}

func (m *GoMLXModel) paddingEnabled() bool {
	m.execMu.RLock()
	defer m.execMu.RUnlock()
	return m.PaddingEnabled
}

// execute retries without dynamic axes when GoMLX cannot build a dynamic graph
// for an operation in this model or when the dynamic graph produces an empty
// output. This keeps models with unsupported dynamic operations on the
// concrete-shape path while allowing compatible models to reuse a single graph.
func (m *GoMLXModel) execute(run func(*mlmodel.Exec) ([]*tensors.Tensor, error)) ([]*tensors.Tensor, error) {
	m.execMu.RLock()
	exec := m.Exec
	outputs, err, panicked := callGoMLXExec(exec, run)
	dynamicAxesEnabled := m.DynamicAxesEnabled
	m.execMu.RUnlock()
	emptyDynamicOutput := err == nil && dynamicAxesEnabled && goMLXOutputsHaveEmptyDimension(outputs)
	if emptyDynamicOutput {
		err = errors.New("dynamic GoMLX execution produced an empty output; retrying with concrete shapes")
	}
	if err == nil || !dynamicAxesEnabled || (!panicked && !emptyDynamicOutput && !strings.Contains(err.Error(), "failed during graph construction/compilation")) {
		return outputs, err
	}

	m.execMu.Lock()
	if m.DynamicAxesEnabled && m.Exec == exec {
		modelName := "<unknown>"
		if m.OnnxModel != nil {
			modelName = m.OnnxModel.Name()
		}
		fmt.Printf("GoMLX: dynamic execution failed for model %q; retrying with concrete input shapes: %v\n", modelName, err)
		m.DynamicAxesEnabled = false
		m.PaddingEnabled = true
		if resetErr := m.resetExecLocked(); resetErr != nil {
			m.execMu.Unlock()
			return nil, errors.Join(err, resetErr)
		}
	}
	exec = m.Exec
	m.execMu.Unlock()

	outputs, err, panicked = callGoMLXExec(exec, run)
	if panicked {
		err = fmt.Errorf("GoMLX executor panic: %v", err)
	}
	return outputs, err
}

func goMLXOutputsHaveEmptyDimension(outputs []*tensors.Tensor) bool {
	for _, output := range outputs {
		if output != nil && output.Shape().Size() == 0 {
			return true
		}
	}
	return false
}

func callGoMLXExec(exec *mlmodel.Exec, run func(*mlmodel.Exec) ([]*tensors.Tensor, error)) (outputs []*tensors.Tensor, err error, panicked bool) {
	defer func() {
		if recovered := recover(); recovered != nil {
			err = fmt.Errorf("%v", recovered)
			panicked = true
		}
	}()
	outputs, err = run(exec)
	return outputs, err, false
}

func createGoMLXModelBackend(model *Model, options *options.Options) error {
	var modelParsed onnx.Model
	var err error
	if model.graphTransform != nil {
		modelParsed, err = parseTransformedGraph(model)
		if err != nil {
			return err
		}
	} else if model.OnnxReader != nil {
		modelParsed, err = parser.ParseReader(model.OnnxReader)
		if err != nil {
			return err
		}
	} else {
		modelParsed, err = parser.ParseFile(fileutil.PathJoinSafe(model.Path, model.OnnxPath))
		if err != nil {
			return err
		}
		modelParsed = modelParsed.WithBaseDir(model.Path)
	}

	inputs, outputs, inputShapes := loadInputOutputMetaGoMLX(modelParsed)
	dynamicAxes := dynamicAxesFromInputShapes(inputs, inputShapes)
	var outputNames []string
	for _, v := range outputs {
		outputNames = append(outputNames, v.Name)
	}

	store := mlmodel.NewStore()
	scope := store.RootScope()

	// Read variables from ONNX model.
	err = modelParsed.VariablesToScope(scope)
	if err != nil {
		return errors.Join(err, modelParsed.Close())
	}

	config := "go"
	if options.UseGoMLX {
		if options.ORTOptions == nil || options.ORTOptions.LibraryPath == nil {
			return errors.Join(errors.New("ONNX Runtime library path is not configured"), modelParsed.Close())
		}
		config = "onnx:" + *options.ORTOptions.LibraryPath
	} else if options.GoMLXOptions.TPU {
		config = "xla:tpu"
	} else if options.GoMLXOptions.CudaOptions != nil {
		if options.Backend == "GO" {
			config = cudaConfig("cuda", ":", options.GoMLXOptions.CudaOptions)
		} else {
			config = cudaConfig("xla:cuda", ",", options.GoMLXOptions.CudaOptions)
		}
	} else if options.GoMLXOptions.XLA {
		config = "xla:cpu"
	}

	backend, backendErr := compute.NewWithConfig(config)
	if backendErr != nil {
		return errors.Join(backendErr, modelParsed.Close())
	}

	// Create model executor.
	callFunc := func(scope *mlmodel.Scope, inputs []*graph.Node) []*graph.Node {
		inputsMap := map[string]*graph.Node{}
		for i, inputMeta := range model.InputsMeta {
			inputsMap[inputMeta.Name] = inputs[i]
		}
		return modelParsed.CallGraph(scope, inputs[0].Graph(), inputsMap, outputNames...)
	}

	exec, contextErr := mlmodel.NewExec(backend, store, callFunc)
	if contextErr != nil {
		return errors.Join(contextErr, modelParsed.Close())
	}
	dynamicAxesEnabled := configureDynamicAxes(exec, backend, dynamicAxes)

	maxCache, batchBuckets, sequenceBuckets := getCacheAndBucketSizes(options, config)
	exec.SetMaxCache(maxCache)

	model.GoMLXModel = &GoMLXModel{
		Backend:            backend,
		OnnxModel:          modelParsed,
		Scope:              scope,
		Store:              store,
		Exec:               exec,
		Call:               callFunc,
		inputShapes:        inputShapes,
		DynamicAxes:        dynamicAxes,
		DynamicAxesEnabled: dynamicAxesEnabled,
		PaddingEnabled:     !dynamicAxesEnabled,
		MaxCache:           maxCache,
		BatchBuckets:       batchBuckets,
		SequenceBuckets:    sequenceBuckets,
	}
	model.InputsMeta = inputs
	model.OutputsMeta = outputs

	return err
}

func cudaConfig(backend, separator string, opts map[string]string) string {
	keys := make([]string, 0, len(opts))
	for key := range opts {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	for i, key := range keys {
		if i > 0 {
			separator = ","
		}
		backend += separator + key + "=" + opts[key]
	}
	return backend
}

func getCacheAndBucketSizes(options *options.Options, backend string) (int, []int, []int) {
	bucketsSpecified := false
	// Use configured buckets or fall back to defaults.
	batchBuckets := defaultBatchBuckets
	if len(options.GoMLXOptions.BatchBuckets) > 0 {
		batchBuckets = options.GoMLXOptions.BatchBuckets
		bucketsSpecified = true
	}
	var sequenceBuckets []int
	if len(options.GoMLXOptions.SequenceBuckets) > 0 {
		sequenceBuckets = options.GoMLXOptions.SequenceBuckets
		bucketsSpecified = true
	} else {
		sequenceBuckets = defaultSequenceBuckets
	}

	// If using simpleGo, and user hasnt specified custom buckets, set max cache to unlimitted and disable bucketing
	if backend == "go" && !bucketsSpecified {
		return -1, []int{}, []int{}
	}

	maxCache := 512
	if bucketsSpecified {
		maxCache = max(len(batchBuckets), 1) * max(len(sequenceBuckets), 1)
	}
	return maxCache, batchBuckets, sequenceBuckets
}

func loadInputOutputMetaGoMLX(model onnx.Model) ([]InputOutputInfo, []InputOutputInfo, []shapes.Shape) {
	var inputs, outputs []InputOutputInfo

	inputNames, inputShapes := model.Inputs()
	for i, name := range inputNames {
		shape := inputShapes[i]
		dimensions := make([]int64, len(shape.Dimensions))
		for j, y := range shape.Dimensions {
			dimensions[j] = int64(y)
		}
		inputs = append(inputs, InputOutputInfo{
			Name:       name,
			Dimensions: dimensions,
			DataType:   dataTypeFromGoMLX(shape),
		})
	}

	outputNames, outputShapes := model.Outputs()
	for i, name := range outputNames {
		shape := outputShapes[i]
		dimensions := make([]int64, len(shape.Dimensions))
		for j, y := range shape.Dimensions {
			dimensions[j] = int64(y)
		}
		outputs = append(outputs, InputOutputInfo{
			Name:       name,
			Dimensions: dimensions,
			DataType:   dataTypeFromGoMLX(shape),
		})
	}
	return inputs, outputs, inputShapes
}

func dataTypeFromGoMLX(shape shapes.Shape) DataType {
	switch shape.DType.String() {
	case "Float32":
		return DataTypeFloat32
	case "Float64":
		return DataTypeFloat64
	case "Float16":
		return DataTypeFloat16
	case "Int64":
		return DataTypeInt64
	case "Int32":
		return DataTypeInt32
	case "Int8":
		return DataTypeInt8
	case "Uint8":
		return DataTypeUint8
	case "Bool":
		return DataTypeBool
	}
	return DataTypeUnknown
}

func dynamicAxesFromInputShapes(inputMeta []InputOutputInfo, inputShapes []shapes.Shape) [][]string {
	if len(inputMeta) != len(inputShapes) {
		return nil
	}
	// GoMLX's Go backend supports native dynamic shapes, but some operations used
	// by vision and audio models cannot yet build graphs with dynamic spatial or
	// sample axes. Keep those models on the concrete-shape path. Dynamic batch
	// and sequence axes in the common rank-1/rank-2 text inputs remain enabled.
	for inputIndex, shape := range inputShapes {
		if !shape.IsDynamic() {
			continue
		}
		if shape.Rank() > 2 || strings.EqualFold(inputMeta[inputIndex].Name, "input_values") || strings.EqualFold(inputMeta[inputIndex].Name, "input_features") {
			return nil
		}
	}

	axes := make([][]string, len(inputShapes))
	hasDynamicAxis := false
	for inputIndex, shape := range inputShapes {
		axes[inputIndex] = make([]string, shape.Rank())
		for axis, dimension := range shape.Dimensions {
			if dimension != shapes.DynamicDim {
				continue
			}
			hasDynamicAxis = true
			name := shape.AxisName(axis)
			if name == "" || shapes.IsGeneratedAxisName(name) {
				// Give unnamed or generated dimensions a stable name so they can
				// be reused across executions without matching other inputs.
				name = fmt.Sprintf("hugot_input_%d_axis_%d", inputIndex, axis)
			}
			axes[inputIndex][axis] = name
		}
	}
	if !hasDynamicAxis {
		return nil
	}
	return axes
}

func configureDynamicAxes(exec *mlmodel.Exec, backend compute.Backend, axes [][]string) bool {
	if len(axes) == 0 || backend.Capabilities().DynamicShapes != compute.DynamicShapesNative {
		return false
	}
	exec.WithDynamicAxes(axes...)
	return true
}

func createInputTensorsGoMLX(batch *PipelineBatch, model *Model, padBatchDimension bool, padSequenceDimension bool) error {
	var err error
	batchSize := batch.Size
	batch.PaddedBatchSize = 0
	if padBatchDimension {
		batchSize, err = shapeBucket(batchSize, model.GoMLXModel.BatchBuckets)
		if err != nil {
			return fmt.Errorf("batch size larger than max bucket, please adjust WithGoMLXBatchBuckets: %w", err)
		}
		batch.PaddedBatchSize = batchSize
	}
	maxSeqLength := batch.MaxSequenceLength
	if padSequenceDimension {
		maxSeqLength, err = shapeBucket(maxSeqLength, model.GoMLXModel.SequenceBuckets)
		if err != nil {
			return fmt.Errorf("sequence length larger than max bucket, please adjust WithGoMLXSequenceBuckets: %w", err)
		}
	}
	queryCount := max(batch.QueryCount, 1)

	// 1) prepare result containers - now we use all inputs, not filtering
	inputTensors := make([]*tensors.Tensor, len(model.InputsMeta))
	paddingMasks := make([][]bool, batch.Size)

	// 2) build each tensor
	for mi, meta := range model.InputsMeta {
		if strings.EqualFold(meta.Name, "input_features") {
			backing, dimensions, err := flattenAudioFeatures(batch.AudioFeatures, batch.Size)
			if err != nil {
				return err
			}
			if batchSize != batch.Size {
				paddingSize := 1
				for _, dimension := range dimensions[1:] {
					paddingSize *= int(dimension)
				}
				backing = append(backing, make([]float32, (batchSize-batch.Size)*paddingSize)...)
			}
			shape := make([]int, len(dimensions))
			for i, dimension := range dimensions {
				shape[i] = int(dimension)
			}
			shape[0] = batchSize
			inputTensors[mi] = tensors.FromFlatDataAndDimensions(backing, shape...)
			continue
		}
		if strings.EqualFold(meta.Name, "is_longer") {
			if len(batch.AudioIsLonger) != batch.Size {
				return fmt.Errorf("audio duration flags do not match batch size")
			}
			flags := append([]bool(nil), batch.AudioIsLonger...)
			if batchSize != batch.Size {
				flags = append(flags, make([]bool, batchSize-batch.Size)...)
			}
			shape := []int{batchSize}
			if len(meta.Dimensions) > 1 {
				shape = append(shape, 1)
			}
			inputTensors[mi] = tensors.FromFlatDataAndDimensions(flags, shape...)
			continue
		}
		if batch.SynthesizeEmptyMediaFeatures {
			if shape, ok := emptyMediaFeaturesShape(batch, meta); ok {
				if mi >= len(model.GoMLXModel.inputShapes) {
					return fmt.Errorf("missing GoMLX input shape for %s", meta.Name)
				}
				inputTensors[mi] = tensors.FromShape(shapes.Make(model.GoMLXModel.inputShapes[mi].DType, shape.ValuesInt()...))
				continue
			}
		}
		if isImageInput(meta.Name) {
			backing, dimensions, err := flattenImageValues(model, batch.Size, batch.ImageValues)
			if err != nil {
				return err
			}
			if batchSize != batch.Size {
				backing = append(backing, make([]float32, (batchSize-batch.Size)*int(dimensions[1])*int(dimensions[2])*int(dimensions[3]))...)
			}
			inputTensors[mi] = tensors.FromFlatDataAndDimensions(backing, batchSize, int(dimensions[1]), int(dimensions[2]), int(dimensions[3]))
			continue
		}
		textRank := len(meta.Dimensions)
		if textRank != 2 && textRank != 3 {
			return fmt.Errorf("unsupported text input rank %d for %s", textRank, meta.Name)
		}
		if textRank == 3 && batch.QueryCount == 0 {
			return fmt.Errorf("input %s requires a query dimension", meta.Name)
		}
		textBatchSize, textQueryCount := textTensorBatchCounts(textRank, batchSize, queryCount, batch.QueryCount > 0)
		backing := make([]int64, textBatchSize*textQueryCount*maxSeqLength)
		idx := 0
		isPaddedBatchRow := func(bi int) bool {
			return bi >= batch.Size && !(textRank == 2 && batch.QueryCount > 0)
		}
		switch meta.Name {
		case "input_ids":
			for bi := range textBatchSize {
				if isPaddedBatchRow(bi) {
					idx += textQueryCount * maxSeqLength
					continue
				}
				for qi := range textQueryCount {
					inputIndex := bi
					if textRank == 3 {
						inputIndex = qi
					}
					inp := batch.Input[inputIndex]
					maskRow := make([]bool, maxSeqLength)
					for pos := 0; pos < maxSeqLength; pos++ {
						if pos < len(inp.TokenIDs) {
							backing[idx] = int64(inp.TokenIDs[pos])
							maskRow[pos] = true
						}
						idx++
					}
					if bi < len(paddingMasks) && qi == 0 {
						paddingMasks[bi] = maskRow
					}
				}
			}
		case "token_type_ids":
			for bi := range textBatchSize {
				if isPaddedBatchRow(bi) {
					idx += textQueryCount * maxSeqLength
					continue
				}
				for qi := range textQueryCount {
					inputIndex := bi
					if textRank == 3 {
						inputIndex = qi
					}
					inp := batch.Input[inputIndex]
					for pos := range maxSeqLength {
						if pos < len(inp.TypeIDs) {
							backing[idx] = int64(inp.TypeIDs[pos])
						}
						idx++
					}
				}
			}
		case "attention_mask":
			for bi := range textBatchSize {
				if isPaddedBatchRow(bi) {
					idx += textQueryCount * maxSeqLength
					continue
				}
				for qi := range textQueryCount {
					inputIndex := bi
					if textRank == 3 {
						inputIndex = qi
					}
					inp := batch.Input[inputIndex]
					for pos := range maxSeqLength {
						if pos < len(inp.AttentionMask) {
							backing[idx] = int64(inp.AttentionMask[pos])
						}
						idx++
					}
				}
			}
		case "position_ids":
			for bi := range textBatchSize {
				for range textQueryCount {
					for pos := range maxSeqLength {
						if !isPaddedBatchRow(bi) {
							backing[idx] = int64(pos + 1)
						}
						idx++
					}
				}
			}
		default:
			return fmt.Errorf("unknown input meta name %s", meta.Name)
		}
		if textRank == 3 {
			inputTensors[mi] = tensors.FromFlatDataAndDimensions(backing, textBatchSize, textQueryCount, maxSeqLength)
		} else {
			inputTensors[mi] = tensors.FromFlatDataAndDimensions(backing, textBatchSize, maxSeqLength)
		}
	}

	// 3) assign and prepare cleanup
	batch.InputValues = inputTensors
	batch.PaddingMask = paddingMasks
	batch.DestroyInputs = func() error {
		var err error
		for _, t := range inputTensors {
			tensorErr := t.FinalizeAll()
			if err == nil {
				err = tensorErr
			}
		}
		return err
	}
	return nil
}

func runGoMLXSessionOnBatch(ctx context.Context, batch *PipelineBatch, p *BasePipeline) error {
	if p.SessionContext == nil {
		return errors.New("no session context")
	}
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-p.SessionContext.Done():
		return p.SessionContext.Err()
	default:
	}

	var outputTensors []*tensors.Tensor
	doneChannel := make(chan bool, 1)
	eg := errgroup.Group{}
	eg.Go(func() (err error) {
		defer func() {
			// C code does not support context, so cancelling a context and/or session will usually trigger a segfault(panic).
			// recover this here, so context can be cancelled gracefully and return an error.
			if r := recover(); r != nil {
				err = fmt.Errorf("recovered from panic: %v", r)
			}
			close(doneChannel)
		}()
		var execErr error
		outputTensors, execErr = p.Model.GoMLXModel.execute(func(exec *mlmodel.Exec) ([]*tensors.Tensor, error) {
			return exec.Exec(batch.InputValues.([]*tensors.Tensor))
		})
		return errors.Join(execErr, err)
	})

	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-p.SessionContext.Done():
		return p.SessionContext.Err()
	case <-doneChannel:
		if err := eg.Wait(); err != nil {
			return err
		}
	}

	var err error
	defer func() {
		for _, t := range outputTensors {
			err = errors.Join(t.FinalizeAll())
		}
	}()

	// Transfer output tensors from device (TPU/GPU) to local (CPU) memory immediately.
	//
	// Go's GC doesn't see the large device-side allocations, so it doesn't feel pressure
	// to reclaim tensor wrappers. By explicitly transferring to local memory and
	// invalidating device copies, we release TPU/GPU memory as soon as the computation
	// completes rather than waiting for eventual GC.
	for _, t := range outputTensors {
		t.MaterializeLocal()         // Copy data from device to local memory
		err = t.InvalidateOnDevice() // Free device memory immediately
		if err != nil {
			return err
		}
	}

	convertedOutput := make([]any, len(outputTensors))
	for i, t := range outputTensors {
		switch t.DType() {
		case dtypes.Float32:
			convertedOutput[i], err = reshapeGoMLXOutput[float32](t, p.Model.OutputsMeta[i], batch)
		case dtypes.Int64:
			convertedOutput[i], err = reshapeGoMLXOutput[int64](t, p.Model.OutputsMeta[i], batch)
		case dtypes.Int32:
			convertedOutput[i], err = reshapeGoMLXOutput[int32](t, p.Model.OutputsMeta[i], batch)
		default:
			return fmt.Errorf("output %q has unsupported data type %s", p.Model.OutputsMeta[i].Name, t.DType())
		}
		if err != nil {
			return err
		}
	}

	batch.OutputValues = convertedOutput
	return err
}

// reshapeGoMLXOutput preserves the output dtype and removes extra batch rows
// introduced by padding before reshaping the flat runtime buffer.
func reshapeGoMLXOutput[T float32 | int64 | int32](tensor *tensors.Tensor, meta InputOutputInfo, batch *PipelineBatch) (any, error) {
	var flat []T
	if err := tensors.ConstFlatData(tensor, func(data []T) { flat = data }); err != nil {
		return nil, err
	}
	if batch.PaddedBatchSize > batch.Size && len(flat) > 0 {
		rowSize := len(flat) / batch.PaddedBatchSize
		flat = flat[:batch.Size*rowSize]
	}
	// Metadata can contain dynamic dimensions. The concrete output shape gives
	// ReshapeOutput the correct sequence width for applying the padding mask.
	meta.Dimensions = make(Shape, tensor.Rank())
	for i, dim := range tensor.Shape().Dimensions {
		meta.Dimensions[i] = int64(dim)
	}
	return ReshapeOutput(flat, meta, batch.Size, batch.PaddingMask), nil
}

// shapeBucket quantizes input dimensions to coarse buckets to reduce JIT cache pressure.
//
// XLA compiles a separate program for each unique input shape.
//
// By default we use "two-bit" bucketing, which provides a good balance between
// padding overhead and JIT cache size (approx. 1.41x increase between buckets).
//
//	Two-bit buckets: 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, ...
//
// Trade-off: Slightly more padding waste for small inputs (e.g., batch=5 pads to 6),
// but dramatically fewer compiled programs in memory.
func shapeBucket(n int, buckets []int) (int, error) {
	if len(buckets) == 0 {
		return bucket.TwoBitBucketLen(n), nil
	}
	for _, b := range buckets {
		if n <= b {
			return b, nil
		}
	}
	return 0, fmt.Errorf("input shape %d exceeds maximum bucket size %v", n, buckets)
}

func (m *GoMLXModel) Save(w io.Writer) error {
	if err := m.OnnxModel.ScopeToONNX(m.Scope); err != nil {
		return err
	}
	err := m.OnnxModel.Write(w)
	if err != nil {
		return err
	}
	return nil
}

func createImageTensorsGoXLA(batch *PipelineBatch, model *Model, preprocessed [][][][]float32) error {
	if len(preprocessed) == 0 {
		return errors.New("no preprocessed images provided")
	}
	n, c, h, w := len(preprocessed), len(preprocessed[0]), len(preprocessed[0][0]), len(preprocessed[0][0][0])
	backing := make([]float32, n*c*h*w)
	idx := 0
	for i := range n {
		for ch := range c {
			for y := range h {
				for x := range w {
					backing[idx] = preprocessed[i][ch][y][x]
					idx++
				}
			}
		}
	}
	inputTensors := []*tensors.Tensor{tensors.FromFlatDataAndDimensions(backing, n, c, h, w)}

	// Optionally add pixel_mask as ones if required by model.
	if len(model.InputsMeta) > 1 {
		for _, meta := range model.InputsMeta {
			lower := strings.ToLower(meta.Name)
			if strings.Contains(lower, "mask") {
				// Infer mask dims
				var mh, mw int
				for _, d := range meta.Dimensions {
					if d > 1 && mh == 0 {
						mh = int(d)
						continue
					}
					if d > 1 {
						mw = int(d)
						break
					}
				}
				if mh == 0 || mw == 0 {
					mh, mw = h, w
				}
				// Default to 3D [n,H,W]; if meta has 4 dims, use [n,1,H,W]
				var maskTensor *tensors.Tensor
				if len(meta.Dimensions) == 4 {
					maskBacking := make([]int64, n*1*mh*mw)
					for i := range maskBacking {
						maskBacking[i] = 1
					}
					maskTensor = tensors.FromFlatDataAndDimensions(maskBacking, n, 1, mh, mw)
				} else {
					maskBacking := make([]int64, n*mh*mw)
					for i := range maskBacking {
						maskBacking[i] = 1
					}
					maskTensor = tensors.FromFlatDataAndDimensions(maskBacking, n, mh, mw)
				}
				inputTensors = append(inputTensors, maskTensor)
				break
			}
		}
	}
	batch.InputValues = inputTensors
	batch.DestroyInputs = func() error {
		var err error
		for _, input := range inputTensors {
			tensorErr := input.FinalizeAll()
			if tensorErr != nil {
				err = tensorErr
			}
		}
		return err
	}
	return nil
}

func createAudioTensorsGoMLX(batch *PipelineBatch, model *Model, samples [][]float32) error {
	if len(samples) == 0 || len(samples) != batch.Size {
		return errors.New("audio samples do not match batch size")
	}
	if len(model.InputsMeta) != 1 {
		return errors.New("audio models with multiple inputs are not supported")
	}
	dims := model.InputsMeta[0].Dimensions
	if len(dims) != 2 && len(dims) != 3 {
		return fmt.Errorf("unsupported audio input rank %d", len(dims))
	}
	maxSamples := 0
	for _, waveform := range samples {
		if len(waveform) > maxSamples {
			maxSamples = len(waveform)
		}
	}
	backing := make([]float32, len(samples)*maxSamples)
	for i, waveform := range samples {
		copy(backing[i*maxSamples:], waveform)
	}
	var tensor *tensors.Tensor
	if len(dims) == 3 {
		tensor = tensors.FromFlatDataAndDimensions(backing, len(samples), 1, maxSamples)
	} else {
		tensor = tensors.FromFlatDataAndDimensions(backing, len(samples), maxSamples)
	}
	batch.InputValues = []*tensors.Tensor{tensor}
	batch.DestroyInputs = tensor.FinalizeAll
	return nil
}

func createTabularTensorsGoMLX(batch *PipelineBatch, model *Model, features [][]float32) error {
	if len(features) != batch.Size {
		return fmt.Errorf("features batch size %d does not match PipelineBatch size %d", len(features), batch.Size)
	}
	if len(model.InputsMeta) < 1 {
		return fmt.Errorf("model has no input metadata")
	}
	// Assume first input is the tabular data.
	inMeta := model.InputsMeta[0]
	dims := []int64(inMeta.Dimensions)
	if len(dims) != 2 {
		return fmt.Errorf("expected 2D input shape for tabular model, got %d dims", len(dims))
	}
	featDim := int(dims[len(dims)-1])
	if featDim <= 0 {
		// dynamic feature dim: infer from first sample
		featDim = len(features[0])
	}
	// Validate feature lengths
	for i := range features {
		if len(features[i]) != featDim {
			return fmt.Errorf("input %d has %d features, expected %d", i, len(features[i]), featDim)
		}
	}

	backing := make([]float32, batch.Size*featDim)

	idx := 0
	for _, featVec := range features {
		for _, val := range featVec {
			backing[idx] = val
			idx++
		}
	}

	t := tensors.FromFlatDataAndDimensions(backing, batch.Size, featDim)
	inputTensors := []*tensors.Tensor{t}
	batch.InputValues = inputTensors
	batch.DestroyInputs = func() error {
		return t.FinalizeAll()
	}
	// No padding mask for tabular
	batch.PaddingMask = nil
	batch.MaxSequenceLength = 0
	return nil
}

// parseTransformedGraph reads the model's ONNX file, applies its graph transform, and parses the
// result.
func parseTransformedGraph(model *Model) (onnx.Model, error) {
	var onnxBytes []byte
	var err error
	if model.OnnxReader != nil {
		onnxBytes, err = io.ReadAll(model.OnnxReader)
	} else {
		onnxBytes, err = os.ReadFile(fileutil.PathJoinSafe(model.Path, model.OnnxPath))
	}
	if err != nil {
		return nil, err
	}
	graph := &protos.ModelProto{}
	if err = proto.Unmarshal(onnxBytes, graph); err != nil {
		return nil, fmt.Errorf("failed to read the ONNX graph: %w", err)
	}
	onnxBytes = nil // the parsed proto replaces it; let a large model's bytes be collected
	if err = model.graphTransform(model, graph); err != nil {
		return nil, err
	}
	if onnxBytes, err = proto.Marshal(graph); err != nil {
		return nil, fmt.Errorf("failed to write the transformed ONNX graph: %w", err)
	}
	parsed, err := parser.Parse(onnxBytes)
	if err != nil {
		return nil, err
	}
	if model.OnnxReader == nil {
		parsed = parsed.WithBaseDir(model.Path)
	}
	return parsed, nil
}
