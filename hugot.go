package hugot

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"reflect"
	"sync"

	"github.com/knights-analytics/hugot/backends"
	"github.com/knights-analytics/hugot/options"
	"github.com/knights-analytics/hugot/pipelines"
	"github.com/knights-analytics/hugot/util/fileutil"
)

// Session allows for the creation of new pipelines and holds the pipeline already created.
type Session struct {
	sessionContext       context.Context
	pipelines            map[string]backends.Pipeline
	models               map[string]*backends.Model
	modelLocks           map[string]*sync.Mutex
	pipelineLocks        map[string]*sync.Mutex
	options              *options.Options
	environmentDestroy   func() error
	cancelSessionContext context.CancelFunc
	modelLocksMu         sync.Mutex
	pipelineLocksMu      sync.Mutex
	destroyMu            sync.Mutex
	registryMu           sync.RWMutex
}

func (s *Session) GetModels() map[string]*backends.Model {
	s.registryMu.RLock()
	defer s.registryMu.RUnlock()
	models := make(map[string]*backends.Model, len(s.models))
	maps.Copy(models, s.models)
	return models
}

func (s *Session) getModelLock(modelID string) *sync.Mutex {
	s.modelLocksMu.Lock()
	defer s.modelLocksMu.Unlock()

	if lock, ok := s.modelLocks[modelID]; ok {
		return lock
	}

	lock := &sync.Mutex{}
	s.modelLocks[modelID] = lock
	return lock
}

func (s *Session) removeModelLock(modelID string) {
	s.modelLocksMu.Lock()
	delete(s.modelLocks, modelID)
	s.modelLocksMu.Unlock()
}

func (s *Session) getPipelineLock(name string) *sync.Mutex {
	s.pipelineLocksMu.Lock()
	defer s.pipelineLocksMu.Unlock()

	if lock, ok := s.pipelineLocks[name]; ok {
		return lock
	}

	lock := &sync.Mutex{}
	s.pipelineLocks[name] = lock
	return lock
}

func newSession(ctx context.Context, backend options.Backend, opts ...options.WithOption) (*Session, error) {
	parsedOptions := options.Defaults()
	parsedOptions.Backend = backend
	if !backend.Valid() {
		return nil, fmt.Errorf("runtime %q is not supported", backend)
	}
	// Collect options into a struct, so they can be applied in the correct order later
	if backend == "XLA" {
		parsedOptions.GoMLXOptions.XLA = true
	}
	for _, option := range opts {
		err := option(parsedOptions)
		if err != nil {
			return nil, err
		}
	}

	ctx = fileutil.WithFileSystem(ctx, parsedOptions.FileSystem)
	sessionContext, cancelSessionContext := context.WithCancel(ctx)

	session := &Session{
		pipelines:     map[string]backends.Pipeline{},
		models:        map[string]*backends.Model{},
		modelLocks:    map[string]*sync.Mutex{},
		pipelineLocks: map[string]*sync.Mutex{},
		options:       parsedOptions,
		environmentDestroy: func() error {
			return nil
		},
		sessionContext:       sessionContext,
		cancelSessionContext: cancelSessionContext,
	}

	return session, nil
}

// pipelineConstructor builds a pipeline of some concrete type from an untyped config.
type pipelineConstructor func(ctx context.Context, config any, model *backends.Model) (backends.Pipeline, error)

// pipelineConstructors maps each concrete pipeline type to the constructor that builds it.
// To support a new pipeline type, register it once in the init() below instead of extending
// a set of parallel type switches.
var pipelineConstructors = map[reflect.Type]pipelineConstructor{}

// registerPipeline adapts a typed pipeline constructor into the untyped registry entry, keyed
// by the pipeline's concrete type.
func registerPipeline[T backends.Pipeline](construct func(context.Context, backends.PipelineConfig[T], *backends.Model) (T, error)) {
	var zero T
	pipelineConstructors[reflect.TypeOf(zero)] = func(ctx context.Context, config any, model *backends.Model) (backends.Pipeline, error) {
		typedConfig, ok := config.(backends.PipelineConfig[T])
		if !ok {
			return nil, fmt.Errorf("invalid config type %T for pipeline %T", config, zero)
		}
		return construct(ctx, typedConfig, model)
	}
}

func init() {
	registerPipeline(pipelines.NewTokenClassificationPipeline)
	registerPipeline(pipelines.NewTextClassificationPipeline)
	registerPipeline(pipelines.NewFeatureExtractionPipeline)
	registerPipeline(pipelines.NewZeroShotClassificationPipeline)
	registerPipeline(pipelines.NewCrossEncoderPipeline)
	registerPipeline(pipelines.NewImageClassificationPipeline)
	registerPipeline(pipelines.NewObjectDetectionPipeline)
	registerPipeline(pipelines.NewTextGenerationPipeline)
	registerPipeline(pipelines.NewTabularPipeline)
	registerPipeline(pipelines.NewFillMaskPipeline)
	registerPipeline(pipelines.NewImageFeatureExtractionPipeline)
	registerPipeline(pipelines.NewImageSegmentationPipeline)
	registerPipeline(pipelines.NewDepthEstimationPipeline)
	registerPipeline(pipelines.NewAudioClassificationPipeline)
	registerPipeline(pipelines.NewBackgroundRemovalPipeline)
	registerPipeline(pipelines.NewZeroShotImageClassificationPipeline)
	registerPipeline(pipelines.NewAutomaticSpeechRecognitionPipeline)
	registerPipeline(pipelines.NewImageTextToTextPipeline)
	registerPipeline(pipelines.NewZeroShotObjectDetectionPipeline)
	registerPipeline(pipelines.NewGroundedObjectDetectionPipeline)
	registerPipeline(pipelines.NewMaskGenerationPipeline)
	registerPipeline(pipelines.NewZeroShotAudioClassificationPipeline)
	registerPipeline(pipelines.NewDocumentQuestionAnsweringPipeline)
	registerPipeline(pipelines.NewAddressParsePipeline)
	registerPipeline(pipelines.NewTableQuestionAnsweringPipeline)
	registerPipeline(pipelines.NewTextToAudioPipeline)
	registerPipeline(pipelines.NewVideoClassificationPipeline)
	registerPipeline(pipelines.NewKeypointMatchingPipeline)
	registerPipeline(pipelines.NewAnyToAnyPipeline)
	registerPipeline(pipelines.NewDecisionPipeline)
	registerPipeline(pipelines.NewGLiNERPipeline)
}

type (
	VideoClassificationConfig         = backends.PipelineConfig[*pipelines.VideoClassificationPipeline]
	VideoClassificationOption         = backends.PipelineOption[*pipelines.VideoClassificationPipeline]
	KeypointMatchingConfig            = backends.PipelineConfig[*pipelines.KeypointMatchingPipeline]
	KeypointMatchingOption            = backends.PipelineOption[*pipelines.KeypointMatchingPipeline]
	AnyToAnyConfig                    = backends.PipelineConfig[*pipelines.AnyToAnyPipeline]
	AnyToAnyOption                    = backends.PipelineOption[*pipelines.AnyToAnyPipeline]
	FeatureExtractionConfig           = backends.PipelineConfig[*pipelines.FeatureExtractionPipeline]
	FeatureExtractionOption           = backends.PipelineOption[*pipelines.FeatureExtractionPipeline]
	TextClassificationConfig          = backends.PipelineConfig[*pipelines.TextClassificationPipeline]
	TextClassificationOption          = backends.PipelineOption[*pipelines.TextClassificationPipeline]
	ZeroShotClassificationConfig      = backends.PipelineConfig[*pipelines.ZeroShotClassificationPipeline]
	ZeroShotClassificationOption      = backends.PipelineOption[*pipelines.ZeroShotClassificationPipeline]
	TokenClassificationConfig         = backends.PipelineConfig[*pipelines.TokenClassificationPipeline]
	TokenClassificationOption         = backends.PipelineOption[*pipelines.TokenClassificationPipeline]
	GLiNERConfig                      = backends.PipelineConfig[*pipelines.GLiNERPipeline]
	GLiNEROption                      = backends.PipelineOption[*pipelines.GLiNERPipeline]
	CrossEncoderConfig                = backends.PipelineConfig[*pipelines.CrossEncoderPipeline]
	CrossEncoderOption                = backends.PipelineOption[*pipelines.CrossEncoderPipeline]
	ImageClassificationConfig         = backends.PipelineConfig[*pipelines.ImageClassificationPipeline]
	ImageClassificationOption         = backends.PipelineOption[*pipelines.ImageClassificationPipeline]
	ObjectDetectionConfig             = backends.PipelineConfig[*pipelines.ObjectDetectionPipeline]
	ObjectDetectionOption             = backends.PipelineOption[*pipelines.ObjectDetectionPipeline]
	TextGenerationConfig              = backends.PipelineConfig[*pipelines.TextGenerationPipeline]
	TextGenerationOption              = backends.PipelineOption[*pipelines.TextGenerationPipeline]
	TabularConfig                     = backends.PipelineConfig[*pipelines.TabularPipeline]
	TabularOption                     = backends.PipelineOption[*pipelines.TabularPipeline]
	FillMaskConfig                    = backends.PipelineConfig[*pipelines.FillMaskPipeline]
	FillMaskOption                    = backends.PipelineOption[*pipelines.FillMaskPipeline]
	ImageFeatureExtractionConfig      = backends.PipelineConfig[*pipelines.ImageFeatureExtractionPipeline]
	ImageFeatureExtractionOption      = backends.PipelineOption[*pipelines.ImageFeatureExtractionPipeline]
	ImageSegmentationConfig           = backends.PipelineConfig[*pipelines.ImageSegmentationPipeline]
	ImageSegmentationOption           = backends.PipelineOption[*pipelines.ImageSegmentationPipeline]
	DepthEstimationConfig             = backends.PipelineConfig[*pipelines.DepthEstimationPipeline]
	DepthEstimationOption             = backends.PipelineOption[*pipelines.DepthEstimationPipeline]
	AudioClassificationConfig         = backends.PipelineConfig[*pipelines.AudioClassificationPipeline]
	AudioClassificationOption         = backends.PipelineOption[*pipelines.AudioClassificationPipeline]
	BackgroundRemovalConfig           = backends.PipelineConfig[*pipelines.BackgroundRemovalPipeline]
	BackgroundRemovalOption           = backends.PipelineOption[*pipelines.BackgroundRemovalPipeline]
	ZeroShotImageClassificationConfig = backends.PipelineConfig[*pipelines.ZeroShotImageClassificationPipeline]
	ZeroShotImageClassificationOption = backends.PipelineOption[*pipelines.ZeroShotImageClassificationPipeline]
	AutomaticSpeechRecognitionConfig  = backends.PipelineConfig[*pipelines.AutomaticSpeechRecognitionPipeline]
	AutomaticSpeechRecognitionOption  = backends.PipelineOption[*pipelines.AutomaticSpeechRecognitionPipeline]
	ImageTextToTextConfig             = backends.PipelineConfig[*pipelines.ImageTextToTextPipeline]
	ImageTextToTextOption             = backends.PipelineOption[*pipelines.ImageTextToTextPipeline]
	ZeroShotObjectDetectionConfig     = backends.PipelineConfig[*pipelines.ZeroShotObjectDetectionPipeline]
	ZeroShotObjectDetectionOption     = backends.PipelineOption[*pipelines.ZeroShotObjectDetectionPipeline]
	GroundedObjectDetectionConfig     = backends.PipelineConfig[*pipelines.GroundedObjectDetectionPipeline]
	GroundedObjectDetectionOption     = backends.PipelineOption[*pipelines.GroundedObjectDetectionPipeline]
	MaskGenerationConfig              = backends.PipelineConfig[*pipelines.MaskGenerationPipeline]
	MaskGenerationOption              = backends.PipelineOption[*pipelines.MaskGenerationPipeline]
	DecisionConfig                    = backends.PipelineConfig[*pipelines.DecisionPipeline]
	DecisionOption                    = backends.PipelineOption[*pipelines.DecisionPipeline]
	ZeroShotAudioClassificationConfig = backends.PipelineConfig[*pipelines.ZeroShotAudioClassificationPipeline]
	ZeroShotAudioClassificationOption = backends.PipelineOption[*pipelines.ZeroShotAudioClassificationPipeline]
	DocumentQuestionAnsweringConfig   = backends.PipelineConfig[*pipelines.DocumentQuestionAnsweringPipeline]
	DocumentQuestionAnsweringOption   = backends.PipelineOption[*pipelines.DocumentQuestionAnsweringPipeline]
	AddressParseConfig                = backends.PipelineConfig[*pipelines.AddressParsePipeline]
	AddressParseOption                = backends.PipelineOption[*pipelines.AddressParsePipeline]
	AddressParsePreprocessor          = pipelines.AddressParsePreprocessor
	TableQuestionAnsweringConfig      = backends.PipelineConfig[*pipelines.TableQuestionAnsweringPipeline]
	TableQuestionAnsweringOption      = backends.PipelineOption[*pipelines.TableQuestionAnsweringPipeline]
	TextToSpeechConfig                = backends.PipelineConfig[*pipelines.TextToSpeechPipeline]
	TextToSpeechOption                = backends.PipelineOption[*pipelines.TextToSpeechPipeline]
	TextToAudioConfig                 = backends.PipelineConfig[*pipelines.TextToAudioPipeline]
	TextToAudioOption                 = backends.PipelineOption[*pipelines.TextToAudioPipeline]
)

// WithAddressParseHyphenSplit enables AddressParse's leading unit/street-number
// hyphen split, for example "3-305 Main Street" -> "3 305 Main Street".
func WithAddressParseHyphenSplit() AddressParseOption {
	return pipelines.WithAddressParseHyphenSplit()
}

// WithAddressParseBatchSize limits addresses processed in one inference batch.
func WithAddressParseBatchSize(size int) AddressParseOption {
	return pipelines.WithAddressParseBatchSize(size)
}

// WithAddressParseProbabilities controls whether word scores are included.
func WithAddressParseProbabilities(enabled bool) AddressParseOption {
	return pipelines.WithAddressParseProbabilities(enabled)
}

// WithAddressParseProbabilityRounding rounds included word scores. Use -1 to
// disable rounding.
func WithAddressParseProbabilityRounding(digits int) AddressParseOption {
	return pipelines.WithAddressParseProbabilityRounding(digits)
}

// WithAddressParsePreprocessors applies custom address transformations in order.
func WithAddressParsePreprocessors(processors ...AddressParsePreprocessor) AddressParseOption {
	return pipelines.WithAddressParsePreprocessors(processors...)
}

// WithAddressParseManifestFilename selects a manifest relative to the model directory.
func WithAddressParseManifestFilename(filename string) AddressParseOption {
	return pipelines.WithAddressParseManifestFilename(filename)
}

// NewPipeline can be used to create a new pipeline of type T. The initialised pipeline will be returned and it
// will also be stored in the session object so that all created pipelines can be destroyed with session.Destroy()
// at once.
//
// Deprecated: use [Session.NewPipeline] instead. This function is retained for backwards
// compatibility and will be removed in a future major release.
func NewPipeline[T backends.Pipeline](s *Session, pipelineConfig backends.PipelineConfig[T]) (T, error) {
	return s.NewPipeline(pipelineConfig)
}

// NewPipeline creates a new pipeline of type T. The initialised pipeline is returned and is also
// stored in the session, so that all created pipelines can be destroyed together with
// [Session.Destroy].
//
// T is inferred from pipelineConfig, so no explicit type argument is needed:
//
//	pipeline, err := session.NewPipeline(config)
func (s *Session) NewPipeline[T backends.Pipeline](pipelineConfig backends.PipelineConfig[T]) (T, error) {
	var pipeline T
	if pipelineConfig.Name == "" {
		return pipeline, errors.New("a name for the pipeline is required")
	}

	pipelineLock := s.getPipelineLock(pipelineConfig.Name)
	pipelineLock.Lock()
	defer pipelineLock.Unlock()

	s.registryMu.RLock()
	_, exists := s.pipelines[pipelineConfig.Name]
	s.registryMu.RUnlock()
	if exists {
		return pipeline, fmt.Errorf("pipeline %s has already been initialised", pipelineConfig.Name)
	}

	constructor, ok := pipelineConstructors[reflect.TypeOf(pipeline)]
	if !ok {
		return pipeline, fmt.Errorf("pipeline type not supported: %T", pipeline)
	}

	loading, err := resolvePipelineModelLoading(pipeline, pipelineConfig.ModelLoading, pipelineConfig.OnnxFilename)
	if err != nil {
		return pipeline, err
	}
	// Load model if it has not been loaded already. Runtime paths must not share a cache entry.
	modelID := pipelineModelCacheID(pipelineConfig.ModelPath, pipelineConfig.OnnxFilename, loading)
	modelLock := s.getModelLock(modelID)
	modelLock.Lock()
	defer modelLock.Unlock()

	s.registryMu.RLock()
	model, ok := s.models[modelID]
	s.registryMu.RUnlock()
	if !ok {
		var err error
		model, err = backends.LoadModel(s.sessionContext, pipelineConfig.ModelPath, pipelineConfig.OnnxFilename, s.options, loading == backends.ModelLoadingGenAI)
		if err != nil {
			return pipeline, err
		}
		model.ID = modelID
		s.registryMu.Lock()
		s.models[modelID] = model
		s.registryMu.Unlock()
	}

	created, err := constructor(s.sessionContext, pipelineConfig, model)
	if err != nil {
		return pipeline, err
	}

	name := pipelineConfig.Name
	s.registryMu.Lock()
	model.Pipelines[name] = created
	s.pipelines[name] = created
	s.registryMu.Unlock()

	return created.(T), nil
}

func resolvePipelineModelLoading(pipeline backends.Pipeline, loading backends.ModelLoading, filename string) (backends.ModelLoading, error) {
	if loading == backends.ModelLoadingDefault || loading == "default" {
		loading = backends.ModelLoadingONNX
		if pipeline.IsGenerative() {
			loading = backends.ModelLoadingGenAI
		}
	}
	switch loading {
	case backends.ModelLoadingONNX:
		if pipeline.IsGenerative() {
			if _, ok := pipeline.(*pipelines.AnyToAnyPipeline); !ok {
				return "", fmt.Errorf("pipeline %T does not support ordinary ONNX loading", pipeline)
			}
		}
	case backends.ModelLoadingGenAI:
		if !pipelineSupportsGenerativeModelLoading(pipeline) {
			return "", fmt.Errorf("pipeline %T does not support GenAI loading", pipeline)
		}
		if filename != "" {
			return "", errors.New("GenAI loading uses genai_config.json and does not accept an ONNX filename")
		}
	default:
		return "", fmt.Errorf("unsupported model loading mode %q", loading)
	}
	return loading, nil
}

func pipelineSupportsGenerativeModelLoading(pipeline backends.Pipeline) bool {
	if pipeline.IsGenerative() {
		return true
	}
	support, ok := pipeline.(interface{ SupportsGenerativeModelLoading() bool })
	return ok && support.SupportsGenerativeModelLoading()
}

func pipelineModelCacheID(path, filename string, loading backends.ModelLoading) string {
	return fmt.Sprintf("%q:%q:%s", path, filename, loading)
}

// initializePipeline constructs a pipeline of type T from its config using the registered
// constructor, without storing it in a Session. Used by flows (e.g. training) that manage the
// pipeline lifecycle themselves.
func initializePipeline[T backends.Pipeline](sessionContext context.Context, config backends.PipelineConfig[T], model *backends.Model) (T, string, error) {
	var zero T
	constructor, ok := pipelineConstructors[reflect.TypeOf(zero)]
	if !ok {
		return zero, "", fmt.Errorf("pipeline type not supported: %T", zero)
	}
	created, err := constructor(sessionContext, config, model)
	if err != nil {
		return zero, "", err
	}
	return created.(T), config.Name, nil
}

// GetPipeline can be used to retrieve a pipeline of type T with the given name from the session.
//
// Deprecated: use [Session.GetPipeline] instead. This function is retained for backwards
// compatibility and will be removed in a future major release.
func GetPipeline[T backends.Pipeline](s *Session, name string) (T, error) {
	return s.GetPipeline[T](name)
}

// GetPipeline retrieves the pipeline of type T with the given name from the session.
//
// example: pipeline, err := session.GetPipeline[*pipelines.TokenClassificationPipeline]("name")
func (s *Session) GetPipeline[T backends.Pipeline](name string) (T, error) {
	var zero T
	s.registryMu.RLock()
	defer s.registryMu.RUnlock()
	p, ok := s.pipelines[name]
	if !ok {
		return zero, &pipelineNotFoundError{pipelineName: name}
	}
	typed, ok := p.(T)
	if !ok {
		return zero, fmt.Errorf("pipeline %s is not of the requested type %T", name, zero)
	}
	return typed, nil
}

// GetPipelines returns all pipelines of type T currently held by the session, keyed by name.
//
// Deprecated: use [Session.GetPipelines] instead. This function is retained for backwards
// compatibility and will be removed in a future major release.
func GetPipelines[T backends.Pipeline](s *Session) (map[string]T, error) {
	return s.GetPipelines[T]()
}

// GetPipelines returns all pipelines of type T currently held by the session, keyed by name.
//
//	example: pipelines, err := session.GetPipelines[*pipelines.TokenClassificationPipeline]()
func (s *Session) GetPipelines[T backends.Pipeline]() (map[string]T, error) {
	s.registryMu.RLock()
	defer s.registryMu.RUnlock()
	result := map[string]T{}
	for name, p := range s.pipelines {
		if typed, ok := p.(T); ok {
			result[name] = typed
		}
	}
	return result, nil
}

// ClosePipeline removes the pipeline with the given name from the session, tearing down the
// underlying model when no other pipeline depends on it.
//
// Deprecated: use [Session.ClosePipeline] instead. This function is retained for backwards
// compatibility and will be removed in a future major release.
func ClosePipeline[_ backends.Pipeline](s *Session, name string) error {
	return s.ClosePipeline(name)
}

// ClosePipeline removes the pipeline with the given name from the session, tearing down the
// underlying model when no other pipeline depends on it. Closing a name that is not registered is
// a no-op and returns nil.
//
//	err := session.ClosePipeline("name")
func (s *Session) ClosePipeline(name string) error {
	s.registryMu.Lock()
	defer s.registryMu.Unlock()
	p, ok := s.pipelines[name]
	if !ok {
		return nil
	}

	model := p.GetModel()
	delete(s.pipelines, name)
	delete(model.Pipelines, name)
	if len(model.Pipelines) == 0 {
		delete(s.models, model.ID)
		s.removeModelLock(model.ID)
		return model.Close()
	}
	return nil
}

type pipelineNotFoundError struct {
	pipelineName string
}

func (e *pipelineNotFoundError) Error() string {
	return fmt.Sprintf("Pipeline with name %s not found", e.pipelineName)
}

// GetStatistics returns runtime statistics for all initialized pipelines for profiling purposes. We currently record for each pipeline:
// the total runtime of the tokenization step
// the number of batch calls to the tokenization step
// the average time per tokenization batch call
// the total runtime of the inference (i.e. onnxruntime) step
// the number of batch calls to the onnxruntime inference
// the average time per onnxruntime inference batch call.
func (s *Session) GetStatistics() map[string]backends.PipelineStatistics {
	s.registryMu.RLock()
	defer s.registryMu.RUnlock()
	statistics := map[string]backends.PipelineStatistics{}
	for name, p := range s.pipelines {
		statistics[name] = p.GetStatistics()
	}
	return statistics
}

// PrintStatistics prints runtime statistics for all initialized pipelines to stdout.
func (s *Session) PrintStatistics() {
	statistics := s.GetStatistics()
	for pipelineName, v := range statistics {
		fmt.Printf("Statistics for pipeline %s:\n", pipelineName)
		v.Print()
	}
}

// Destroy deletes the hugot session and onnxruntime environment and all initialized pipelines, freeing memory.
// A hugot session should be destroyed when not neeeded any more, preferably with a defer() call.
func (s *Session) Destroy() error {
	s.destroyMu.Lock()
	defer s.destroyMu.Unlock()
	if s.sessionContext == nil && s.options == nil {
		return nil
	}
	var err error
	s.registryMu.Lock()
	for _, model := range s.models {
		err = errors.Join(err, model.Close())
	}
	s.models = nil
	s.pipelines = nil
	s.registryMu.Unlock()

	if s.options != nil {
		if s.options.BackendOptions != nil {
			err = errors.Join(err, s.options.BackendOptions.Destroy())
		}
		s.options.BackendOptions = nil
		s.options = nil
	}

	if s.environmentDestroy != nil {
		err = errors.Join(err, s.environmentDestroy())
		s.environmentDestroy = nil
	}

	if s.cancelSessionContext != nil {
		s.cancelSessionContext()
		s.cancelSessionContext = nil
		s.sessionContext = nil
	}

	return err
}
