package pipelines

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"github.com/knights-analytics/hugot/backends"
	"github.com/knights-analytics/hugot/util/safeconv"
	"github.com/knights-analytics/hugot/util/vectorutil"
)

// TokenClassificationPipeline is a go version of huggingface tokenClassificationPipeline.
// https://github.com/huggingface/transformers/blob/main/src/transformers/pipelines/token_classification.py
type TokenClassificationPipeline struct {
	*backends.BasePipeline
	IDLabelMap          map[int]string
	AggregationStrategy string
	UnknownToken        string
	IgnoreLabels        []string
	SplitWords          bool
	// WordSplitter, when set, splits each Run input into the words the model labels. See
	// [WithWordSplitter].
	WordSplitter WordSplitter
}

// WordSplitter splits a raw input into the words a token classification model labels, one tag per
// word. Models fine-tuned on custom word boundaries (for example "Row7" split into "Row" and "7") need
// the same split at inference, or the model sees inputs it was not trained on and labels words
// that do not line up with the training tags.
type WordSplitter func(text string) []string
type Entity struct {
	Entity    string
	Word      string
	Scores    []float32
	TokenIDs  []uint32
	Index     int
	Start     uint
	End       uint
	Score     float32
	IsSubword bool
}
type TokenClassificationOutput struct {
	Entities [][]Entity
}

func (t *TokenClassificationOutput) GetOutput() []any {
	out := make([]any, len(t.Entities))
	for i, entity := range t.Entities {
		out[i] = any(entity)
	}
	return out
}

// options

// WithSimpleAggregation sets the aggregation strategy for the token labels to simple
// It reproduces simple aggregation from the huggingface implementation.
func WithSimpleAggregation() backends.PipelineOption[*TokenClassificationPipeline] {
	return func(pipeline *TokenClassificationPipeline) error {
		pipeline.AggregationStrategy = "SIMPLE"
		return nil
	}
}

// WithAverageAggregation sets the aggregation strategy for the token labels to average
// It reproduces simple aggregation from the huggingface implementation.
func WithAverageAggregation() backends.PipelineOption[*TokenClassificationPipeline] {
	return func(pipeline *TokenClassificationPipeline) error {
		pipeline.AggregationStrategy = "AVERAGE"
		return nil
	}
}

// WithMaxAggregation sets the aggregation strategy for the token labels to Max
// It reproduces max aggregation from the huggingface implementation.
func WithMaxAggregation() backends.PipelineOption[*TokenClassificationPipeline] {
	return func(pipeline *TokenClassificationPipeline) error {
		pipeline.AggregationStrategy = "MAX"
		return nil
	}
}

// WithFirstAggregation sets the aggregation strategy for the token labels to first
// It reproduces first aggregation from the huggingface implementation.
func WithFirstAggregation() backends.PipelineOption[*TokenClassificationPipeline] {
	return func(pipeline *TokenClassificationPipeline) error {
		pipeline.AggregationStrategy = "FIRST"
		return nil
	}
}

// WithoutAggregation returns the token labels.
func WithoutAggregation() backends.PipelineOption[*TokenClassificationPipeline] {
	return func(pipeline *TokenClassificationPipeline) error {
		pipeline.AggregationStrategy = "NONE"
		return nil
	}
}

func WithIgnoreLabels(ignoreLabels []string) backends.PipelineOption[*TokenClassificationPipeline] {
	return func(pipeline *TokenClassificationPipeline) error {
		pipeline.IgnoreLabels = ignoreLabels
		return nil
	}
}

// WithSplitWords enables word-level alignment like Hugging Face's is_split_into_words.
func WithSplitWords() backends.PipelineOption[*TokenClassificationPipeline] {
	return func(pipeline *TokenClassificationPipeline) error {
		pipeline.SplitWords = true
		return nil
	}
}

// WithWordSplitter splits every input with splitter before labelling it, and implies
// [WithSplitWords]: Run labels the words the splitter returns, exactly as RunWords would label the
// same words.
//
// Give the trainer the same option (TrainerConfig.PipelineOptions) and write the training examples
// as raw text: the token classification dataset then splits them with this splitter too, so
// training and inference cannot split differently. A splitter is code, not part of the saved
// model, so it must be passed again wherever the fine-tuned model is loaded.
func WithWordSplitter(splitter WordSplitter) backends.PipelineOption[*TokenClassificationPipeline] {
	return func(pipeline *TokenClassificationPipeline) error {
		if splitter == nil {
			return errors.New("word splitter must not be nil")
		}
		pipeline.WordSplitter = splitter
		pipeline.SplitWords = true
		return nil
	}
}

// SplitText splits text into words with the pipeline's word splitter.
func (p *TokenClassificationPipeline) SplitText(text string) ([]string, error) {
	if p.WordSplitter == nil {
		return nil, errors.New("the pipeline has no word splitter; set one with WithWordSplitter")
	}
	return p.WordSplitter(text), nil
}

// NewTokenClassificationPipeline Initializes a feature extraction pipeline.
func NewTokenClassificationPipeline(sessionContext context.Context, config backends.PipelineConfig[*TokenClassificationPipeline], model *backends.Model) (*TokenClassificationPipeline, error) {
	defaultPipeline := backends.NewBasePipeline(sessionContext, config, model)
	var err error
	pipeline := &TokenClassificationPipeline{BasePipeline: defaultPipeline}
	for _, o := range config.Options {
		err = o(pipeline)
		if err != nil {
			return nil, err
		}
	}
	// Id label map
	pipeline.IDLabelMap = model.IDLabelMap
	pipeline.UnknownToken = model.UnknownToken
	// default strategies if not set
	if pipeline.AggregationStrategy == "" {
		pipeline.AggregationStrategy = "SIMPLE"
	}
	if len(pipeline.IgnoreLabels) == 0 {
		pipeline.IgnoreLabels = []string{"O"}
	}
	// Additional options needed for postprocessing
	err = backends.AllInputTokens(pipeline.BasePipeline)
	if err != nil {
		return nil, err
	}
	err = pipeline.Validate()
	if err != nil {
		return nil, err
	}
	return pipeline, nil
}

// INTERFACE IMPLEMENTATION

func (p *TokenClassificationPipeline) IsGenerative() bool {
	return false
}

func (p *TokenClassificationPipeline) GetModel() *backends.Model {
	return p.Model
}

// GetMetadata returns metadata information about the pipeline, in particular:
// OutputInfo: names and dimensions of the output layer used for token classification.
func (p *TokenClassificationPipeline) GetMetadata() backends.PipelineMetadata {
	return backends.PipelineMetadata{
		OutputsInfo: []backends.OutputInfo{
			{
				Name:       p.Model.OutputsMeta[0].Name,
				Dimensions: p.Model.OutputsMeta[0].Dimensions,
			},
		},
	}
}

// GetStatistics returns the runtime statistics for the pipeline.
func (p *TokenClassificationPipeline) GetStatistics() backends.PipelineStatistics {
	statistics := backends.PipelineStatistics{}
	if p.TokenizerTimings != nil {
		statistics.ComputeTokenizerStatistics(p.TokenizerTimings)
	}
	statistics.ComputeOnnxStatistics(p.ONNXTimings)
	return statistics
}

// Validate checks that the pipeline is valid.
func (p *TokenClassificationPipeline) Validate() error {
	var validationErrors []error
	if p.Model.Tokenizer == nil {
		validationErrors = append(validationErrors, fmt.Errorf("token classification pipeline requires a tokenizer"))
	}
	outputDim := p.Model.OutputsMeta[0].Dimensions
	if len(outputDim) != 3 {
		validationErrors = append(validationErrors,
			fmt.Errorf("output for token classification must be three dimensional (input, sequence, logits)"))
	}
	if outputDim[len(outputDim)-1] == -1 {
		validationErrors = append(validationErrors,
			fmt.Errorf("logit dimension cannot be dynamic"))
	}
	if len(p.IDLabelMap) <= 0 {
		validationErrors = append(validationErrors, fmt.Errorf("p configuration invalid: length of id2label map for token classification p must be greater than zero"))
	}
	return errors.Join(validationErrors...)
}

// preprocess tokenizes the input strings.
func (p *TokenClassificationPipeline) preprocess(batch *backends.PipelineBatch, inputs []string) error {
	if p.SplitWords {
		if p.WordSplitter == nil {
			return fmt.Errorf("split-words enabled: use RunWords/PreprocessWords for [][]string inputs, or set a word splitter with WithWordSplitter")
		}
		words := make([][]string, len(inputs))
		for i, input := range inputs {
			words[i] = p.WordSplitter(input)
		}
		return p.preprocessWords(batch, words)
	}
	start := time.Now()
	backends.TokenizeInputs(batch, p.Model.Tokenizer, inputs)
	atomic.AddUint64(&p.TokenizerTimings.NumCalls, 1)
	atomic.AddUint64(&p.TokenizerTimings.TotalNS, safeconv.DurationToU64(time.Since(start)))
	err := backends.CreateInputTensors(batch, p.Model)
	return err
}

// preprocessWords tokenizes pre-split words and maps tokens to word IDs via offsets.
func (p *TokenClassificationPipeline) preprocessWords(batch *backends.PipelineBatch, inputs [][]string) error {
	start := time.Now()
	// Join words with single spaces to simulate pretokenized behavior
	joined := make([]string, len(inputs))
	wordBoundaries := make([][][2]uint, len(inputs))
	// local helper to convert non-negative int to uint safely
	toUintNonNeg := func(i int) uint {
		if i < 0 {
			return 0
		}
		return uint(i)
	}
	for i, words := range inputs {
		joined[i] = strings.Join(words, " ")
		// compute boundaries in joined string
		var boundaries [][2]uint
		pos := 0
		for wIdx, w := range words {
			startPos := pos
			endPos := pos + len(w)
			// clamp to non-negative and convert safely to uint
			// ensure non-negative before converting to uint
			if startPos < 0 {
				startPos = 0
			}
			if endPos < 0 {
				endPos = 0
			}
			boundaries = append(boundaries, [2]uint{toUintNonNeg(startPos), toUintNonNeg(endPos)})
			// add one space after every word except last
			if wIdx < len(words)-1 {
				pos = endPos + 1
			} else {
				pos = endPos
			}
		}
		wordBoundaries[i] = boundaries
	}
	backends.TokenizeInputs(batch, p.Model.Tokenizer, joined)
	atomic.AddUint64(&p.TokenizerTimings.NumCalls, 1)
	atomic.AddUint64(&p.TokenizerTimings.TotalNS, safeconv.DurationToU64(time.Since(start)))

	for i := range batch.Input {
		// set raw to joined string for offsets consistency
		batch.Input[i].Raw = joined[i]
	}
	return backends.CreateInputTensors(batch, p.Model)
}

// forward performs the forward inference of the pipeline.
func (p *TokenClassificationPipeline) forward(ctx context.Context, batch *backends.PipelineBatch) error {
	start := time.Now()
	err := backends.RunSessionOnBatch(ctx, batch, p.BasePipeline)
	if err != nil {
		return err
	}
	atomic.AddUint64(&p.ONNXTimings.NumCalls, 1)
	atomic.AddUint64(&p.ONNXTimings.TotalNS, safeconv.DurationToU64(time.Since(start)))
	return nil
}

// postprocess function for a token classification pipeline.
func (p *TokenClassificationPipeline) postprocess(batch *backends.PipelineBatch) (*TokenClassificationOutput, error) {
	if batch.Size == 0 {
		return &TokenClassificationOutput{}, nil
	}
	output := batch.OutputValues[0]
	var outputCast [][][]float32
	switch v := output.(type) {
	case [][][]float32:
		for batchIndex, tokens := range v {
			v[batchIndex] = make([][]float32, len(tokens))
			for tokenIndex, tokenLogits := range tokens {
				v[batchIndex][tokenIndex] = vectorutil.SoftMax(tokenLogits)
			}
		}
		outputCast = v
	default:
		return nil, fmt.Errorf("expected 3D output, got type %T", output)
	}
	// now convert the logits to the predictions of actual entities
	classificationOutput := TokenClassificationOutput{
		Entities: make([][]Entity, batch.Size),
	}
	for i, input := range batch.Input {
		preEntities, errGather := p.gatherPreEntities(input, outputCast[i])
		if errGather != nil {
			return nil, fmt.Errorf("gather token classification entities for input %d: %w", i, errGather)
		}
		entities, errAggregate := p.aggregate(input, preEntities)
		if errAggregate != nil {
			return nil, errAggregate
		}
		// Filter anything that is in ignore_labels
		var filteredEntities []Entity
		for _, e := range entities {
			if !slices.Contains(p.IgnoreLabels, e.Entity) && e.Entity != "" {
				filteredEntities = append(filteredEntities, e)
			}
		}
		classificationOutput.Entities[i] = filteredEntities
	}
	return &classificationOutput, nil
}

// gatherPreEntities from batch of logits to list of pre-aggregated outputs.
func (p *TokenClassificationPipeline) gatherPreEntities(input backends.TokenizedInput, output [][]float32) ([]Entity, error) {
	sentence := input.Raw
	var preEntities []Entity
	for j, tokenScores := range output {
		if j >= len(input.SpecialTokensMask) || j >= len(input.Tokens) || j >= len(input.TokenIDs) || j >= len(input.Offsets) {
			return nil, fmt.Errorf("token %d has no matching special-token mask, token text, ID, or source offset", j)
		}
		// filter out special tokens (skip them)
		if input.SpecialTokensMask[j] > 0.0 {
			continue
		}
		word := input.Tokens[j]
		tokenID := input.TokenIDs[j]
		startOffset := input.Offsets[j][0]
		endOffset := input.Offsets[j][1]
		startInd, endInd, err := utf8SafeByteSpan(sentence, startOffset, endOffset)
		if err != nil {
			return nil, fmt.Errorf("token %d (%q) has invalid source offset [%d,%d): %w", j, word, startOffset, endOffset, err)
		}
		wordRef := sentence[startInd:endInd]
		isSubword := len(word) != len(wordRef) || word == p.UnknownToken
		// In split-words mode, grouping will use offsets between tokens rather than IsSubword.
		preEntities = append(preEntities, Entity{
			Word:      word,
			TokenIDs:  []uint32{tokenID},
			Scores:    tokenScores,
			Start:     uint(startInd),
			End:       uint(endInd),
			Index:     j,
			IsSubword: isSubword,
		})
	}
	return preEntities, nil
}

// utf8SafeByteSpan validates a tokenizer's byte offsets and expands offsets
// that land inside a UTF-8 encoded rune to cover the complete rune. Some
// tokenizers emit byte-fallback pieces for one character; those pieces must
// never expose partial UTF-8 fragments to downstream token classification.
func utf8SafeByteSpan(text string, start, end uint) (int, int, error) {
	textLen := uint(len(text))
	if start > end || end > textLen {
		return 0, 0, fmt.Errorf("offsets are outside the %d-byte source", len(text))
	}
	startByte, endByte := int(start), int(end)
	for startByte > 0 && startByte < len(text) && !utf8.RuneStart(text[startByte]) {
		startByte--
	}
	for endByte > 0 && endByte < len(text) && !utf8.RuneStart(text[endByte]) {
		endByte++
	}
	return startByte, endByte, nil
}

func (p *TokenClassificationPipeline) aggregateWord(entities []Entity) (Entity, error) {
	tokens := make([]uint32, len(entities))
	for i, e := range entities {
		tokens[i] = e.TokenIDs[0]
	}
	newEntity := Entity{}
	word, err := backends.Decode(tokens, p.Model.Tokenizer)
	if err != nil {
		return newEntity, err
	}
	var score float32
	var label string
	switch p.AggregationStrategy {
	case "AVERAGE":
		scores := make([][]float32, len(p.IDLabelMap))
		for _, e := range entities {
			for i, score := range e.Scores {
				scores[i] = append(scores[i], score)
			}
		}
		averages := make([]float32, len(p.IDLabelMap))
		for i, s := range scores {
			averages[i] = vectorutil.Mean(s)
		}
		entityIdx, maxScore, err := vectorutil.ArgMax(averages)
		if err != nil {
			return newEntity, err
		}
		entityLabel, ok := p.IDLabelMap[entityIdx]
		if !ok {
			return newEntity, fmt.Errorf("could not determine entity type for input %s, predicted entity index %d", word, entityIdx)
		}
		score = maxScore
		label = entityLabel
	case "MAX":
		var maxScore float32
		var maxIdx int
		for _, e := range entities {
			idx, score, err := vectorutil.ArgMax(e.Scores)
			if err != nil {
				return newEntity, err
			}
			if score >= maxScore {
				maxScore = score
				maxIdx = idx
			}
		}
		entityLabel, ok := p.IDLabelMap[maxIdx]
		if !ok {
			return Entity{}, fmt.Errorf("could not determine entity type for input %s, predicted entity index %d", word, maxIdx)
		}
		score = maxScore
		label = entityLabel
	case "FIRST":
		entityIdx, maxScore, err := vectorutil.ArgMax(entities[0].Scores)
		if err != nil {
			return newEntity, err
		}
		entityLabel, ok := p.IDLabelMap[entityIdx]
		if !ok {
			return Entity{}, fmt.Errorf("could not determine entity type for input %s, predicted entity index %d", word, entityIdx)
		}
		score = maxScore
		label = entityLabel
	default:
		return Entity{}, fmt.Errorf("aggregation strategy %s not recognized", p.AggregationStrategy)
	}
	return Entity{
		Entity:   label,
		Score:    score,
		Word:     word,
		TokenIDs: tokens,
		Start:    entities[0].Start,
		End:      entities[len(entities)-1].End,
	}, nil
}

func (p *TokenClassificationPipeline) aggregateWords(entities []Entity) ([]Entity, error) {
	var wordGroup []Entity
	var wordEntities []Entity
	for _, entity := range entities {
		if len(wordGroup) == 0 {
			wordGroup = []Entity{entity}
			continue
		}
		// Default behavior: group by IsSubword boundaries
		groupBreak := !entity.IsSubword
		if p.SplitWords {
			// In split-words mode, we group by contiguous tokens of the same word boundary since we pretokenized.
			// Since preEntities don’t carry word IDs directly, simulate grouping by contiguous offsets:
			// break group if there is a gap between previous End and current Start (space) or heuristic non-subword.
			// TODO: eventually we should export word IDs from the tokenizer to avoid this heuristic but the rust tokenizer bindings don't expose this yet
			// and we also use other tokenizers in go backend.
			prev := wordGroup[len(wordGroup)-1]
			// if there is a gap in offsets consider it a new word
			groupBreak = entity.Start > prev.End
		}
		if groupBreak {
			aggregated, err := p.aggregateWord(wordGroup)
			if err != nil {
				return nil, err
			}
			wordEntities = append(wordEntities, aggregated)
			wordGroup = []Entity{entity}
		} else {
			wordGroup = append(wordGroup, entity)
		}
	}
	if len(wordGroup) > 0 {
		aggregated, err := p.aggregateWord(wordGroup)
		if err != nil {
			return nil, err
		}
		wordEntities = append(wordEntities, aggregated)
	}
	return wordEntities, nil
}

func (p *TokenClassificationPipeline) aggregate(input backends.TokenizedInput, preEntities []Entity) ([]Entity, error) {
	entities := make([]Entity, len(preEntities))
	var aggregationError error
	if p.AggregationStrategy == "SIMPLE" || p.AggregationStrategy == "NONE" {
		for i, preEntity := range preEntities {
			entityIdx, score, argMaxErr := vectorutil.ArgMax(preEntity.Scores)
			if argMaxErr != nil {
				return nil, argMaxErr
			}
			label, ok := p.IDLabelMap[entityIdx]
			if !ok {
				return nil, fmt.Errorf("could not determine entity type for input %s, predicted entity index %d", input.Raw, entityIdx)
			}
			entities[i] = Entity{
				Entity:   label,
				Score:    score,
				Index:    preEntity.Index,
				Word:     preEntity.Word,
				TokenIDs: preEntity.TokenIDs,
				Start:    preEntity.Start,
				End:      preEntity.End,
			}
		}
	} else {
		entities, aggregationError = p.aggregateWords(preEntities)
		if aggregationError != nil {
			return nil, aggregationError
		}
	}
	if p.AggregationStrategy == "NONE" {
		return entities, nil
	}
	return p.groupEntities(entities)
}

func (p *TokenClassificationPipeline) getTag(entityName string) (string, string) {
	var bi string
	var tag string
	if strings.HasPrefix(entityName, "B-") {
		bi = "B"
		tag = entityName[2:]
	} else if strings.HasPrefix(entityName, "I-") {
		bi = "I"
		tag = entityName[2:]
	} else {
		// defaulting to "I" if string is not in B- I- format
		bi = "I"
		tag = entityName
	}
	return bi, tag
}

func (p *TokenClassificationPipeline) groupSubEntities(entities []Entity) (Entity, error) {
	splits := strings.Split(entities[0].Entity, "-")
	var entityType string
	if len(splits) == 1 {
		entityType = splits[0]
	} else {
		entityType = strings.Join(splits[1:], "-")
	}
	scores := make([]float32, len(entities))
	var tokens []uint32
	for i, s := range entities {
		scores[i] = s.Score
		tokens = append(tokens, s.TokenIDs...)
	}
	score := vectorutil.Mean(scores)
	// note: here we directly appeal to the tokenizer decoder with the tokenIds
	// in the python code they pass the words to a token_to_string_method
	word, err := backends.Decode(tokens, p.Model.Tokenizer)
	if err != nil {
		return Entity{}, err
	}
	return Entity{
		Entity: entityType,
		Score:  score,
		Word:   word,
		Start:  entities[0].Start,
		End:    entities[len(entities)-1].End,
	}, nil
}

// groupEntities group together adjacent tokens with the same entity predicted.
func (p *TokenClassificationPipeline) groupEntities(entities []Entity) ([]Entity, error) {
	var entityGroups []Entity
	var currentGroupDisagg []Entity
	for _, e := range entities {
		if len(currentGroupDisagg) == 0 {
			currentGroupDisagg = append(currentGroupDisagg, e)
			continue
		}
		bi, tag := p.getTag(e.Entity)
		_, lastTag := p.getTag(currentGroupDisagg[len(currentGroupDisagg)-1].Entity)
		if tag == lastTag && bi != "B" {
			currentGroupDisagg = append(currentGroupDisagg, e)
		} else {
			// create the grouped entity
			groupedEntity, err := p.groupSubEntities(currentGroupDisagg)
			if err != nil {
				return nil, err
			}
			entityGroups = append(entityGroups, groupedEntity)
			currentGroupDisagg = []Entity{e}
		}
	}
	if len(currentGroupDisagg) > 0 {
		// last entity remaining
		groupedEntity, err := p.groupSubEntities(currentGroupDisagg)
		if err != nil {
			return nil, err
		}
		entityGroups = append(entityGroups, groupedEntity)
	}
	return entityGroups, nil
}

// Run the pipeline on a string batch.
func (p *TokenClassificationPipeline) Run(ctx context.Context, inputs []string) (backends.PipelineBatchOutput, error) {
	return p.RunPipeline(ctx, inputs)
}

// RunPipeline is like Run but returns the concrete type rather than the interface.
func (p *TokenClassificationPipeline) RunPipeline(ctx context.Context, inputs []string) (*TokenClassificationOutput, error) {
	return backends.RunPipeline(ctx, len(inputs), func(batch *backends.PipelineBatch) error {
		return p.preprocess(batch, inputs)
	}, p.forward, p.postprocess)
}

// RunWords runs the pipeline for pre-split word inputs.
// Each input is a slice of words representing a pretokenized sentence.
// This is particularly useful when the user wants to control tokenization because of special tokens,
// hashtags, or other domain-specific tokenization needs.
func (p *TokenClassificationPipeline) RunWords(ctx context.Context, inputs [][]string) (*TokenClassificationOutput, error) {
	return backends.RunPipeline(ctx, len(inputs), func(batch *backends.PipelineBatch) error {
		return p.preprocessWords(batch, inputs)
	}, p.forward, p.postprocess)
}
