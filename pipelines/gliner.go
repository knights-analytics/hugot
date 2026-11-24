package pipelines

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"math"
	"regexp"
	"slices"
	"sync/atomic"
	"time"

	"github.com/knights-analytics/hugot/backends"
	"github.com/knights-analytics/hugot/util/safeconv"
)

// glinerWordPattern is GLiNER's WhitespaceTokenSplitter, with Python's Unicode \w spelled out for Go.
var glinerWordPattern = regexp.MustCompile(`[\p{L}\p{N}_]+(?:[-_][\p{L}\p{N}_]+)*|[^\s\p{Z}\v\x1c-\x1f\x85]`)

// GLiNERPipeline finds entity spans for labels given at run time with a GLiNER span model (span_mode markerV0).
type GLiNERPipeline struct {
	*backends.BasePipeline
	Labels     []string
	Threshold  float32
	FlatNER    bool
	MultiLabel bool
	BatchSize  int
	config     glinerConfig
	maxTokens  int
	prefix     []int
	suffix     []int
	entID      int
	sepID      int
}

type glinerConfig struct {
	MaxWidth      int    `json:"max_width"`
	MaxLen        int    `json:"max_len"`
	EntToken      string `json:"ent_token"`
	SepToken      string `json:"sep_token"`
	SpanMode      string `json:"span_mode"`
	WordsSplitter string `json:"words_splitter_type"`
	EncoderConfig *struct {
		MaxPositionEmbeddings int `json:"max_position_embeddings"`
	} `json:"encoder_config"`
}

// GLiNEREntity is one detected span; Start and End are byte offsets into the input text.
type GLiNEREntity struct {
	Label string
	Text  string
	Start int
	End   int
	Score float32
}

type GLiNEROutput struct {
	Entities [][]GLiNEREntity
}

func (o *GLiNEROutput) GetOutput() []any {
	out := make([]any, len(o.Entities))
	for i, entities := range o.Entities {
		out[i] = any(entities)
	}
	return out
}

type glinerChunk struct {
	input int
	first int
	words [][]int
}

type glinerSpan struct {
	start, end, label int
}

func WithGLiNERLabels(labels ...string) backends.PipelineOption[*GLiNERPipeline] {
	return func(p *GLiNERPipeline) error {
		p.Labels = labels
		return nil
	}
}

func WithGLiNERThreshold(threshold float32) backends.PipelineOption[*GLiNERPipeline] {
	return func(p *GLiNERPipeline) error {
		p.Threshold = threshold
		return nil
	}
}

func WithGLiNERNestedNER() backends.PipelineOption[*GLiNERPipeline] {
	return func(p *GLiNERPipeline) error {
		p.FlatNER = false
		return nil
	}
}

func WithGLiNERMultiLabel() backends.PipelineOption[*GLiNERPipeline] {
	return func(p *GLiNERPipeline) error {
		p.MultiLabel = true
		return nil
	}
}

func WithGLiNERBatchSize(size int) backends.PipelineOption[*GLiNERPipeline] {
	return func(p *GLiNERPipeline) error {
		p.BatchSize = size
		return nil
	}
}

// NewGLiNERPipeline loads a GLiNER model directory holding the ONNX graph, tokenizer.json and gliner_config.json.
func NewGLiNERPipeline(ctx context.Context, config backends.PipelineConfig[*GLiNERPipeline], model *backends.Model) (*GLiNERPipeline, error) {
	p := &GLiNERPipeline{BasePipeline: backends.NewBasePipeline(ctx, config, model), Threshold: 0.5, FlatNER: true, BatchSize: 8}
	for _, option := range config.Options {
		if err := option(p); err != nil {
			return nil, err
		}
	}
	if err := readNativeConfig(ctx, model.Path, "gliner_config.json", &p.config); err != nil {
		return nil, fmt.Errorf("reading gliner_config.json: %w", err)
	}
	if p.config.SpanMode != "markerV0" {
		return nil, fmt.Errorf("GLiNER span_mode %q is not supported, only markerV0", p.config.SpanMode)
	}
	if p.config.WordsSplitter != "" && p.config.WordsSplitter != "whitespace" {
		return nil, fmt.Errorf("GLiNER words_splitter_type %q is not supported, only whitespace", p.config.WordsSplitter)
	}
	p.config.MaxWidth = cmp.Or(p.config.MaxWidth, 12)
	p.config.MaxLen = cmp.Or(p.config.MaxLen, 384)
	p.maxTokens = cmp.Or(model.MaxPositionEmbeddings, 512)
	if p.config.EncoderConfig != nil {
		p.maxTokens = cmp.Or(p.config.EncoderConfig.MaxPositionEmbeddings, p.maxTokens)
	}
	if model.GoMLXModel != nil {
		return nil, errors.New("GLiNER graphs size tensors with NonZero at run time, which GoMLX cannot compile; use ORT")
	}
	if err := requireTensorNames(model, []string{"input_ids", "attention_mask", "words_mask", "text_lengths", "span_idx", "span_mask"}, []string{"logits"}); err != nil {
		return nil, err
	}
	if model.Tokenizer == nil || model.Tokenizer.GoTokenizer == nil {
		return nil, errors.New("GLiNER requires tokenizer.json in the model directory")
	}
	tk := model.Tokenizer.GoTokenizer.Tokenizer
	var ok bool
	if p.entID, ok = tk.TokenToID(cmp.Or(p.config.EntToken, "<<ENT>>")); !ok {
		return nil, errors.New("GLiNER tokenizer lacks the entity token")
	}
	if p.sepID, ok = tk.TokenToID(cmp.Or(p.config.SepToken, "<<SEP>>")); !ok {
		return nil, errors.New("GLiNER tokenizer lacks the separator token")
	}
	p.prefix, p.suffix = model.Tokenizer.SpecialTokens()
	return p, p.Validate()
}

func (p *GLiNERPipeline) IsGenerative() bool { return false }

func (p *GLiNERPipeline) GetModel() *backends.Model { return p.Model }

func (p *GLiNERPipeline) GetMetadata() backends.PipelineMetadata { return nativeMetadata(p.Model) }

func (p *GLiNERPipeline) GetStatistics() backends.PipelineStatistics {
	return nativeStatistics(p.BasePipeline)
}

func (p *GLiNERPipeline) Validate() error {
	if p.Threshold < 0 || p.Threshold > 1 {
		return fmt.Errorf("GLiNER threshold %v is outside [0, 1]", p.Threshold)
	}
	if p.BatchSize <= 0 {
		return errors.New("GLiNER batch size must be positive")
	}
	if p.Model == nil || p.Model.Tokenizer == nil {
		return errors.New("GLiNER pipeline is not initialized")
	}
	return nil
}

func (p *GLiNERPipeline) Run(ctx context.Context, inputs []string) (backends.PipelineBatchOutput, error) {
	return p.RunWithLabels(ctx, inputs, p.Labels)
}

// RunWithLabels detects the given labels in each input; texts longer than the model window run in overlapping chunks.
func (p *GLiNERPipeline) RunWithLabels(ctx context.Context, inputs []string, labels []string) (*GLiNEROutput, error) {
	if err := validatePipelineContext(ctx, p.BasePipeline); err != nil {
		return nil, err
	}
	labels = slices.DeleteFunc(slices.Clone(labels), func(l string) bool { return l == "" })
	for i := len(labels) - 1; i > 0; i-- {
		if slices.Contains(labels[:i], labels[i]) {
			labels = slices.Delete(labels, i, i+1)
		}
	}
	if len(labels) == 0 {
		return nil, errors.New("GLiNER needs at least one label")
	}
	start := time.Now()
	prompt := slices.Clone(p.prefix)
	for _, label := range labels {
		prompt = append(append(prompt, p.entID), p.Model.Tokenizer.EncodeWord(label)...)
	}
	prompt = append(prompt, p.sepID)
	budget := p.maxTokens - len(prompt) - len(p.suffix)
	if budget <= 0 {
		return nil, fmt.Errorf("GLiNER label prompt of %d tokens leaves no room in the %d token window", len(prompt), p.maxTokens)
	}
	locations := make([][][]int, len(inputs))
	var chunks []glinerChunk
	for i, text := range inputs {
		locations[i] = glinerWordPattern.FindAllStringIndex(text, -1)
		words := make([][]int, len(locations[i]))
		for j, loc := range locations[i] {
			words[j] = p.Model.Tokenizer.EncodeWord(text[loc[0]:loc[1]])
			words[j] = words[j][:min(len(words[j]), budget)]
		}
		chunks = append(chunks, p.chunk(i, words, budget)...)
	}
	atomic.AddUint64(&p.TokenizerTimings.NumCalls, 1)
	atomic.AddUint64(&p.TokenizerTimings.TotalNS, safeconv.DurationToU64(time.Since(start)))

	found := make([]map[glinerSpan]float32, len(inputs))
	for i := range found {
		found[i] = map[glinerSpan]float32{}
	}
	for b := 0; b < len(chunks); b += p.BatchSize {
		if err := p.forward(ctx, prompt, chunks[b:min(b+p.BatchSize, len(chunks))], len(labels), found); err != nil {
			return nil, err
		}
	}
	out := &GLiNEROutput{Entities: make([][]GLiNEREntity, len(inputs))}
	for i, text := range inputs {
		out.Entities[i] = []GLiNEREntity{}
		for _, s := range p.decode(found[i]) {
			startByte, endByte := locations[i][s.start][0], locations[i][s.end][1]
			out.Entities[i] = append(out.Entities[i], GLiNEREntity{
				Label: labels[s.label], Text: text[startByte:endByte], Start: startByte, End: endByte, Score: found[i][s],
			})
		}
	}
	return out, nil
}

// chunk splits words into windows of at most max_len words and budget tokens, overlapping by max_width words.
func (p *GLiNERPipeline) chunk(input int, words [][]int, budget int) []glinerChunk {
	var out []glinerChunk
	for start := 0; start < len(words); {
		end, used := start, 0
		for end < len(words) && end-start < p.config.MaxLen && used+len(words[end]) <= budget {
			used += len(words[end])
			end++
		}
		out = append(out, glinerChunk{input: input, first: start, words: words[start:end]})
		if end == len(words) {
			break
		}
		start = max(end-p.config.MaxWidth, start+1)
	}
	return out
}

func (p *GLiNERPipeline) forward(ctx context.Context, prompt []int, batch []glinerChunk, numLabels int, found []map[glinerSpan]float32) error {
	width := p.config.MaxWidth
	seq, numWords := 0, 0
	for _, c := range batch {
		n := len(prompt) + len(p.suffix)
		for _, w := range c.words {
			n += len(w)
		}
		seq, numWords = max(seq, n), max(numWords, len(c.words))
	}
	size := len(batch)
	// Padding keeps token id 0, the pad id of the mdeberta backbone; attention_mask hides it from the encoder.
	ids, attention, wordsMask := make([]int64, size*seq), make([]int64, size*seq), make([]int64, size*seq)
	lengths := make([]int64, size)
	spanIdx, spanMask := make([]int64, size*numWords*width*2), make([]bool, size*numWords*width)
	for i, c := range batch {
		pos := i * seq
		put := func(id int, word int64) {
			ids[pos], attention[pos], wordsMask[pos] = int64(id), 1, word
			pos++
		}
		for _, id := range prompt {
			put(id, 0)
		}
		for j, w := range c.words {
			for k, id := range w {
				word := int64(0)
				if k == 0 {
					word = int64(j + 1)
				}
				put(id, word)
			}
		}
		for _, id := range p.suffix {
			put(id, 0)
		}
		lengths[i] = int64(len(c.words))
		for s := range numWords {
			for k := range width {
				at := (i*numWords+s)*width + k
				spanIdx[2*at], spanIdx[2*at+1] = int64(s), int64(s+k)
				spanMask[at] = s+k < len(c.words)
			}
		}
	}
	b, l, n := int64(size), int64(seq), int64(numWords*width)
	out, err := runNativeTensors(ctx, p.BasePipeline, p.Model, map[string]backends.Tensor{
		"input_ids":      {Shape: []int64{b, l}, Data: ids},
		"attention_mask": {Shape: []int64{b, l}, Data: attention},
		"words_mask":     {Shape: []int64{b, l}, Data: wordsMask},
		"text_lengths":   {Shape: []int64{b, 1}, Data: lengths},
		"span_idx":       {Shape: []int64{b, n, 2}, Data: spanIdx},
		"span_mask":      {Shape: []int64{b, n}, Data: spanMask},
	})
	if err != nil {
		return err
	}
	logits, ok := out["logits"].Data.([]float32)
	if !ok || len(logits) != size*numWords*width*numLabels {
		return fmt.Errorf("GLiNER logits have shape %v, want [%d %d %d %d]", out["logits"].Shape, size, numWords, width, numLabels)
	}
	for i, c := range batch {
		for s := range len(c.words) {
			for k := range min(width, len(c.words)-s) {
				row := logits[((i*numWords+s)*width+k)*numLabels:][:numLabels]
				for label, logit := range row {
					score := float32(1 / (1 + math.Exp(-float64(logit))))
					key := glinerSpan{start: c.first + s, end: c.first + s + k, label: label}
					if score > p.Threshold && score > found[c.input][key] {
						found[c.input][key] = score
					}
				}
			}
		}
	}
	return nil
}

// decode keeps the best scoring spans greedily, dropping overlaps as the flat and multi-label settings require.
func (p *GLiNERPipeline) decode(found map[glinerSpan]float32) []glinerSpan {
	spans := make([]glinerSpan, 0, len(found))
	for s := range found {
		spans = append(spans, s)
	}
	slices.SortFunc(spans, func(a, b glinerSpan) int {
		return cmp.Or(cmp.Compare(a.start, b.start), cmp.Compare(a.end, b.end), cmp.Compare(a.label, b.label))
	})
	slices.SortStableFunc(spans, func(a, b glinerSpan) int { return cmp.Compare(found[b], found[a]) })
	var chosen []glinerSpan
	for _, s := range spans {
		if !slices.ContainsFunc(chosen, func(o glinerSpan) bool { return p.overlaps(s, o) }) {
			chosen = append(chosen, s)
		}
	}
	slices.SortStableFunc(chosen, func(a, b glinerSpan) int { return cmp.Compare(a.start, b.start) })
	return chosen
}

func (p *GLiNERPipeline) overlaps(a, b glinerSpan) bool {
	if a.start == b.start && a.end == b.end {
		return !p.MultiLabel
	}
	if a.start > b.end || b.start > a.end {
		return false
	}
	nested := a.start <= b.start && a.end >= b.end || b.start <= a.start && b.end >= a.end
	return p.FlatNER || !nested
}
