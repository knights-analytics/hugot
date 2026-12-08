package backends

import (
	"context"
	"errors"
	"fmt"
	"math"
	"strings"
	"sync"
	"sync/atomic"
	"unicode/utf8"

	"github.com/gomlx/compute"
	"github.com/gomlx/go-huggingface/hub"
	hftransformer "github.com/gomlx/go-huggingface/models/transformer"
	"github.com/gomlx/go-huggingface/tokenizers/api"
	"github.com/gomlx/gomlx/ml/layers/attention/kvcache"
	mlmodel "github.com/gomlx/gomlx/ml/model"
	mltransformer "github.com/gomlx/gomlx/ml/zoo/transformer"
	"github.com/gomlx/gomlx/ml/zoo/transformer/generate"
	"github.com/knights-analytics/hugot/options"
)

// GoMLXGenerativeModel owns a GGUF text model and serializes generation while
// GoMLX transformer scopes and generator caches are in use.
type GoMLXGenerativeModel struct {
	runMu         sync.Mutex
	closeMu       sync.Mutex
	closed        bool
	backend       compute.Backend
	store         *mlmodel.Store
	scope         *mlmodel.Scope
	hfModel       *hftransformer.Model
	model         *mltransformer.Model
	tokenizer     api.Tokenizer
	ownsResources bool
	tokens        atomic.Uint64
}

func createGoMLXGenerativeModel(model *Model, opts *options.Options) error {
	hfModel, err := hftransformer.LoadModel(hub.NewLocal(model.Path))
	if err != nil {
		return fmt.Errorf("load GoMLX generative transformer: %w", err)
	}
	switch hfModel.Config.ModelType {
	case "qwen3_5", "qwen3_5_text", "qwen35":
	default:
		return fmt.Errorf("GoMLX GGUF generation currently supports Qwen3.5, got model type %q", hfModel.Config.ModelType)
	}
	config := "go"
	if opts.UseGoMLX {
		if opts.ORTOptions == nil || opts.ORTOptions.LibraryPath == nil {
			return errors.New("ONNX Runtime library path is not configured")
		}
		config = "onnx:" + *opts.ORTOptions.LibraryPath
	} else if opts.GoMLXOptions != nil {
		switch {
		case opts.GoMLXOptions.TPU:
			config = "xla:tpu"
		case opts.GoMLXOptions.Cuda:
			config = "xla:cuda"
		case opts.GoMLXOptions.XLA:
			config = "xla:cpu"
		}
	}
	backend, err := compute.NewWithConfig(config)
	if err != nil {
		return fmt.Errorf("create GoMLX generative backend: %w", err)
	}
	store := mlmodel.NewStore()
	if err := hfModel.LoadStore(backend, store); err != nil {
		store.Finalize()
		backend.Finalize()
		return fmt.Errorf("load GoMLX generative weights: %w", err)
	}
	tokenizer, err := hfModel.GetTokenizer()
	if err != nil {
		store.Finalize()
		backend.Finalize()
		return fmt.Errorf("load GGUF tokenizer: %w", err)
	}
	if err := tokenizer.With(api.EncodeOptions{AddSpecialTokens: true}); err != nil {
		store.Finalize()
		backend.Finalize()
		return fmt.Errorf("configure GGUF tokenizer: %w", err)
	}
	owner := &GoMLXGenerativeModel{backend: backend, store: store, scope: store.RootScope(), hfModel: hfModel, tokenizer: tokenizer, ownsResources: true}
	owner.model = hfModel.CreateGoMLXModel(owner.scope)
	owner.model.PopulateKVCacheConfigs()
	model.GoMLXGenerative = owner
	model.ContextLength = hfModel.Config.MaxPositionEmbeddings
	model.MaxPositionEmbeddings = hfModel.Config.MaxPositionEmbeddings
	return nil
}

func (m *GoMLXGenerativeModel) Close() error {
	if m == nil {
		return nil
	}
	m.runMu.Lock()
	defer m.runMu.Unlock()
	m.closeMu.Lock()
	defer m.closeMu.Unlock()
	if m.closed {
		return nil
	}
	m.closed = true
	if m.ownsResources && m.store != nil {
		m.store.Finalize()
		m.store = nil
	}
	if m.ownsResources && m.backend != nil {
		m.backend.Finalize()
		m.backend = nil
	}
	return nil
}

func (m *GoMLXGenerativeModel) Statistics() PipelineStatistics {
	if m == nil {
		return PipelineStatistics{}
	}
	return PipelineStatistics{CumulativeTokens: int(m.tokens.Load())}
}

func (m *GoMLXGenerativeModel) generate(ctx, sessionCtx context.Context, batch *PipelineBatch, maxNewTokens int, stopStrings []string, temperature, topP *float64, seed *int, tools []string, guidance *Guidance, enableThinking *bool) (chan SequenceDelta, chan error, error) {
	if batch == nil {
		return nil, nil, errors.New("generation batch is nil")
	}
	if maxNewTokens <= 0 {
		return nil, nil, errors.New("maximum generated token count must be greater than zero")
	}
	if seed != nil {
		return nil, nil, errors.New("GoMLX generator does not expose request-local seeds")
	}
	if temperature != nil && topP != nil {
		return nil, nil, errors.New("GoMLX generator cannot combine temperature and top-p sampling")
	}
	if len(tools) > 0 || guidance != nil {
		return nil, nil, errors.New("GoMLX GGUF generation does not support tools or constrained generation")
	}
	inputs, ok := batch.InputValues.([][]Message)
	if !ok {
		return nil, nil, fmt.Errorf("expected GoMLX conversation messages, got %T", batch.InputValues)
	}
	if len(inputs) == 0 {
		return nil, nil, errors.New("generation requires at least one conversation")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	genCtx, cancel := context.WithCancel(ctx)
	if sessionCtx != nil {
		stopSession := context.AfterFunc(sessionCtx, cancel)
		go func() {
			<-genCtx.Done()
			stopSession()
		}()
	}
	tokens := make(chan SequenceDelta, 32)
	errs := make(chan error, 1)
	go func() {
		defer close(tokens)
		defer close(errs)
		defer cancel()
		defer func() {
			if err := batch.Destroy(); err != nil {
				select {
				case errs <- err:
				default:
				}
			}
		}()
		m.runMu.Lock()
		defer m.runMu.Unlock()
		m.closeMu.Lock()
		closed := m.closed
		m.closeMu.Unlock()
		if closed {
			errs <- errors.New("GoMLX generative model is closed")
			return
		}
		for i, conversation := range inputs {
			if err := genCtx.Err(); err != nil {
				errs <- err
				return
			}
			prompt, err := renderQwen35Prompt(conversation, enableThinking)
			if err != nil {
				errs <- fmt.Errorf("conversation %d: %w", i, err)
				return
			}
			promptIDs := m.tokenizer.Encode(prompt)
			if len(promptIDs) == 0 {
				errs <- fmt.Errorf("conversation %d produced an empty token prompt", i)
				return
			}
			maxInt := int(^uint(0) >> 1)
			if maxNewTokens > maxInt-len(promptIDs) {
				errs <- fmt.Errorf("conversation %d prompt and generated token count overflows int", i)
				return
			}
			if m.hfModel.Config.MaxPositionEmbeddings > 0 && len(promptIDs) > m.hfModel.Config.MaxPositionEmbeddings-maxNewTokens {
				errs <- fmt.Errorf("conversation %d needs %d prompt tokens plus %d generated tokens, exceeding model context length %d", i, len(promptIDs), maxNewTokens, m.hfModel.Config.MaxPositionEmbeddings)
				return
			}
			gen, err := m.newGenerator(len(promptIDs)+maxNewTokens, temperature, topP)
			if err != nil {
				errs <- err
				return
			}
			var generated []int
			lastText := ""
			stopped := false
			var callbackErr error
			pendingBytes := maxStopStringBytes(stopStrings) - 1
			if pendingBytes < 3 {
				pendingBytes = 3 // retain a possible partial UTF-8 code point
			}
			err = gen.GenerateStreaming(m.backend, m.scope, promptIDs, func(id int) bool {
				if genCtx.Err() != nil || isQwen35StopToken(m.tokenizer, id) {
					stopped = true
					return false
				}
				generated = append(generated, id)
				m.tokens.Add(1)
				decoded := m.tokenizer.Decode(generated)
				if stopAt := earliestStop(decoded, stopStrings); stopAt >= 0 {
					decoded = decoded[:stopAt]
					stopped = true
				}
				safeLen := len(decoded)
				if !stopped && safeLen > pendingBytes {
					safeLen -= pendingBytes
				} else if !stopped {
					safeLen = 0
				}
				for safeLen > 0 && !utf8.ValidString(decoded[:safeLen]) {
					safeLen--
				}
				if safeLen < len(lastText) || !strings.HasPrefix(decoded[:safeLen], lastText) {
					callbackErr = errors.New("tokenizer revised already streamed output; generation stopped to avoid corrupting the response")
					return false
				}
				if safeLen > len(lastText) {
					delta := decoded[len(lastText):safeLen]
					select {
					case tokens <- SequenceDelta{Sequence: i, Token: delta}:
					case <-genCtx.Done():
						return false
					}
				}
				lastText = decoded[:safeLen]
				return !stopped && genCtx.Err() == nil
			})
			if err != nil {
				errs <- fmt.Errorf("conversation %d generation: %w", i, err)
				return
			}
			if callbackErr != nil {
				errs <- fmt.Errorf("conversation %d generation: %w", i, callbackErr)
				return
			}
			if err := genCtx.Err(); err != nil {
				errs <- err
				return
			}
			finalText := m.tokenizer.Decode(generated)
			if stopAt := earliestStop(finalText, stopStrings); stopAt >= 0 {
				finalText = finalText[:stopAt]
			}
			if len(finalText) > len(lastText) && strings.HasPrefix(finalText, lastText) {
				select {
				case tokens <- SequenceDelta{Sequence: i, Token: finalText[len(lastText):]}:
				case <-genCtx.Done():
					errs <- genCtx.Err()
					return
				}
			}
		}
	}()
	return tokens, errs, nil
}

func maxStopStringBytes(stops []string) int {
	maxLen := 0
	for _, stop := range stops {
		if len(stop) > maxLen {
			maxLen = len(stop)
		}
	}
	return maxLen
}

func (m *GoMLXGenerativeModel) newGenerator(maxLength int, temperature, topP *float64) (*generate.Generator, error) {
	tm := m.model
	cache := tm.KVCache
	if cache == nil {
		cache = kvcache.NewKVCache()
	}
	gen := generate.New(mltransformer.MakeKVCacheModelFn(tm)).WithKVCache(cache, tm.NumKVHeads, tm.HeadDim, tm.DType).WithMaxLength(maxLength)
	if temperature != nil {
		if math.IsNaN(*temperature) || math.IsInf(*temperature, 0) || *temperature < 0 {
			return nil, errors.New("temperature must be finite and non-negative")
		}
		if *temperature == 0 {
			gen.Temperature = 0
		} else {
			gen.WithTemperature(float32(*temperature))
		}
	}
	if topP != nil {
		if math.IsNaN(*topP) || math.IsInf(*topP, 0) || *topP <= 0 || *topP > 1 {
			return nil, errors.New("top-p must be greater than zero and at most one")
		}
		gen.WithTopP(float32(*topP))
	}
	var stopIDs []int
	if eosID, err := m.tokenizer.SpecialTokenID(api.TokEndOfSentence); err == nil {
		stopIDs = append(stopIDs, eosID)
	}
	if withIDs, ok := m.tokenizer.(interface{ TokenToID(string) (int, bool) }); ok {
		for _, token := range []string{"<|im_end|>", "<|fim_suffix|>"} {
			if id, found := withIDs.TokenToID(token); found {
				stopIDs = append(stopIDs, id)
			}
		}
	}
	if len(stopIDs) == 1 {
		gen.WithEOS(stopIDs[0])
	} else if len(stopIDs) > 1 {
		gen.WithStopTokens(stopIDs...)
	}
	return gen, nil
}

func isQwen35StopToken(tokenizer api.Tokenizer, id int) bool {
	if eos, err := tokenizer.SpecialTokenID(api.TokEndOfSentence); err == nil && eos == id {
		return true
	}
	if withIDs, ok := tokenizer.(interface{ TokenToID(string) (int, bool) }); ok {
		for _, token := range []string{"<|im_end|>", "<|fim_suffix|>"} {
			if tokenID, found := withIDs.TokenToID(token); found && tokenID == id {
				return true
			}
		}
	}
	return false
}

func earliestStop(text string, stops []string) int {
	first := -1
	for _, stop := range stops {
		if stop == "" {
			continue
		}
		if i := strings.Index(text, stop); i >= 0 && (first < 0 || i < first) {
			first = i
		}
	}
	return first
}

func renderQwen35Prompt(messages []Message, enableThinking *bool) (string, error) {
	if enableThinking != nil {
		return "", errors.New("Qwen3.5 GGUF template does not expose enable_thinking through the GoMLX adapter")
	}
	if len(messages) == 0 {
		return "", errors.New("conversation must contain at least one message")
	}
	var b strings.Builder
	for _, message := range messages {
		if len(message.ImageURLs) > 0 || len(message.AudioURLs) > 0 {
			return "", errors.New("GGUF text generation does not support media attachments")
		}
		content := message.Content
		if len(message.ContentBlocks) > 0 {
			var blocks strings.Builder
			for _, block := range message.ContentBlocks {
				if block.Type != "text" || block.URL != "" {
					return "", errors.New("GGUF text generation accepts text content blocks only")
				}
				blocks.WriteString(block.Text)
			}
			content = blocks.String()
		}
		role := strings.ToLower(message.Role)
		if role != "system" && role != "user" && role != "assistant" {
			return "", fmt.Errorf("unsupported conversation role %q", message.Role)
		}
		if strings.Contains(content, "<|im_start|>") || strings.Contains(content, "<|im_end|>") {
			return "", errors.New("message content contains reserved Qwen chat markers")
		}
		fmt.Fprintf(&b, "<|im_start|>%s\n%s<|im_end|>\n", role, content)
	}
	// This matches the Qwen3.5 ChatML generation prefix. The GGUF tokenizer
	// owns the token vocabulary; content is encoded only after template render.
	b.WriteString("<|im_start|>assistant")
	b.WriteString("\n")
	return b.String(), nil
}

func createMessagesGoMLX(batch *PipelineBatch, input any, systemPrompt string) error {
	var conversations [][]Message
	switch values := input.(type) {
	case []string:
		conversations = make([][]Message, len(values))
		for i, value := range values {
			if systemPrompt != "" {
				conversations[i] = append(conversations[i], Message{Role: "system", Content: systemPrompt})
			}
			conversations[i] = append(conversations[i], Message{Role: "user", Content: value})
		}
	case [][]Message:
		conversations = make([][]Message, len(values))
		for i, conversation := range values {
			conversations[i] = append([]Message(nil), conversation...)
			if systemPrompt != "" {
				conversations[i] = append([]Message{{Role: "system", Content: systemPrompt}}, conversations[i]...)
			}
		}
	default:
		return fmt.Errorf("invalid input type %T for GoMLX message creation", input)
	}
	for i, conversation := range conversations {
		if _, err := renderQwen35Prompt(conversation, nil); err != nil {
			return fmt.Errorf("conversation %d: %w", i, err)
		}
	}
	batch.Size = len(conversations)
	batch.InputValues = conversations
	return nil
}
