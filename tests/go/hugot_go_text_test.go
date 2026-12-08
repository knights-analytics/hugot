//go:build (GO || ALL) && !TRAINING

package go_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/knights-analytics/hugot"
	"github.com/knights-analytics/hugot/backends"
	"github.com/knights-analytics/hugot/pipelines"
	testutil "github.com/knights-analytics/hugot/tests"
)

// Text classification

func TestTextClassificationPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.TextClassificationPipeline)
}

func TestTextClassificationPipelineMultiGo(t *testing.T) {
	runGoPipeline(t, testutil.TextClassificationPipelineMulti)
}

func TestTextClassificationPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.TextClassificationPipelineValidation)
}

// Token classification

func TestTokenClassificationPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.TokenClassificationPipeline)
}

func TestTokenClassificationPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.TokenClassificationPipelineValidation)
}

// AddressParse

func TestAddressParsePipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.AddressParsePipeline)
}

func TestAddressParseAttentionPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.AddressParseAttentionPipeline)
}

func TestAddressParsePipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.AddressParsePipelineValidation)
}

// Zero shot classification

func TestZeroShotClassificationPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.ZeroShotClassificationPipeline)
}

func TestZeroShotClassificationPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.ZeroShotClassificationPipelineValidation)
}

// Cross encoder

func TestCrossEncoderPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.CrossEncoderPipeline)
}

func TestCrossEncoderPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.CrossEncoderPipelineValidation)
}

// Feature extraction

func TestRawFeatureExtractionPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.RawFeatureExtractionPipeline)
}

func TestFeatureExtractionPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.FeatureExtractionPipeline)
}

func TestFeatureExtractionPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.FeatureExtractionPipelineValidation)
}

func TestMultimodalFeatureExtractionPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.MultimodalFeatureExtractionPipeline)
}

// Fill-mask

func TestFillMaskPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.FillMaskPipeline)
}

func TestFillMaskPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.FillMaskPipelineValidation)
}

// Text generation
// These currently only run locally due to resource constraints in CI/CD

func TestTextGenerationPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.TextGenerationPipeline)
}

func TestTextGenerationPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.TextGenerationPipelineValidation)
}

func TestQwen35GGUFTextGenerationGo(t *testing.T) {
	if os.Getenv("CI") != "" {
		t.Skip("large Qwen3.5 GGUF integration test is opt-in")
	}
	modelPath := filepath.Join(testutil.ModelsFolder, "ggml-org_Qwen3.5-4B-GGUF")
	if _, err := os.Stat(modelPath); err != nil {
		t.Skip("run go run ./testcases/downloadModels.go -model ggml-org/Qwen3.5-4B-GGUF to fetch the Q4_K_M model")
	}
	session, err := hugot.NewGoSession(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := session.Destroy(); err != nil {
			t.Errorf("destroy GoMLX session: %v", err)
		}
	}()
	pipeline, err := session.NewPipeline(hugot.TextGenerationConfig{
		ModelPath: modelPath,
		Name:      "qwen35-gguf-generation",
		Options: []hugot.TextGenerationOption{
			pipelines.WithMaxLength(16),
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	output, err := pipeline.RunMessages(t.Context(), [][]backends.Message{{
		{Role: "user", Content: "What is 6 times 7? Reply with only the number."},
	}})
	if err != nil {
		t.Fatal(err)
	}
	if len(output.Responses) != 1 || !strings.Contains(output.Responses[0], "42") {
		t.Fatalf("expected Qwen3.5 to answer 42, got %#v", output.Responses)
	}
}

// Decision models (Strands export)

func TestDecisionPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.DecisionPipeline)
}

func TestDecisionPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.DecisionPipelineValidation)
}

// GLiNER

func TestGLiNERPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.GLiNERPipeline)
}

func TestGLiNERPipelineChunkingGo(t *testing.T) {
	runGoPipeline(t, testutil.GLiNERPipelineChunking)
}

func TestGLiNERPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.GLiNERPipelineValidation)
}
