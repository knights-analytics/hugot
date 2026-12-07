//go:build (GO || ALL) && !TRAINING

package go_test

import (
	"testing"

	testutil "github.com/knights-analytics/hugot/tests"
)

// Text classification

func TestTextClassificationPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.TextClassificationPipeline)
}

func TestTextClassificationPipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.TextClassificationPipeline)
}

func TestTextClassificationPipelineMultiGo(t *testing.T) {
	runGoPipeline(t, testutil.TextClassificationPipelineMulti)
}

func TestTextClassificationPipelineMultiGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.TextClassificationPipelineMulti)
}

func TestTextClassificationPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.TextClassificationPipelineValidation)
}

// Token classification

func TestTokenClassificationPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.TokenClassificationPipeline)
}

func TestTokenClassificationPipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.TokenClassificationPipeline)
}

func TestTokenClassificationPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.TokenClassificationPipelineValidation)
}

// AddressParse

func TestAddressParsePipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.AddressParsePipeline)
}

func TestAddressParsePipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.AddressParsePipeline)
}

func TestAddressParseAttentionPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.AddressParseAttentionPipeline)
}

func TestAddressParseAttentionPipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.AddressParseAttentionPipeline)
}

func TestAddressParsePipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.AddressParsePipelineValidation)
}

// Zero shot classification

func TestZeroShotClassificationPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.ZeroShotClassificationPipeline)
}

func TestZeroShotClassificationPipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.ZeroShotClassificationPipeline)
}

func TestZeroShotClassificationPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.ZeroShotClassificationPipelineValidation)
}

// Cross encoder

func TestCrossEncoderPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.CrossEncoderPipeline)
}

func TestCrossEncoderPipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.CrossEncoderPipeline)
}

func TestCrossEncoderPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.CrossEncoderPipelineValidation)
}

// Feature extraction

func TestRawFeatureExtractionPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.RawFeatureExtractionPipeline)
}

func TestRawFeatureExtractionPipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.RawFeatureExtractionPipeline)
}

func TestFeatureExtractionPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.FeatureExtractionPipeline)
}

func TestFeatureExtractionPipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.FeatureExtractionPipeline)
}

func TestFeatureExtractionPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.FeatureExtractionPipelineValidation)
}

func TestMultimodalFeatureExtractionPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.MultimodalFeatureExtractionPipeline)
}

func TestMultimodalFeatureExtractionPipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.MultimodalFeatureExtractionPipeline)
}

// Fill-mask

func TestFillMaskPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.FillMaskPipeline)
}

func TestFillMaskPipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.FillMaskPipeline)
}

func TestFillMaskPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.FillMaskPipelineValidation)
}

// Text generation
// These currently only run locally due to resource constraints in CI/CD

func TestTextGenerationPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.TextGenerationPipeline)
}

func TestTextGenerationPipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.TextGenerationPipeline)
}

func TestTextGenerationPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.TextGenerationPipelineValidation)
}

// Decision models (Strands export)

func TestDecisionPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.DecisionPipeline)
}

func TestDecisionPipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.DecisionPipeline)
}

func TestDecisionPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.DecisionPipelineValidation)
}

// GLiNER

func TestGLiNERPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.GLiNERPipeline)
}

func TestGLiNERPipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.GLiNERPipeline)
}

func TestGLiNERPipelineChunkingGo(t *testing.T) {
	runGoPipeline(t, testutil.GLiNERPipelineChunking)
}

func TestGLiNERPipelineChunkingGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.GLiNERPipelineChunking)
}

func TestGLiNERPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.GLiNERPipelineValidation)
}
