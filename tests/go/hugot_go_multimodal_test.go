//go:build (GO || ALL) && !TRAINING

package go_test

import (
	"testing"

	testutil "github.com/knights-analytics/hugot/tests"
)

// Document question answering

func TestDocumentQuestionAnsweringPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.DocumentQuestionAnsweringPipeline)
}

func TestDocumentQuestionAnsweringPipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.DocumentQuestionAnsweringPipeline)
}

func TestDocumentQuestionAnsweringPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.DocumentQuestionAnsweringPipelineValidation)
}

// Table question answering

func TestTableQuestionAnsweringPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.TableQuestionAnsweringPipeline)
}

func TestTableQuestionAnsweringPipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.TableQuestionAnsweringPipeline)
}

func TestTableQuestionAnsweringPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.TableQuestionAnsweringPipelineValidation)
}

func TestTableQuestionAnsweringAggregationPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.TableQuestionAnsweringAggregation)
}

func TestTableQuestionAnsweringAggregationPipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.TableQuestionAnsweringAggregation)
}

// Image-text-to-text

func TestImageTextToTextPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.ImageTextToTextPipeline)
}

func TestImageTextToTextPipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.ImageTextToTextPipeline)
}

func TestImageTextToTextPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.ImageTextToTextPipelineValidation)
}

// Keypoint matching

func TestKeypointMatchingPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.KeypointMatchingPipeline)
}

func TestKeypointMatchingPipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.KeypointMatchingPipeline)
}

func TestKeypointMatchingPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.KeypointMatchingPipelineValidation)
}

// AnyToAny

func TestAnyToAnyPhiPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.AnyToAnyPhiPipeline)
}

func TestAnyToAnyPhiPipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.AnyToAnyPhiPipeline)
}

func TestAnyToAnyPhiPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.AnyToAnyPhiPipelineValidation)
}

func TestAnyToAnyJanusImagePipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.AnyToAnyJanusImagePipeline)
}

func TestAnyToAnyJanusImagePipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.AnyToAnyJanusImagePipeline)
}

func TestAnyToAnyJanusImagePipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.AnyToAnyJanusImagePipelineValidation)
}

func TestAnyToAnyLFMAudioPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.AnyToAnyLFMAudioPipeline)
}

func TestAnyToAnyLFMAudioPipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.AnyToAnyLFMAudioPipeline)
}

func TestAnyToAnyLFMAudioPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.AnyToAnyLFMAudioPipelineValidation)
}
