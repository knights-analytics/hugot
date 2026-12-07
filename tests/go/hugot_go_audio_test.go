//go:build (GO || ALL) && !TRAINING

package go_test

import (
	"testing"

	testutil "github.com/knights-analytics/hugot/tests"
)

// Zero-shot audio classification

func TestZeroShotAudioClassificationPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.ZeroShotAudioClassificationPipeline)
}

func TestZeroShotAudioClassificationPipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.ZeroShotAudioClassificationPipeline)
}

func TestZeroShotAudioClassificationPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.ZeroShotAudioClassificationPipelineValidation)
}

// Automatic speech recognition

func TestAutomaticSpeechRecognitionPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.AutomaticSpeechRecognitionPipeline)
}

func TestAutomaticSpeechRecognitionPipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.AutomaticSpeechRecognitionPipeline)
}

func TestAutomaticSpeechRecognitionPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.AutomaticSpeechRecognitionPipelineValidation)
}

// Text-to-speech

func TestTextToSpeechPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.TextToSpeechPipeline)
}

func TestTextToSpeechPipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.TextToSpeechPipeline)
}

func TestTextToSpeechPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.TextToSpeechPipelineValidation)
}

// Text-to-audio

func TestTextToAudioPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.TextToAudioPipeline)
}

func TestTextToAudioPipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.TextToAudioPipeline)
}

func TestTextToAudioPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.TextToAudioPipelineValidation)
}

// Audio classification

func TestAudioClassificationPipelineGo(t *testing.T) {
	runGoPipeline(t, testutil.AudioClassificationPipeline)
}

func TestAudioClassificationPipelineGoCuda(t *testing.T) {
	runGoPipelineCuda(t, testutil.AudioClassificationPipeline)
}

func TestAudioClassificationPipelineValidationGo(t *testing.T) {
	runGoPipelineValidation(t, testutil.AudioClassificationPipelineValidation)
}
