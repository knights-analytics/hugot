//go:build (GO || ALL) && !TRAINING

package go_test

import (
	"os"
	"runtime"
	"testing"

	"github.com/knights-analytics/hugot"
	"github.com/knights-analytics/hugot/options"
	testutil "github.com/knights-analytics/hugot/tests"
)

func runGoPipeline(t *testing.T, run func(*testing.T, *hugot.Session), opts ...options.WithOption) {
	t.Helper()
	session, err := hugot.NewGoSession(t.Context(), opts...)
	testutil.CheckT(t, err)
	defer func() { testutil.CheckT(t, session.Destroy()) }()
	run(t, session)
}

func runGoPipelineCuda(t *testing.T, run func(*testing.T, *hugot.Session)) {
	t.Helper()
	if os.Getenv("CI") != "" {
		t.Skip("CUDA tests are not run in CI")
	}
	if !((runtime.GOOS == "linux" && (runtime.GOARCH == "amd64" || runtime.GOARCH == "arm64")) || (runtime.GOOS == "windows" && runtime.GOARCH == "amd64")) {
		t.Skip("CUDA backend is not supported on this platform")
	}
	runGoPipeline(t, run, options.WithCuda(map[string]string{"device": "0"}))
}

func runGoPipelineValidation(t *testing.T, run func(*testing.T, *hugot.Session)) {
	t.Helper()
	runGoPipeline(t, run)
}
