package pipelines

import (
	"testing"
	"unicode/utf8"
)

func TestUTF8SafeByteSpan(t *testing.T) {
	text := "AºB"
	tests := []struct {
		name       string
		start, end uint
		want       string
	}{
		{name: "full ordinal character", start: 1, end: 3, want: "º"},
		{name: "start inside ordinal character", start: 2, end: 3, want: "º"},
		{name: "end inside ordinal character", start: 1, end: 2, want: "º"},
		{name: "ASCII character", start: 0, end: 1, want: "A"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			start, end, err := utf8SafeByteSpan(text, test.start, test.end)
			if err != nil {
				t.Fatalf("utf8SafeByteSpan() error: %v", err)
			}
			got := text[start:end]
			if got != test.want {
				t.Fatalf("utf8SafeByteSpan() = %q, want %q", got, test.want)
			}
			if !utf8.ValidString(got) {
				t.Fatalf("utf8SafeByteSpan() returned invalid UTF-8: % x", []byte(got))
			}
		})
	}
}

func TestUTF8SafeByteSpanRejectsInvalidOffsets(t *testing.T) {
	for _, test := range []struct {
		name       string
		start, end uint
	}{
		{name: "reversed", start: 2, end: 1},
		{name: "past source", start: 0, end: 5},
	} {
		t.Run(test.name, func(t *testing.T) {
			if _, _, err := utf8SafeByteSpan("AºB", test.start, test.end); err == nil {
				t.Fatal("utf8SafeByteSpan() returned no error for invalid offsets")
			}
		})
	}
}
