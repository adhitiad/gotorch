package data

import (
	"bytes"
	"context"
	"io"
	"os"
	"path/filepath"
	"testing"
)

func FuzzJSONLSourceNext(f *testing.F) {
	f.Add([]byte("{\"a\":1}\n"))
	f.Add([]byte("\n{\"text\":\"hi\"}\n"))
	f.Add([]byte("not-json\n"))
	f.Fuzz(func(t *testing.T, input []byte) {
		if len(input) > 1<<20 {
			return
		}
		src := NewJSONLSourceFromReader(bytes.NewReader(input))
		defer src.Close()
		ctx := context.Background()
		for i := 0; i < 32; i++ {
			_, err := src.Next(ctx)
			if err == io.EOF {
				return
			}
			if err != nil {
				return
			}
		}
	})
}

func FuzzCSVSourceNext(f *testing.F) {
	f.Add([]byte("a,b\n1,2\n"))
	f.Add([]byte("name\n\"alice\"\n"))
	f.Add([]byte(""))
	f.Fuzz(func(t *testing.T, input []byte) {
		if len(input) > 1<<20 {
			return
		}
		src, err := NewCSVSourceFromReader(bytes.NewReader(input))
		if err != nil {
			return
		}
		defer src.Close()
		ctx := context.Background()
		for i := 0; i < 32; i++ {
			_, err := src.Next(ctx)
			if err == io.EOF {
				return
			}
			if err != nil {
				return
			}
		}
	})
}

func writeFuzzFile(dir, name string, data []byte) error {
	if len(data) > 64*1024 {
		data = data[:64*1024]
	}
	return os.WriteFile(filepath.Join(dir, name), data, 0o600)
}

func FuzzTokenizerConfigLoad(f *testing.F) {
	f.Add([]byte("{\"hello\":1}"), []byte("{\"bos_token\":\"<s>\"}"), []byte("#version: 0\na b\n"))
	f.Fuzz(func(t *testing.T, vocab, special, merges []byte) {
		if len(vocab)+len(special)+len(merges) > 256*1024 {
			return
		}
		dir := t.TempDir()
		_ = writeFuzzFile(dir, VocabJSON, vocab)
		_ = writeFuzzFile(dir, SpecialTokensMapJSON, special)
		_ = writeFuzzFile(dir, MergesTXT, merges)
		cfg, err := FromDirectory(dir)
		if err != nil {
			return
		}
		_ = cfg.VocabSize()
	})
}
