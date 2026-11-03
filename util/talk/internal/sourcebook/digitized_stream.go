package sourcebook

import (
	"archive/zip"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"path"
	"strings"
)

// ParseDigitizedReader reads disk-backed extraction bundles page by page. The
// original PDF and full-page crops can exceed the ordinary in-memory ZIP limit;
// only translation text and bounded figure/formula assets are retained.
func ParseDigitizedReader(input io.ReaderAt, size int64) (*Book, error) {
	if size <= 0 || size > 2<<30 {
		return nil, fmt.Errorf("digitized bundle exceeds 2 GiB")
	}
	archive, err := zip.NewReader(input, size)
	if err != nil {
		return nil, err
	}
	if len(archive.File) > 100000 {
		return nil, fmt.Errorf("too many digitized bundle entries")
	}
	files := map[string]*zip.File{}
	var expanded uint64
	for _, entry := range archive.File {
		name := entry.Name
		if strings.Contains(name, "\\") || strings.HasPrefix(name, "/") || path.Clean(name) != strings.TrimSuffix(name, "/") || strings.Contains(name, "../") {
			return nil, fmt.Errorf("unsafe digitized bundle path")
		}
		if entry.UncompressedSize64 > (8<<30)-expanded {
			return nil, fmt.Errorf("digitized bundle expansion exceeds limit")
		}
		expanded += entry.UncompressedSize64
		if entry.FileInfo().IsDir() {
			continue
		}
		if files[name] != nil || entry.Flags&1 != 0 {
			return nil, fmt.Errorf("duplicate or encrypted digitized bundle entry")
		}
		files[name] = entry
	}
	read := func(name string) ([]byte, error) {
		entry := files[name]
		if entry == nil {
			return nil, fmt.Errorf("missing digitized resource: %s", name)
		}
		if entry.UncompressedSize64 > MaxBytes {
			return nil, fmt.Errorf("digitized page resource exceeds limit")
		}
		stream, err := entry.Open()
		if err != nil {
			return nil, err
		}
		defer stream.Close()
		raw, err := io.ReadAll(io.LimitReader(stream, MaxBytes+1))
		if len(raw) > MaxBytes {
			return nil, fmt.Errorf("digitized page resource exceeds limit")
		}
		return raw, err
	}
	originalCheck := func(expected string) error {
		entry := files["original.pdf"]
		if entry == nil || entry.UncompressedSize64 > 128<<20 {
			return fmt.Errorf("digitized original is missing or exceeds limit")
		}
		stream, err := entry.Open()
		if err != nil {
			return err
		}
		defer stream.Close()
		hash := sha256.New()
		n, err := io.Copy(hash, io.LimitReader(stream, (128<<20)+1))
		if err != nil {
			return err
		}
		if n > 128<<20 || hex.EncodeToString(hash.Sum(nil)) != expected {
			return fmt.Errorf("digitized original is corrupt")
		}
		return nil
	}
	raw, err := read("manifest.json")
	if err != nil {
		return nil, err
	}
	book := &Book{Version: SnapshotVersion, Root: &Node{Tag: "article"}, Hash: digest(raw)}
	handled, err := book.digitizedArchive(raw, read, originalCheck)
	if err != nil {
		return nil, err
	}
	if !handled {
		return nil, fmt.Errorf("not a digitized archive")
	}
	book.Text = book.builder.String()
	if err = book.Validate(); err != nil {
		return nil, err
	}
	return book, nil
}
