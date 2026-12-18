package server

import (
	"bytes"
	"encoding/base64"
	"image"
	"image/color"
	"image/draw"
	"image/jpeg"
	"strings"
	"testing"
)

func TestDeepSeekFrameOrder(t *testing.T) {
	sheet := image.NewGray(image.Rect(0, 0, 2048, 1024))
	for i := 0; i < 8; i++ {
		x, y := i%4*512, i/4*512
		draw.Draw(sheet, image.Rect(x, y, x+512, y+512), image.NewUniform(color.Gray{Y: uint8(i * 30)}), image.Point{}, draw.Src)
	}
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, sheet, nil); err != nil {
		t.Fatal(err)
	}
	if len(videoFrameURLs(buf.Bytes(), false)) != 1 || len(videoFrameURLs([]byte("invalid"), true)) != 1 {
		t.Fatal("sheet fallback failed")
	}
	frames := videoFrameURLs(buf.Bytes(), true)
	if len(frames) != 8 {
		t.Fatal(len(frames))
	}
	for i, url := range frames {
		data, err := base64.StdEncoding.DecodeString(strings.TrimPrefix(url, "data:image/jpeg;base64,"))
		if err != nil {
			t.Fatal(err)
		}
		img, err := jpeg.Decode(bytes.NewReader(data))
		if err != nil {
			t.Fatal(err)
		}
		y := int(color.GrayModel.Convert(img.At(256, 256)).(color.Gray).Y)
		if img.Bounds().Dx() != 512 || img.Bounds().Dy() != 512 || y-i*30 > 2 || y-i*30 < -2 {
			t.Fatal(i, y, img.Bounds())
		}
	}
}
