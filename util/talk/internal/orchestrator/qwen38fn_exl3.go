package orchestrator

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"
	"time"
)

type qwenPrefillProfile struct {
	Profile       string `json:"profile"`
	TileRows      int    `json:"tile_rows"`
	MinPairedRows int    `json:"min_paired_rows"`
	PairedCalls   int    `json:"paired_calls"`
	HCTile        []int  `json:"hc_tile"`
	Fallback      string `json:"fallback"`
}

func (p qwenPrefillProfile) matches(variant, tiles string) bool {
	switch tiles {
	case "compact-parallel-v1":
		// Original image receipts do not include the per-kernel measurements.
		return p.Profile == "" || (p.Profile == tiles && p.TileRows == 16 && p.PairedCalls == 0)
	case "paired-prefill-v2":
		return variant == qwenEXL3SC && p.Profile == tiles && p.TileRows == 32 &&
			p.MinPairedRows == 512 && p.PairedCalls >= 48 && p.Fallback == "" &&
			slices.Equal(p.HCTile, []int{128, 64, 8, 3})
	default:
		return false
	}
}

func (c *Controller) prepareQwen38FNEXL3Headroom(parent context.Context, component Component) error {
	ctx, cancel := context.WithTimeout(parent, 30*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(component.Endpoint, "/")+"/health", nil)
	if err != nil {
		return err
	}
	response, err := c.client.Do(req)
	if err != nil {
		return fmt.Errorf("TensorFold EXL3 준비 상태 확인: %w", err)
	}
	defer response.Body.Close()
	var card struct {
		OK      bool   `json:"ok"`
		Backend string `json:"backend"`
		Context int    `json:"context_length"`
	}
	if response.StatusCode != http.StatusOK || json.NewDecoder(io.LimitReader(response.Body, 1<<20)).Decode(&card) != nil || !card.OK || card.Backend != "tensorfold" || card.Context != 1048576 {
		return fmt.Errorf("TensorFold EXL3 실제 문맥이 검증된 1M 설정과 다릅니다")
	}
	out, err := executeHost(ctx, c.host(component.Host), nil, "docker", "exec", component.Container, "cat", "/runtime/runtime-profile.json")
	if err != nil {
		return fmt.Errorf("TensorFold EXL3 실제 모델 설정 확인: %w", err)
	}
	var profile struct {
		EXL3            qwenEXL3Profile    `json:"exl3_profile"`
		Model           string             `json:"model"`
		Context         int                `json:"context"`
		KV              string             `json:"kv"`
		Depth           int                `json:"depth"`
		Vision          bool               `json:"vision"`
		Confidence      float64            `json:"confidence"`
		DraftVocabulary int                `json:"draft_vocabulary"`
		ExpertTiles     string             `json:"expert_tiles"`
		Prefill         qwenPrefillProfile `json:"exl3_prefill"`
		MOEWindow       int                `json:"moe_window"`
	}
	if json.Unmarshal(out, &profile) != nil || profile.Model != component.Model || profile.Context != 1048576 || profile.KV != "int8" || profile.Depth != 5 || profile.Confidence != 0.4 || profile.DraftVocabulary != 86218 || profile.MOEWindow != 2048 || !profile.Vision {
		return fmt.Errorf("TensorFold EXL3 실제 모델·문맥·KV·MTP·비전 설정이 다릅니다")
	}
	if !profile.EXL3.matches(component) {
		return fmt.Errorf("TensorFold EXL3 가중치·NG6·MTP·Ablit 적용 상태가 선택한 설정과 다릅니다")
	}
	if !profile.Prefill.matches(component.qwenEXL3Variant(), profile.ExpertTiles) {
		return fmt.Errorf("TensorFold EXL3 프리필 커널 실행 정보가 올바르지 않습니다")
	}
	detail := "실제 문맥·Q8 KV 1M·MTP 1–5·비전을 확인했습니다."
	if profile.Prefill.TileRows == 32 {
		detail += " 긴 입력에 32행 프리필 커널을 사용합니다."
	} else if profile.Prefill.Fallback != "" {
		detail += " 32행 커널을 사용할 수 없어 16행으로 기동했습니다."
	}
	c.updateOperation(component.ID, progressInfo{Key: "native-ready", Phase: "TensorFold EXL3 1M 준비 완료", Detail: detail, Progress: 1})
	return nil
}
