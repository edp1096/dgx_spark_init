package server

import (
	"context"
	"encoding/json"
	"image/color"
	"sparktalk/internal/config"
	"sparktalk/internal/db"
	"sparktalk/internal/llm"
	"strings"
	"testing"
)

func TestAssistantAvatarExplicitAndPersistent(t *testing.T) {
	s, _ := testImageServer(t)
	s.configPath = t.TempDir() + "/test.yaml"
	cfg, _, err := config.Load(s.configPath)
	if err != nil {
		t.Fatal(err)
	}
	s.cfg = cfg
	a := addReferenceFixture(t, s, "assistant", color.RGBA{R: 100, A: 255}, 64, 64)
	m, e := s.db.Messages("session")
	if e != nil {
		t.Fatal(e)
	}
	ctx := withRequestAttachments(context.Background(), "session", m)
	r := newCompletionToolRegistryForContext(ctx, s, "session", config.ToolsConfig{}, false, nil)
	calls := 0
	run := func(q, id string) error {
		b, _ := json.Marshal(map[string]string{"image_id": id, "user_request": q})
		_, err := r.execute(context.WithValue(ctx, sessionTitleRequestKey{}, q), llm.ToolCall{Function: llm.FunctionCall{Name: "assistant_avatar", Arguments: string(b)}}, nil, func(k string, p any) error {
			if k == "assistant_avatar" && p.(map[string]any)["url"] == a.URL {
				calls++
			}
			return nil
		})
		return err
	}
	for _, q := range []string{"프로필용 사진 만들어", "니 프로필 사진 변경 가능해?", "니 프로필 사진으로 바꾸지 말고", "내 프로필 사진을 변경해", "프로필 사진교체와 새로운 비율의 이미지 생성은 별개다."} {
		if run(q, a.ID) == nil {
			t.Fatal("unexpected write", q)
		}
	}
	q := "생성 이미지를 너의 프로필 사진으로 바꿔라."
	if run(q, strings.Repeat("e", 32)) == nil {
		t.Fatal("accepted unknown image")
	}
	if e := run(q, "latest_generated"); e != nil {
		t.Fatal(e)
	}
	got, _, err := config.Load(s.configPath)
	if err != nil || got.Appearance.AssistantAvatar != a.URL || got.Appearance.UserAvatar != cfg.Appearance.UserAvatar || calls != 1 {
		t.Fatalf("unexpected persisted appearance %+v %v %d", got.Appearance, err, calls)
	}
	if run(q, a.ID) == nil {
		t.Fatal("repeated write")
	}
}
func TestImageRatioOnly(t *testing.T) {
	s, _ := testImageServer(t)
	a := addReferenceFixture(t, s, "assistant", color.RGBA{R: 120, A: 255}, 80, 80)
	sample := addReferenceFixture(t, s, "user", color.RGBA{A: 255}, 680, 512)
	m, _ := s.db.Messages("session")
	m[len(m)-1].Content = "프로필 사진교체와 새로운 비율의 이미지 생성은 별개다. 내가 이미지 올려줄게. 이 비율로 하면 된다."
	ctx := withRequestAttachments(context.Background(), "session", m)
	items, _ := s.sessionImageAttachmentsForContext(ctx, "session")
	truncated := a.ID[:18] + a.ID[21:]
	if repairImageID(truncated, items) != a.ID {
		t.Fatal("truncated ID not recovered")
	}
	for _, id := range []string{truncated, a.ID, sample.ID} {
		args := imageGenerationArgs{Operation: "identity_edit", SourceImageID: id, Prompt: "wider"}
		if e := s.applyImageExample(ctx, "session", &args, items); e != nil {
			t.Fatal(e)
		}
		turn := &turnImages{sessionID: "session", requiredOriginals: requestedOriginalImagesInMessages(m)}
		inputs, err := s.validateImageReferences(context.WithValue(ctx, turnImageKey{}, turn), "session", "reference", args, items)
		if err != nil || len(inputs) != 1 || inputs[0].ID != a.ID || args.Size != "1024x768" {
			t.Fatal(inputs, err, args.Size)
		}
	}
	m[len(m)-1].Content = "업로드한 사진의 인물을 사용해"
	if !requestedOriginalImagesInMessages(m)[sample.ID] {
		t.Fatal("upload guard lost")
	}
	candidates := map[string]db.Attachment{strings.Repeat("a", 32): {}, strings.Repeat("a", 14) + "bbb" + strings.Repeat("a", 15): {}}
	if x := strings.Repeat("a", 29); repairImageID(x, candidates) != x {
		t.Fatal("ambiguous image repaired")
	}
}

func TestDirectAvatarRouting(t *testing.T) {
	ctx := withRequestAttachments(context.Background(), "session", []db.Message{{ID: 1, Role: "assistant", Attachments: []db.Attachment{{ID: "prior", MIME: "image/png"}}}, {ID: 2, Role: "user", Content: "지금거 좋네"}})
	for _, q := range []string{"생성 이미지를 너의 프로필 사진으로 바꿔라.", "지금거 좋네. 니 프로필 사진으로 교체하고, 해당 이미지를 이 비율로 맞춰봐라."} {
		if directAvatarCall(ctx, "session", q) == nil {
			t.Errorf("no routing for %q", q)
		}
	}
	for _, q := range []string{"니 프로필 변경하는 방법 알려줘", "내 프로필 사진으로 교체하지 마", "니 프로필 사진으로 바꿔도 돼?", "니 프로필 사진 바꾸지 마", "프로필 사진교체와 새로운 비율의 이미지 생성은 별개다."} {
		if directAvatarCall(ctx, "session", q) != nil {
			t.Error(q)
		}
	}
}

func TestUserAvatarDirectAndPersistent(t *testing.T) {
	s, _ := testImageServer(t)
	s.configPath = t.TempDir() + "/test.yaml"
	cfg, _, err := config.Load(s.configPath)
	if err != nil {
		t.Fatal(err)
	}
	cfg.Appearance.AssistantCrop = config.AvatarCrop{Zoom: 2, X: 0.2, Y: 0.7}
	cfg.Appearance.UserCrop = cfg.Appearance.AssistantCrop
	s.cfg = cfg
	a := addReferenceFixture(t, s, "assistant", color.RGBA{R: 200, A: 255}, 64, 64)
	m, err := s.db.Messages("session")
	if err != nil {
		t.Fatal(err)
	}
	ctx := withRequestAttachments(context.Background(), "session", m)
	r := newCompletionToolRegistryForContext(ctx, s, "session", config.ToolsConfig{}, false, nil)
	q := "내 프사로 설정."
	ctx = context.WithValue(ctx, sessionTitleRequestKey{}, q)
	call := directAvatarCall(ctx, "session", q)
	if call == nil || call.Function.Name != "user_avatar" {
		t.Fatal(call)
	}
	wrong := *call
	wrong.Function.Name = "assistant_avatar"
	if _, err = r.execute(ctx, wrong, nil, nil); err == nil {
		t.Fatal("wrong owner accepted")
	}
	event := ""
	out, err := r.execute(ctx, *call, nil, func(k string, _ any) error { event = k; return nil })
	if err != nil || event != "user_avatar" || out.FinalContent != "내 프로필 사진을 변경했습니다." {
		t.Fatal(out, err, event)
	}
	got, _, err := config.Load(s.configPath)
	if err != nil || got.Appearance.UserAvatar != a.URL || got.Appearance.AssistantAvatar != cfg.Appearance.AssistantAvatar || got.Appearance.AssistantCrop != cfg.Appearance.AssistantCrop || got.Appearance.UserCrop != config.DefaultAvatarCrop() {
		t.Fatal(got.Appearance, err)
	}
	for _, q := range []string{"내 프사 설정 방법", "내 프사로 설정하지마", "내 프사로 설정?", "네 프사로 설정", "내 프사랑 너 프사로 설정"} {
		if userAvatarChange(q) {
			t.Error(q)
		}
	}
}

func TestAvatarUploadChoice(t *testing.T) {
	upload := db.Attachment{ID: "upload", MIME: "image/png"}
	m := []db.Message{{ID: 1, Role: "assistant", Attachments: []db.Attachment{{ID: "old", MIME: "image/png"}}}, {ID: 2, Role: "user", SessionID: "session", Content: "내 프사로 설정.", Attachments: []db.Attachment{upload}}}
	route := func() *llm.ToolCall {
		return directAvatarCall(withRequestAttachments(context.Background(), "session", m), "session", m[1].Content)
	}
	if c := route(); c == nil || !strings.Contains(c.Function.Arguments, `"image_id":"upload"`) {
		t.Fatal(c)
	}
	m[1].Attachments = append(m[1].Attachments, upload)
	if route() != nil {
		t.Fatal("ambiguous upload")
	}
}

func TestUserAvatarLoopWithoutInference(t *testing.T) {
	s, _ := testImageServer(t)
	s.configPath = t.TempDir() + "/test.yaml"
	cfg, _, err := config.Load(s.configPath)
	if err != nil {
		t.Fatal(err)
	}
	s.cfg = cfg
	a := addReferenceFixture(t, s, "assistant", color.RGBA{R: 200, A: 255}, 64, 64)
	m, err := s.db.Messages("session")
	if err != nil {
		t.Fatal(err)
	}
	q := "내 프사로 설정."
	m = append(m, db.Message{Role: "user", Content: q, SessionID: "session"})
	ctx := withRequestAttachments(context.Background(), "session", m)
	out, err := runCompletionLoopForSession(s, "session", ctx, llm.New("http://127.0.0.1:9", "sample", ""), []llm.Message{{Role: "assistant", Content: "생성 완료"}, {Role: "user", Content: q}}, "sample", "none", "", config.ToolsConfig{Enabled: true, Selection: "adaptive", MaxRounds: 1}, false, func(string, any) error { return nil })
	if err != nil || out.Content != "내 프로필 사진을 변경했습니다." || s.cfg.Appearance.UserAvatar != a.URL {
		t.Fatal(err, out.Content)
	}
}
