package server

import "regexp"

// Avoid exposing heavy optional helpers on simple first turns. Keep the core
// web pair (web_search, web_fetch) whenever routing already selected them.
var (
	needsExternalSources    = regexp.MustCompile(`(?i)웹|인터넷|출처|조사|찾아보|검색|최근|오늘|어제|최신|올해|뉴스|날씨|시세|사실|확인해서|자료를?\s*모아|링크|사이트|크롤|수집|web|online|research|search|source|current|recent|latest|url`)
	retrievalCollectorNeed  = regexp.MustCompile(`(?i)web_collect|collector|collect\b|수집|크롤|crawl|스크랩|scrap|자바스크립트|javascript|\bjs\b|렌더|render|동적|dynamic|iframe|스크롤|scroll|전자책|ebook|뷰어|viewer|테이블|table|로그인|login|spa`)
	retrievalAttachmentNeed = regexp.MustCompile(`(?i)attachment_read|attachment|첨부|업로드|upload|파일|\bfile|이미지|image|사진|photo|그림|영상|동영상|비디오|video|음성|오디오|audio|음악|music|문서|document|pdf|docx|xlsx|pptx|epub|zip|압축|미디어|media|다운로드|download`)
)

// focusRetrieval drops optional retrieval tools that a plain first turn did
// not ask for. Core web_search/web_fetch and explicitly requested tools stay.
func focusRetrieval(text string, keep map[string]bool) {
	if !retrievalCollectorNeed.MatchString(text) {
		delete(keep, "web_collect")
	}
	if !retrievalAttachmentNeed.MatchString(text) {
		delete(keep, "attachment_read")
	}
}

// Strong single-purpose requests can mention a topic without asking for its
// tools. Keep other families discoverable. Never apply to compound actions.
var (
	chatLabelOnly = regexp.MustCompile(`^(?:이\s*)?(?:대화방?|채팅방?|방|세션)\s*(?:제목|이름)을?\s+[^.,!?\n]{1,50}(?:으)?로\s*(?:바꿔|변경|수정)(?:해)?(?:\s*(?:줘|주세요|라))?[.!~ ]*$`)
	chatMoveOnly  = regexp.MustCompile(`^(?:현재|이)\s*(?:대화방?|채팅방?|방|세션)[을를]?\s+[^.,!?\n]{1,50}(?:폴더로|밑으로|폴더에)\s*(?:옮겨|이동해)(?:\s*(?:줘|주세요|라))?[.!~ ]*$`)
	proseOnly     = regexp.MustCompile(`(?:시|수필|소설|에세이|동화)\s*(?:한\s*편)?[을를]?\s*(?:써|지어|작성해)(?:\s*(?:줘|주세요|라))?[.!~ ]*$`)
	otherAction   = regexp.MustCompile(`하고|해서|만들|만든|검색|조사|찾아|생성|제작|그려|파일|첨부|업로드|추출|편집|요약|번역해|다운로드|참조|영상|쇼츠|음성|사진|이미지|노래|재생|들려|녹음|낭독|읽어줘|보여`)
)

func focusPlainIntent(text string, selected map[string]bool) {
	if otherAction.MatchString(text) {
		return
	}
	if chatLabelOnly.MatchString(text) || chatMoveOnly.MatchString(text) {
		selected["session"] = true
		delete(selected, "document")
		delete(selected, "media")
		return
	}
	if selected["media"] && (proseOnly.MatchString(text) || historyLookup.MatchString(text) || selected["history"]) {
		for _, kind := range mediaKinds {
			if kind.pattern.MatchString(text) {
				return
			}
		}
		groups, _ := routeRules(text)
		for _, g := range groups {
			if g == "media" {
				return
			}
		}
		delete(selected, "media")
	}
}
