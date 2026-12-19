package server

import "testing"

func TestSingleDocumentFormat(t *testing.T) {
	tests := []struct {
		name string
		text string
		want string
	}{
		{"korean example excel", "오늘 서울 날씨와 뉴스를 검색해 엑셀로 정리해.", "xlsx"},
		{"korean word", "회의 내용을 워드 문서로 만들어줘", "docx"},
		{"korean powerpoint", "발표 내용을 파워포인트로 작성해 주세요", "pptx"},
		{"korean pdf", "시장 조사 결과를 PDF로 정리해줘", "pdf"},
		{"korean hwp", "보고서를 한글 파일로 만들어줘", "hwp"},
		{"korean hwpx", "공문을 hwpx로 생성해줘", "hwpx"},
		{"korean object creation pdf", "PDF 보고서를 만들어줘", "pdf"},
		{"korean spreadsheet", "예산안을 스프레드시트로 정리해줘", "xlsx"},
		{"korean presentation", "제안서를 프레젠테이션으로 만들어줘", "pptx"},

		{"english create pdf", "Create a PDF report of the survey results", "pdf"},
		{"english excel", "Make me an Excel spreadsheet for monthly expenses", "xlsx"},
		{"english word", "Write a Word document about the project plan", "docx"},
		{"english powerpoint", "Generate a PowerPoint presentation for the pitch", "pptx"},
		{"english hwp", "Create an HWP file with the minutes", "hwp"},
		{"english hwpx", "Please generate an HWPX document", "hwpx"},
		{"english in word", "Write the summary in Word", "docx"},
		{"english into excel", "Organize the results into an Excel file", "xlsx"},
		{"english as pdf", "Save the report as a PDF", "pdf"},
		{"english want", "I need a PDF file for the invoice", "pdf"},
		{"english microsoft word", "Create a Microsoft Word document", "docx"},
		{"english adobe pdf", "Generate an Adobe PDF report", "pdf"},

		{"case insensitive", "MAKE AN EXCEL FILE", "xlsx"},
		{"empty", "", ""},
		{"no format", "회의 내용을 문서로 정리해줘", ""},
		{"generic file", "파일로 만들어줘", ""},
		{"format only no creation", "PDF 파일이 뭐야?", ""},
		{"korean method question", "PDF로 만드는 방법 알려줘", ""},
		{"english how question", "How do I create a PDF file?", ""},
		{"ability question", "PDF로 만들 수 있어?", ""},
		{"ability statement", "엑셀로 정리할 수 있어", ""},

		{"multiple korean formats", "PDF와 엑셀로 각각 정리해줘", ""},
		{"multiple english formats", "Create a Word and PDF version", ""},
		{"multiple formats either", "Make a PDF or PowerPoint file", ""},
		{"hwp and hwpx", "hwp와 hwpx로 만들어줘", ""},
		{"multiple files korean", "PDF 파일 세 개 만들어줘", ""},
		{"multiple files english", "Create two Excel files", ""},
		{"plural pdfs", "Create PDFs for each team", ""},

		{"conversion korean", "PDF를 워드로 변환해줘", ""},
		{"conversion english", "Convert the Excel file to PDF", ""},
		{"conversion save as", "Save as PDF from this webpage", ""},
		{"conversion change to", "Change the report to Word format", ""},
		{"korean 바꿔", "보고서를 PDF로 바꿔줘", ""},

		{"attached korean", "첨부한 엑셀 파일을 정리해줘", ""},
		{"attached english", "Create a PDF from the attached file", ""},
		{"existing file korean", "기존 엑셀 파일을 PDF로 만들어줘", ""},
		{"this file korean", "이 PDF 파일을 정리해줘", ""},
		{"input excel to pdf", "Create a PDF from this Excel sheet", ""},
		{"uploaded file", "Turn the uploaded document into a Word file", ""},

		{"extraction korean", "PDF에서 텍스트 추출해줘", ""},
		{"extraction english", "Extract the tables from this PDF", ""},
		{"extraction ocr", "PDF로 OCR 해줘", ""},
		{"summary of input korean", "PDF 요약해줘", ""},
		{"summary of input english", "Make a summary of the PDF", ""},
		{"read excel", "엑셀 파일 읽고 정리해줘", ""},
		{"translate korean", "이 문서를 영어로 번역해서 PDF로 만들어줘", ""},
		{"translate english", "Translate the report and create a Word file", ""},
		{"localize", "Localize the content as a PowerPoint file", ""},

		{"edit korean", "PDF 파일을 수정해줘", ""},
		{"edit english", "Edit this Word document", ""},
		{"refactor source", "Refactor the source and write a PDF report", ""},
		{"source edit korean", "소스 코드를 고쳐서 워드 문서로 정리해줘", ""},
		{"append existing", "Append results to the Excel file", ""},
		{"make changes in pdf", "Make changes in the PDF", ""},
		{"excel formula", "Write an Excel formula for the total", ""},
		{"pdf viewer", "Create a PDF viewer application", ""},

		{"keyword is not word", "키워드 정리해서 PDF로 만들어줘", "pdf"},
		{"wordpress is not word", "워드프레스 소개서를 PDF로 만들어줘", "pdf"},
		{"korean language is not hwp", "한글로 보고서를 작성해줘", ""},
		{"english formula not file", "Write a Word macro for this", ""},
		{"hwp doc object", "한글 문서를 만들어줘", "hwp"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := singleDocumentFormat(tc.text); got != tc.want {
				t.Fatalf("singleDocumentFormat(%q) = %q, want %q", tc.text, got, tc.want)
			}
		})
	}
}
