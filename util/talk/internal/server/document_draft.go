package server

import (
	"context"

	"sparktalk/internal/workflows"
)

// Keep the translated snapshot separate from final outputs. Term repairs must
// never mutate a downloadable draft, or wait to expose it until review finishes.
func (s *Server) publishTranslationDraft(ctx context.Context, run *workflows.Run, units []workflows.DocumentUnit) error {
	if err := s.exportDocument(ctx, *run, units, true); err != nil {
		return err
	}
	text, _, err := s.db.DocumentOutput(run.SessionID, run.ID, "draft-output.txt")
	if err != nil {
		return err
	}
	return s.db.PublishDocumentDraft(run, []string{"draft-output.txt", "draft-output.md", "draft-output.html", "draft-output.zip"}, documentTextHash(string(text)))
}
