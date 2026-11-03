package server

import (
	"sparktalk/internal/workflows"
	"unicode/utf8"
)

// A user's complete-document request authorizes the finite planned scope. Large
// books need proportionate initial budgets; retry limits and explicit budget
// pauses still apply, and resume never silently renews an exhausted budget.
func sizeDocumentWorkBudget(task *workflows.DocumentTask, units []workflows.DocumentUnit) {
	chars := 0
	for _, unit := range units {
		for _, input := range unit.Inputs {
			chars += utf8.RuneCountInString(input.Text)
		}
	}
	task.MaxCalls = max(task.MaxCalls, len(units)*16+128)
	task.MaxOutputTokens = max(task.MaxOutputTokens, chars*8)
	task.MaxSeconds = max(task.MaxSeconds, len(units)*180)
}
