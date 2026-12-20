package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"sort"
	"strings"
	"sync"

	"sparktalk/internal/config"
	"sparktalk/internal/db"
	"sparktalk/internal/llm"
	"sparktalk/internal/performance"
	"sparktalk/internal/skills"
	"sparktalk/internal/workflows"
)

type completionResult struct {
	Performance *performance.Summary
	Report      *workflows.Report
	Content     string
	Reasoning   string
	ToolTrace   []db.ToolEvent
	Attachments []db.Attachment
}

type eventEmitter func(event string, payload any) error

const toolLimitFinalInstruction = "The tool execution limit has been reached. Do not request or imitate any more tool calls and do not output tool protocol markup. Give a concise final answer using only the tool results already present. If more inspection is necessary, say so plainly. Separate verified facts, estimates, and unknowns. Never invent dates, schedules, roster changes, source titles, or URLs to fill missing evidence. Do not present predictions as confirmed. Cite actual supporting URLs from the available results; if the evidence is insufficient, provide a partial answer and identify what remains unverified."
const emptyFinalRetryInstruction = "Your previous response ended during reasoning without a final answer. Do not reason further or call tools. Give the final answer now using only the conversation and tool results already present."

var toolProtocolBlock = regexp.MustCompile(`(?is)<tool_call\b[^>]*>.*?</tool_call>`)
var danglingToolProtocol = regexp.MustCompile(`(?is)<tool_call\b[^>]*>.*$`)

func runCompletionLoop(
	ctx context.Context,
	client *llm.Client,
	messages []llm.Message,
	model, reasoningEffort string,
	systemPrompt string,
	toolConfig config.ToolsConfig,
	toolsEnabled bool,
	emit eventEmitter,
) (completionResult, error) {
	return runCompletionLoopForServer(nil, ctx, client, messages, model, reasoningEffort, systemPrompt, toolConfig, toolsEnabled, emit)
}

func runCompletionLoopForServer(
	server *Server,
	ctx context.Context,
	client *llm.Client,
	messages []llm.Message,
	model, reasoningEffort string,
	systemPrompt string,
	toolConfig config.ToolsConfig,
	toolsEnabled bool,
	emit eventEmitter,
) (completionResult, error) {
	return runCompletionLoopForSession(server, "", ctx, client, messages, model, reasoningEffort, systemPrompt, toolConfig, toolsEnabled, emit)
}

func runCompletionLoopForSession(
	server *Server,
	sessionID string,
	ctx context.Context,
	client *llm.Client,
	messages []llm.Message,
	model, reasoningEffort string,
	systemPrompt string,
	toolConfig config.ToolsConfig,
	toolsEnabled bool,
	emit eventEmitter,
) (completionResult, error) {
	return runCompletionLoopForSessionWithMedia(server, sessionID, ctx, client, messages, model, reasoningEffort, systemPrompt, toolConfig, toolsEnabled, emit, nil)
}

func runCompletionLoopForSessionWithMedia(
	server *Server,
	sessionID string,
	ctx context.Context,
	client *llm.Client,
	messages []llm.Message,
	model, reasoningEffort string,
	systemPrompt string,
	toolConfig config.ToolsConfig,
	toolsEnabled bool,
	emit eventEmitter,
	mediaSink mediaAttachmentSink,
) (completionResult, error) {
	stage, inStage := ctx.Value(workflowStageKey{}).(*workflowStage)
	if !inStage && ctx.Value(steeringContinuationKey{}) != true {
		marker, goal := workflowMarker(messages)
		if marker != "" {
			return server.runWorkflow(ctx, sessionID, marker, goal, messages, client, model, reasoningEffort, systemPrompt, toolConfig, toolsEnabled, emit, mediaSink)
		}
	}
	if images, ok := ctx.Value(turnImageKey{}).(*turnImages); !ok || images.sessionID != sessionID {
		ctx = context.WithValue(ctx, turnImageKey{}, &turnImages{sessionID: sessionID, items: make(map[string]db.Attachment), requiredOriginals: requestedOriginalImagesForContext(ctx, server, sessionID)})
	}
	// Tool-produced image/user messages must not authorize conversation changes.
	ctx = context.WithValue(ctx, sessionTitleRequestKey{}, currentTitleRequestText(messages))
	ctx = context.WithValue(ctx, documentTurnEffortKey{}, reasoningEffort)
	registry := newCompletionToolRegistryForContext(turnToolContext(ctx, model, messages), server, sessionID, toolConfig, routeWebEnabled(toolConfig.Selection, messages, toolsEnabled), mediaSink)
	var allowedWorkflows map[string]bool
	if inStage {
		for name := range stage.Skills {
			if _, ok := registry.skills[name]; !ok {
				return completionResult{}, fmt.Errorf("단계 스킬 %s에 필요한 도구가 없거나 스킬이 비활성입니다", name)
			}
		}
		for name := range registry.skills {
			delete(registry.skills, name)
		}
		for name, item := range stage.Skills {
			registry.skills[name] = item
		}
		currentSkills := []skills.Skill{}
		for _, item := range stage.Skills {
			currentSkills = append(currentSkills, item)
		}
		sort.Slice(currentSkills, func(i, j int) bool { return currentSkills[i].Name < currentSkills[j].Name })
		for i, definition := range registry.definitions {
			if definition.Function.Name == "skill_view" {
				registry.definitions[i] = skillViewDefinition(currentSkills)
			}
		}
		for i, instruction := range registry.prompts {
			if strings.HasPrefix(instruction, "On-demand SparkTalk skills are available.") {
				registry.prompts[i] = skillIndexPrompt(currentSkills)
			}
		}
		registry.definitions = append(registry.definitions, workflowReportTool())
	} else {
		var err error
		allowedWorkflows, err = registry.addWorkflowStart(server, toolConfig.SkillsEnabled, messages)
		if err != nil {
			return completionResult{}, err
		}
	}

	if run, ok := ctx.Value(contextRunKey{}).(*contextRun); ok {
		run.state.Skills = nil
		run.state.SkillTokens = 0
	}
	trace, selectErr := registry.selectSkills(ctx, messages)
	if selectErr != nil {
		return completionResult{}, selectErr
	}
	for i, record := range trace {
		id := fmt.Sprintf("selected-skill-%d", i)
		if err := emit("tool_start", map[string]any{"id": id, "name": record.Name, "arguments": record.Arguments}); err != nil {
			return completionResult{}, err
		}
		if err := emit("tool_result", map[string]any{"id": id, "name": record.Name, "arguments": record.Arguments, "result": record.Result, "error": ""}); err != nil {
			return completionResult{}, err
		}
	}
	var plan *routePlan
	if inStage {
		plan = stageRoute(toolConfig.Selection, stage, registry)
	} else if ctx.Value(steeringContinuationKey{}) != true && len(turnFrom(ctx).appliedInputs()) == 0 {
		if run, ok := ctx.Value(contextRunKey{}).(*contextRun); ok {
			plan = run.state.ToolSelection
		} else {
			plan = server.planTools(ctx, toolConfig.Selection, messages, registry, false)
		}
	}
	if err := ctx.Err(); err != nil {
		return completionResult{}, err
	}
	original := registry
	filtered := plan.apply(&registry)
	useTools := len(original.definitions) > 0
	organize := !inStage && registry.handlers["session_title"] != nil && registry.handlers["session_folder"] != nil && wantsSessionOrganization(currentTitleRequestText(messages))
	if organize {
		systemPrompt += "\n" + organizeHint
	}
	checkedOrganization := false
	// SGLang accepts only one system message and requires it at index zero.
	referencePolicy, _ := ctx.Value(referencePolicyKey{}).(bool)
	conversation := assembleModelConversation(systemPrompt, messages, registry.prompts, toolConfig.MaxRounds*3, referencePolicy)
	conversation = retainLatestVideoInput(conversation)
	for _, input := range turnFrom(ctx).appliedInputs() {
		conversation = append(conversation, llm.Message{Role: "user", Content: input.Content})
	}

	// Restore the original allowed tools only once. Preserve every completed
	// tool result and every steering input. Re-budget in the normal request path.
	replaceTools := func(history []llm.Message, next completionToolRegistry) []llm.Message {
		registry = next
		full := assembleModelConversation(systemPrompt, messages, registry.prompts, 0, referencePolicy)
		if len(full) > 0 && full[0].Role == "system" {
			if len(history) > 0 && history[0].Role == "system" {
				history[0] = full[0]
			} else {
				history = append([]llm.Message{full[0]}, history...)
			}
		}
		return history
	}
	expand := func(history []llm.Message) []llm.Message {
		if !filtered {
			return history
		}
		filtered = false
		return replaceTools(history, original)
	}
	refs := make(map[string]int64)
	toolRounds := 0
	guard := &repeatRecovery{client: client, emit: emit, enabled: !inStage && client.IsDeepSeekV4()}
	if guard.enabled && server != nil {
		cfg, _ := server.snapshot()
		guard.penalties = cfg.Model.DeepSeekPenalties
	}
	request := func(input []llm.Message, effort string, definitions []llm.Tool, receiver func(string, string) error) (llm.StreamResult, error) {
		current := input
		result, err := steeredRequest(ctx, &current, inStage, emit, func(requestCtx context.Context, messages []llm.Message) (llm.StreamResult, error) {
			if filtered && len(turnFrom(ctx).appliedInputs()) > 0 && toolRounds < toolConfig.MaxRounds && definitions != nil {
				current = expand(current)
				messages = current
				definitions = registry.definitions
			}
			if guard.enabled {
				guard.intentional = intentionalRepetition.MatchString(currentTitleRequestText(messages))
			}
			once := func(messages []llm.Message, effort string, definitions []llm.Tool, receiver func(string, string) error) (llm.StreamResult, error) {
				input := client.InputMessages(messages)
				if toolRounds > 0 && workflowStartOverBudget(requestCtx, input, definitions) {
					definitions = definitions[:len(definitions)-1]
					registry.definitions = definitions
				}
				prepared, err := updateRequestContext(requestCtx, input, definitions, refs, emit)
				if err != nil {
					return llm.StreamResult{}, err
				}
				copy(messages, prepared)
				if server != nil {
					if err := emit("response_status", map[string]string{"stage": "model_wait", "label": "모델 첫 응답 대기 중"}); err != nil {
						return llm.StreamResult{}, err
					}
				}
				result, err := guard.stream(requestCtx, prepared, model, effort, definitions, receiver)
				emitContextUsage(requestCtx, result.Usage, emit)
				return result, err
			}
			result, err := continueLimitedText(requestCtx, messages, effort, definitions, receiver, once, !inStage)
			if !inStage && errors.Is(err, llm.ErrOutputLimit) && result.FinishReason == "length" && strings.TrimSpace(result.Content) == "" && strings.TrimSpace(result.Reasoning) != "" && len(result.ToolCalls) == 0 {
				return finishLimitedReasoning(requestCtx, guard, messages, model, effort, result, receiver, emit)
			}
			if err == nil {
				result, err = recoverEmptyFinal(requestCtx, guard, messages, model, result, receiver)
			}
			return result, err
		})
		conversation = current
		return result, err
	}
	if !useTools {
		result, err := request(conversation, reasoningEffort, nil, textEmitter(emit))
		return completionResult{Content: result.Content, Reasoning: result.Reasoning, ToolTrace: trace}, err
	}

	var allReasoning strings.Builder
	outputAttachments := []db.Attachment{}
	procedureRounds := 0
	recovery := &mediaRecovery{inputs: len(turnFrom(ctx).appliedInputs())}
	execute := recovery.execute(func(ctx context.Context, call llm.ToolCall, history []llm.Message, emit eventEmitter) (registeredToolResult, error) {
		return registry.execute(ctx, call, history, emit)
	})
	var routedClip *llm.ToolCall
	routedDocumentID := ""
	if !inStage && (registry.handlers["assistant_avatar"] != nil || registry.handlers["user_avatar"] != nil) && ctx.Value(steeringContinuationKey{}) != true && len(turnFrom(ctx).appliedInputs()) == 0 {
		routedClip = directAvatarCall(ctx, sessionID, currentTitleRequestText(messages))
	}
	if !inStage && server != nil && routedClip == nil && toolConfig.Enabled && ctx.Value(steeringContinuationKey{}) != true && len(turnFrom(ctx).appliedInputs()) == 0 {
		var routeErr error
		routedClip, routeErr = server.registerHancom(ctx, &registry, sessionID, client, model, currentTitleRequestText(messages))
		if routeErr != nil {
			return completionResult{}, routeErr
		}
		if routedClip != nil {
			routedDocumentID = routedClip.ID
		}
	}
	if !inStage && server != nil && routedClip == nil && registry.handlers["document_task"] != nil {
		var err error
		routedClip, err = server.routeDocumentIntent(ctx, sessionID, messages, client, model)
		if err != nil {
			return completionResult{}, err
		}
		if routedClip != nil {
			routedDocumentID = routedClip.ID
		}
	}
	if !inStage && server != nil && routedClip == nil && registry.handlers["voice_tools"] != nil {
		var err error
		routedClip, err = server.routeVoiceIntent(ctx, sessionID, messages, client, model)
		if err != nil {
			return completionResult{}, err
		}
	}
	if !inStage && server != nil && routedClip == nil && registry.handlers["clip_produce"] != nil {
		var err error
		routedClip, err = server.routeClipIntent(ctx, sessionID, messages, client, model)
		if err != nil {
			return completionResult{}, err
		}
	}
	if !inStage && server != nil && routedClip == nil && registry.handlers["shorts_generate"] != nil {
		var err error
		routedClip, err = server.routeShortsIntent(ctx, sessionID, messages, client, model)
		if err != nil {
			return completionResult{}, err
		}
	}
	for {
		if pendingHeadCall(ctx) == nil {
			if notice := headPlanFailureNotice(ctx); notice != "" {
				if err := emit("delta", map[string]string{"delta": notice}); err != nil {
					return completionResult{}, err
				}
				out := completionResult{Content: notice, Reasoning: allReasoning.String(), ToolTrace: trace, Attachments: outputAttachments}
				if inStage {
					out.Report = &workflows.Report{Status: "failed", Summary: notice}
				}
				return out, nil
			}
		}
		if recovery.exhausted() && len(turnFrom(ctx).appliedInputs()) != recovery.inputs {
			*recovery = mediaRecovery{inputs: len(turnFrom(ctx).appliedInputs())}
		}
		if (toolRounds >= toolConfig.MaxRounds || recovery.exhausted()) && !inStage {
			instruction := toolLimitFinalInstruction
			if recovery.exhausted() {
				instruction = mediaRecoveryFinalInstruction
			}
			conversation = append(conversation, llm.Message{Role: "user", Content: instruction})
			finalEmitter := func(kind, text string) error {
				if kind == "reasoning" {
					return emit(kind, map[string]string{"delta": text})
				}
				return nil
			}
			result, err := request(conversation, reasoningEffort, nil, finalEmitter)
			if allReasoning.Len() > 0 && result.Reasoning != "" {
				allReasoning.WriteString("\n\n")
			}
			allReasoning.WriteString(result.Reasoning)
			content, leaked := cleanToolProtocol(result.Content)
			if pendingHeadCall(ctx) != nil {
				content = "도구 실행 한도에 도달해 얼굴 보정 계획이 완료되지 않았습니다. 현재 이미지는 중간 결과입니다."
			} else if notice := headPlanFailureNotice(ctx); notice != "" {
				content = notice
			}
			if recovery.exhausted() && (content == "" || leaked) {
				content = "영상 가져오기에 실패했고 복구 시도를 중단했습니다. 영상·전사를 확보하지 못해 전체 내용을 요약할 수 없습니다. 도구에 표시된 미디어 서비스 오류를 해결해야 합니다."
			}
			if leaked && content == "" {
				content = fmt.Sprintf("추가 도구 호출이 필요하지만 실행 한도(%d회)에 도달했습니다. 최대 호출 라운드를 늘리거나 새 요청으로 계속해 주세요.", toolConfig.MaxRounds)
			}
			if content != "" {
				if emitErr := emit("delta", map[string]string{"delta": content}); emitErr != nil {
					return completionResult{Content: content, Reasoning: allReasoning.String(), ToolTrace: trace, Attachments: outputAttachments}, emitErr
				}
			}
			if err == nil && !recovery.exhausted() {
				guidance := "설정 > 기능에서 최대 호출 라운드를 늘리거나 이어서 요청하세요."
				if toolConfig.MaxRounds >= 1024 {
					guidance = "설정 가능한 최대값에 도달했습니다. 추가 작업은 이어서 요청하세요."
				}
				err = fmt.Errorf("도구 실행 한도(%d라운드)에 도달했습니다. 마지막 응답은 확보된 결과로 정리했습니다. %s", toolConfig.MaxRounds, guidance)
			}
			return completionResult{Content: content, Reasoning: allReasoning.String(), ToolTrace: trace, Attachments: outputAttachments}, err
		}
		// Templates put the tool list before the conversation. Keep it stable for
		// prefix reuse across ordinary rounds. Dispatch enforces start eligibility.
		definitions := registry.definitions
		if inStage && (toolRounds >= toolConfig.MaxRounds || recovery.exhausted()) {
			definitions = []llm.Tool{workflowReportTool()}
			conversation = append(conversation, llm.Message{Role: "user", Content: "No more work-tool rounds are available. Submit workflow_report now using existing evidence. If this stage is incomplete, report blocked or failed honestly."})
		}
		pendingHead := pendingHeadCall(ctx)
		pendingOrganization := ""
		if organize && !checkedOrganization && pendingHead == nil && len(turnFrom(ctx).appliedInputs()) == 0 && !turnFrom(ctx).hasPending() {
			pendingOrganization = missingOrganization(trace)
		}
		guardHeadCompletion := pendingHead != nil || headPlanFailureNotice(ctx) != "" || pendingOrganization != ""
		modelEmitter := textEmitter(emit)
		if guardHeadCompletion {
			modelEmitter = func(kind, text string) error {
				if kind == "delta" {
					return nil
				}
				return emit(kind, map[string]string{"delta": text})
			}
		}
		var result llm.StreamResult
		var err error
		if routedClip != nil {
			result.ToolCalls = []llm.ToolCall{*routedClip}
			routedClip = nil
		} else {
			result, err = request(conversation, reasoningEffort, definitions, modelEmitter)
		}
		if err != nil {
			if allReasoning.Len() > 0 && result.Reasoning != "" {
				allReasoning.WriteString("\n\n")
			}
			allReasoning.WriteString(result.Reasoning)
			return completionResult{Content: result.Content, Reasoning: allReasoning.String(), ToolTrace: trace, Attachments: outputAttachments}, err
		}
		if pendingHead != nil {
			calls := make([]llm.ToolCall, 0, len(result.ToolCalls))
			selected := false
			for _, call := range result.ToolCalls {
				var a imageGenerationArgs
				if call.Function.Name == "image_generate" && json.Unmarshal([]byte(call.Function.Arguments), &a) == nil && a.Operation == "head_swap" {
					if selected {
						continue
					}
					selected = true
					// The declared plan owns the subject/reference pairing and latest
					// base. The model cannot accidentally swap the reference IDs later.
					call.Function.Arguments = pendingHead.Function.Arguments
				}
				calls = append(calls, call)
			}
			result.ToolCalls = calls
		}
		if pendingHead != nil && (len(result.ToolCalls) == 0 || (inStage && len(result.ToolCalls) == 1 && result.ToolCalls[0].Function.Name == "workflow_report" && strings.Contains(result.ToolCalls[0].Function.Arguments, `"completed"`))) {
			// Completion text cannot bypass the declared correction plan. Execute
			// through the normal tool path so admission, trace and media events apply.
			result.Content = ""
			result.ToolCalls = []llm.ToolCall{*pendingHead}
		}
		if filtered && len(result.ToolCalls) > 0 {
			// Reject the entire batch before any side effect. Ask for a fresh call
			// with the full schema rather than dispatching guessed arguments.
			retry := false
			for _, call := range result.ToolCalls {
				if registry.handlers[call.Function.Name] == nil && call.Function.Name != "workflow_start" && !(inStage && call.Function.Name == "workflow_report") {
					if original.handlers[call.Function.Name] == nil {
						return completionResult{ToolTrace: trace}, fmt.Errorf("사용할 수 없는 도구입니다: %s", call.Function.Name)
					}
					retry = true
				}
			}
			if retry {
				conversation = expand(conversation)
				continue
			}
		}
		for _, call := range result.ToolCalls {
			if call.Function.Name == "workflow_report" && inStage {
				if len(result.ToolCalls) != 1 {
					return completionResult{}, fmt.Errorf("단계 보고는 다른 도구 호출과 분리해야 합니다")
				}
				var report workflows.Report
				if json.Unmarshal([]byte(call.Function.Arguments), &report) != nil || (report.Status != "completed" && report.Status != "blocked" && report.Status != "failed") {
					return completionResult{}, fmt.Errorf("잘못된 단계 완료 보고입니다")
				}
				if notice := headPlanFailureNotice(ctx); notice != "" && report.Status == "completed" {
					report.Status = "failed"
					report.Summary = notice
				}
				return completionResult{Content: report.Summary, Reasoning: mergeReasoning(allReasoning.String(), result.Reasoning), ToolTrace: trace, Attachments: outputAttachments, Report: &report}, nil
			}
			if call.Function.Name == "workflow_start" && !inStage {
				if len(result.ToolCalls) != 1 || toolRounds > 0 {
					return completionResult{}, fmt.Errorf("작업 절차 시작은 다른 도구 호출과 분리해야 합니다")
				}
				var args struct {
					Name string `json:"name"`
				}
				if json.Unmarshal([]byte(call.Function.Arguments), &args) != nil || !allowedWorkflows[args.Name] {
					return completionResult{}, fmt.Errorf("작업 절차 선택이 잘못됐습니다")
				}
				_, goal := workflowMarker(messages)
				return server.runWorkflow(ctx, sessionID, "@workflow:"+args.Name, goal, messages, client, model, reasoningEffort, systemPrompt, toolConfig, toolsEnabled, emit, mediaSink)
			}
		}
		if inStage && toolRounds >= toolConfig.MaxRounds && len(result.ToolCalls) > 0 {
			return completionResult{Reasoning: allReasoning.String(), ToolTrace: trace}, fmt.Errorf("단계의 도구 실행 한도에 도달했습니다")
		}
		if len(result.ToolCalls) == 0 && pendingOrganization != "" && len(turnFrom(ctx).appliedInputs()) == 0 && !turnFrom(ctx).hasPending() && headPlanFailureNotice(ctx) == "" {
			checkedOrganization = true
			// Discard the premature final draft before it reaches the UI. Reuse
			// completed tool results and the original, unmodified user instruction.
			conversation = append(conversation, llm.Message{Role: "user", ReferenceContext: true, Content: "Completion check: missing " + pendingOrganization + ". Recheck the original request. If explicitly requested and unambiguous, call only the missing operations. Never repeat completed work. Then give the full answer using the existing results. If unsure, ask for clarification."})
			continue
		}
		if len(result.ToolCalls) == 0 {
			if allReasoning.Len() > 0 && result.Reasoning != "" {
				allReasoning.WriteString("\n\n")
			}
			allReasoning.WriteString(result.Reasoning)
			content, _ := cleanToolProtocol(result.Content)
			if notice := headPlanFailureNotice(ctx); notice != "" {
				content = notice
			}
			if guardHeadCompletion && content != "" {
				if emitErr := emit("delta", map[string]string{"delta": content}); emitErr != nil {
					return completionResult{}, emitErr
				}
			}
			return completionResult{Content: content, Reasoning: allReasoning.String(), ToolTrace: trace, Attachments: outputAttachments}, err
		}
		if allReasoning.Len() > 0 && result.Reasoning != "" {
			allReasoning.WriteString("\n\n")
		}
		allReasoning.WriteString(result.Reasoning)

		conversation = append(conversation, llm.Message{
			Role: "assistant", Content: result.Content, ToolCalls: result.ToolCalls,
			ReasoningContent: result.Reasoning,
		})
		toolFollowups := make([]llm.Message, 0, 1)
		deferred := []*workflows.Run{}
		deferredEvidence := []string{}
		finalToolContent := ""
		var loadFamilies []string
		var batch []webOutcome
		for i, call := range result.ToolCalls {
			if len(batch) == 0 {
				if err := ctx.Err(); err != nil {
					return completionResult{Reasoning: allReasoning.String(), ToolTrace: trace, Attachments: outputAttachments}, err
				}
				// Active media recovery counts attempts sequentially, including failures.
				if count := webBatchSize(result.ToolCalls[i:]); count > 1 && !recovery.active {
					var batchErr error
					batch, batchErr = runWebBatch(ctx, result.ToolCalls[i:i+count], conversation, emit, registry.execute)
					if batchErr != nil {
						return completionResult{Reasoning: allReasoning.String(), ToolTrace: trace, Attachments: outputAttachments}, batchErr
					}
				} else if err := toolStart(emit, call); err != nil {
					return completionResult{Reasoning: allReasoning.String(), ToolTrace: trace}, err
				}
			}
			var output strings.Builder
			var outputMu sync.Mutex
			toolEmit := func(event string, payload any) error {
				outputMu.Lock()
				defer outputMu.Unlock()
				if event == "tool_output" {
					raw, _ := json.Marshal(payload)
					var data struct {
						Delta string `json:"delta"`
					}
					if json.Unmarshal(raw, &data) == nil && output.Len()+len(data.Delta) <= 64<<10 {
						output.WriteString(data.Delta)
					}
				}
				return emit(event, payload)
			}
			var execution registeredToolResult
			var toolErr error
			if len(batch) > 0 {
				execution, toolErr = batch[0].result, batch[0].err
				batch = batch[1:]
			} else {
				execution, toolErr = executeTurnTool(ctx, call, conversation, toolEmit, execute)
			}
			if toolErr == nil && execution.loadFamily != "" {
				loadFamilies = append(loadFamilies, execution.loadFamily)
			}
			if toolErr == nil && len(result.ToolCalls) == 1 && !inStage {
				finalToolContent = execution.FinalContent
			}
			if toolErr == nil && execution.DeferredDocument != nil {
				deferred = append(deferred, execution.DeferredDocument)
				deferredEvidence = append(deferredEvidence, call.ID)
			}
			failHeadCall(ctx, call, toolErr)
			toolResult := execution.Result
			toolFollowups = append(toolFollowups, execution.Followups...)
			if toolErr == nil && execution.Attachment != nil && !execution.AttachmentEmitted {
				if emitErr := emit("media_attached", *execution.Attachment); emitErr != nil {
					return completionResult{Reasoning: allReasoning.String(), ToolTrace: trace}, emitErr
				}
			}
			if toolErr == nil {
				for _, attachment := range execution.Attachments {
					outputAttachments = append(outputAttachments, attachment)
					payload := map[string]any{"id": attachment.ID, "name": attachment.Name, "mime": attachment.MIME, "size": attachment.Size, "url": attachment.URL, "target_role": "assistant"}
					if emitErr := emit("media_attached", payload); emitErr != nil {
						return completionResult{Reasoning: allReasoning.String(), ToolTrace: trace}, emitErr
					}
				}
			}
			outputMu.Lock()
			recordedOutput := output.String()
			outputMu.Unlock()
			record := db.ToolEvent{Name: call.Function.Name, Arguments: call.Function.Arguments, Result: toolResult, Output: recordedOutput}
			if toolErr != nil {
				record.Error = toolErr.Error()
				data, _ := json.Marshal(map[string]string{"error": toolErr.Error()})
				toolResult = string(data)
			}
			if server != nil && server.db != nil && sessionID != "" {
				var anchor int64
				if run, ok := ctx.Value(contextRunKey{}).(*contextRun); ok {
					anchor = run.state.ActiveEnd
				}
				id, archiveErr := server.db.ArchiveContextTool(sessionID, call.Function.Name, toolResult, anchor)
				if archiveErr == nil {
					if call.Function.Name != "skill_view" {
						refs[call.ID] = id
					}
					record.ArchiveID = id
				}
			}
			if inStage && call.Function.Name != "skill_view" {
				stage.Evidence = append(stage.Evidence, workflows.Evidence{ID: call.ID, Tool: record.Name, Arguments: record.Arguments, Result: record.Result, Error: record.Error})
			}
			trace = append(trace, record)
			if err := emit("tool_result", map[string]any{
				"id": call.ID, "name": call.Function.Name, "arguments": call.Function.Arguments,
				"result": record.Result, "error": record.Error,
			}); err != nil {
				return completionResult{Reasoning: allReasoning.String(), ToolTrace: trace}, err
			}
			conversation = append(conversation, llm.Message{
				Role: "tool", Content: toolResult, ToolCallID: call.ID,
			})
			if call.ID == routedDocumentID && toolErr != nil {
				// A failed background start must not fall back to generating the book in chat.
				return completionResult{ToolTrace: trace}, toolErr
			}
		}
		if finalToolContent != "" && !turnFrom(ctx).hasPending() {
			if err := emit("delta", map[string]string{"delta": finalToolContent}); err != nil {
				return completionResult{}, err
			}
			return completionResult{Content: finalToolContent, Reasoning: allReasoning.String(), ToolTrace: trace, Attachments: outputAttachments}, nil
		}
		if len(deferred) > 0 {
			label := "문서 처리"
			switch deferred[0].Document.Kind {
			case "translate":
				label = "번역"
			case "summarize":
				label = "요약"
			case "compare":
				label = "자료 비교"
			}
			content := label + " 작업을 시작했습니다. 대화방의 작업 진행에서 진행 상황과 결과를 확인할 수 있습니다."
			if len(deferred) == 1 {
				switch deferred[0].Status {
				case "completed":
					content = "문서 작업이 완료됐습니다. 대화방의 작업 진행에서 결과를 받을 수 있습니다."
				case "paused", "waiting_model":
					content = "저장된 문서 작업이 대기 또는 일시정지 상태입니다. 대화방의 작업 진행에서 상태를 확인하고 재개할 수 있습니다."
				case "needs_review":
					content = "문서 작업에 검토할 항목이 있습니다. 대화방의 작업 진행에서 상태와 결과를 확인할 수 있습니다."
				}
			}
			if len(deferred) > 1 {
				content = fmt.Sprintf("문서 작업 %d개를 시작했습니다. 대화방의 작업 진행에서 진행 상황과 결과를 확인할 수 있습니다.", len(deferred))
			}
			for _, run := range deferred {
				if err := emit("workflow", *run); err != nil {
					return completionResult{Content: content, Reasoning: allReasoning.String(), ToolTrace: trace, Attachments: outputAttachments}, err
				}
			}
			if err := emit("delta", map[string]string{"delta": content}); err != nil {
				return completionResult{Content: content, Reasoning: allReasoning.String(), ToolTrace: trace, Attachments: outputAttachments}, err
			}
			out := completionResult{Content: content, Reasoning: allReasoning.String(), ToolTrace: trace, Attachments: outputAttachments}
			if inStage {
				out.Report = &workflows.Report{Status: "blocked", Summary: content, Handoff: "Background document task is running; inspect its saved status/results before resuming this procedure.", Evidence: deferredEvidence}
			}
			return out, nil
		}
		// Every tool result must immediately follow the assistant tool_calls
		// message. Add model-facing media only after all results, otherwise a
		// multi-tool response would produce an invalid role sequence.
		conversation = append(conversation, toolFollowups...)
		conversation = retainLatestVideoInput(conversation)
		if filtered && len(loadFamilies) > 0 {
			plan = plan.withFamilies(loadFamilies)
			next := original
			if plan.apply(&next) {
				conversation = replaceTools(conversation, next)
			} else {
				conversation = expand(conversation)
			}
		}
		onlySkills := len(result.ToolCalls) > 0
		for _, call := range result.ToolCalls {
			if call.Function.Name != "skill_view" && (call.Function.Name != "talk_control" || len(loadFamilies) == 0) {
				onlySkills = false
			}
		}
		if filtered {
			for _, call := range result.ToolCalls {
				if call.Function.Name == "skill_view" && !registry.coversSkill(call.Function.Arguments) {
					conversation = expand(conversation)
					break
				}
			}
		}
		if onlySkills {
			procedureRounds++
			if procedureRounds > 16 {
				return completionResult{Reasoning: allReasoning.String(), ToolTrace: trace}, fmt.Errorf("스킬을 반복해서 불러와 작업을 중단했습니다")
			}
		} else {
			toolRounds++
		}
	}
}

// retainLatestVideoInput enforces the conservative one-video contract used by
// the local multimodal servers. Visible history remains untouched; this only
// removes older raw video parts from the request assembled for the model.
func retainLatestVideoInput(messages []llm.Message) []llm.Message {
	keptVideo := false
	out := append([]llm.Message(nil), messages...)
	for messageIndex := len(out) - 1; messageIndex >= 0; messageIndex-- {
		parts, ok := out[messageIndex].Content.([]map[string]any)
		if !ok {
			continue
		}
		filtered := make([]map[string]any, 0, len(parts))
		for partIndex := len(parts) - 1; partIndex >= 0; partIndex-- {
			part := parts[partIndex]
			if part["type"] == "video_url" {
				if out[messageIndex].Role != "user" || keptVideo {
					continue
				}
				keptVideo = true
			}
			filtered = append(filtered, part)
		}
		for left, right := 0, len(filtered)-1; left < right; left, right = left+1, right-1 {
			filtered[left], filtered[right] = filtered[right], filtered[left]
		}
		out[messageIndex].Content = filtered
		if out[messageIndex].VideoFrames {
			keptVideo = true
		}
	}
	return out
}

func cleanToolProtocol(content string) (string, bool) {
	leaked := toolProtocolBlock.MatchString(content) || danglingToolProtocol.MatchString(content)
	cleaned := toolProtocolBlock.ReplaceAllString(content, "")
	cleaned = danglingToolProtocol.ReplaceAllString(cleaned, "")
	return strings.TrimSpace(cleaned), leaked
}

func textEmitter(emit eventEmitter) func(kind, text string) error {
	return func(kind, text string) error {
		return emit(kind, map[string]string{"delta": text})
	}
}

func recoverEmptyFinal(
	ctx context.Context,
	guard *repeatRecovery,
	conversation []llm.Message,
	model string,
	result llm.StreamResult,
	emit func(kind, text string) error,
) (llm.StreamResult, error) {
	if strings.TrimSpace(result.Content) != "" || strings.TrimSpace(result.Reasoning) == "" || len(result.ToolCalls) > 0 {
		return result, nil
	}
	retryConversation := append([]llm.Message(nil), conversation...)
	retryConversation = append(retryConversation, llm.Message{Role: "user", Content: emptyFinalRetryInstruction})
	notify := func(string, any) error { return nil }
	if run, ok := ctx.Value(contextRunKey{}).(*contextRun); ok && run.emit != nil {
		notify = run.emit
	}
	prepared, budgetErr := updateRequestContext(ctx, guard.client.InputMessages(retryConversation), nil, nil, notify)
	if budgetErr != nil {
		return result, budgetErr
	}
	retry, err := guard.stream(ctx, prepared, model, "off", nil, emit)
	emitContextUsage(ctx, retry.Usage, notify)
	retry.Reasoning = mergeReasoning(result.Reasoning, retry.Reasoning)
	if err != nil {
		return retry, err
	}
	if len(retry.ToolCalls) > 0 {
		retry.ToolCalls = nil
		return retry, fmt.Errorf("최종 답변 복구 중 반환된 도구 호출은 실행하지 않았습니다")
	}
	if strings.TrimSpace(retry.Content) == "" {
		return retry, fmt.Errorf("model returned no final answer after retry")
	}
	return retry, nil
}

func mergeReasoning(first, second string) string {
	if first == "" {
		return second
	}
	if second == "" {
		return first
	}
	return first + "\n\n" + second
}
