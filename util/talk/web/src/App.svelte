<script>
  import ShortsSeries from "./components/ShortsSeries.svelte";
  import SeriesCalendar from "./components/SeriesCalendar.svelte";
  let seriesIntent={},seriesOpen=false, seriesBatch=null, seriesClock="09:00",seriesVisit=0;
  function showSeries(event){seriesIntent=event?.detail||{};seriesOpen=true;seriesClock=event?.detail?.clock||"09:00";}
  import YouTubeReview from "./components/YouTubeReview.svelte";
  import WorkflowRuns from './components/WorkflowRuns.svelte';
  let workflowVersion=0;
  import { onMount, tick } from 'svelte';
  import AvatarPreview from './components/AvatarPreview.svelte';
  import SettingsModal from './components/SettingsModal.svelte';
  import Sidebar from './components/Sidebar.svelte';
  import ChatHeader from './components/ChatHeader.svelte';
  import Composer from './components/Composer.svelte';
  import MessageList from './components/MessageList.svelte';
  import ContextRail from './components/ContextRail.svelte';
  import ArtifactPanel from './components/ArtifactPanel.svelte';
  import SearchModal from './components/SearchModal.svelte';
  import KnowledgeHub from './components/KnowledgeHub.svelte';
  import { artifactsFromMessages, artifactFromProject } from './lib/artifacts.js';
  import { loadCodeProjects, readCodeProject } from './api/artifacts.js';
  import { hydrateMessages, variantIndices as getVariantIndices, applyVariant as applyMessageVariant } from './lib/message-variants.js';
  import { createStreamHandlers } from './lib/chat-stream.js';
  import { createChatSessionController } from './lib/chat-session-controller.js';
  import {
    listSessions, createSession, deleteSession, deleteSessions, renameSession, listMessages, streamChat, steerChat, getActiveChat, resumeChat, cancelChat,
    getHealth, getModels, getConfig, retryMessage, editMessage as editChatMessage, uploadAttachment, uploadMediaURL,
    setSessionGroup, listGroups, createGroup, renameGroup, moveGroup, deleteGroup,
    getContextState, compactContext, clearContext, answerToolApproval, transcribeVoice,
    listSSHConversationGrants, revokeSSHConversationGrant, clearSSHConversationGrants, streamSpeech,
    getRuntime, startRuntimeBundle, stopRuntimeBundle,
    createMemory,
  } from './api.js';
  import { hasFileDrag, isSupportedAttachmentFile } from './lib/attachments.js';
  import { createAttachmentController } from './lib/attachment-controller.js';
  import { createVoiceController } from './lib/voice-controller.js';
  import { createSpeechBatcher, createSpeechChunker, speechTextFromMarkdown } from './lib/speech-text.js';
  import { createSpeechController } from './lib/speech-controller.js';
  import { applyTheme } from './lib/theme.js';
  import { normalizePublicSettings } from './lib/settings.js';
  import { normalizeAvailableModels, resolveAvailableModel, restoreSessionSelection } from './lib/model-selection.js';

  let sessions = [];
  let groups = [];
  let ungroupedSessions = [];
  let sessionsByGroup = {};
  let collapsedGroups = {};
  let foldersCollapsed = false;
  let activeId = '';
  let selectionVersion = 0;
  let messages = [];
  let messageSessionId = '';
  let reasoningOpen = {};
  let models = [];
  let selectedModel = '';
  let reasoningEffort = '';
  let modelType = 'generic';
  let webToolsEnabled = false;
  let assistantName = 'SparkTalk';
  let avatarPreviewRole = null;
  let appearance = { assistant_avatar: 'preset:spark', user_avatar: 'preset:person-blue', theme: 'system' };
  let input = '';
  let running = false;
  let retryingIndex = -1;
  let error = '';
  let health = { status: 'checking', model: '' };
  let runtimeState = null;
  let runtimeBusy = false;
  let sessionRuns = {};
  let messagePane;
  import { createYtdlpCheck } from './lib/media-runtime.js';
  const checkYtdlp = createYtdlpCheck();
  let mediaUpdate = null;
  let messageList;
  let sidebarOpen = true;
  let mobileViewport = false;
  $: sidebarVisible = sidebarOpen && !(libraryOpen && mobileViewport);
  let sidebarWidth = 260;
  let settingsOpen = false;
  let settingsInitialTab = 'chat';
  let settingsInitialProfile = 'character';
  let settings = null;
  let editingMessageId = null;
  let editInput = '';
  let pendingAttachments = [];
  let uploadingAttachments = false;
  let attachmentDrafts = {};
  let attachmentInput;
  let dragActive = false;
  let dragResetTimer;
  let sourceDownloading = false;
  let editingTitle = false;
  let titleInput = '';
  let titleEditor;
  let titleSaving = false;
  let controlsOpen = false;
  let contextState = null;
 const contextUsageBySession = new Map();
  let contextOpen = false;
  let contextLoading = false;
  let artifactOpen = false;
  let selectedArtifactId = '';
  let artifactPanelWidth = 560;
  let artifacts = [];
  let codeProjects = [];
  let codeProjectSession = '';
  let codeLoadVersion = 0;
  let activeArtifact = null;
  let shellColumns = '1fr';
  let sshConversationGrants = [];
  let composerInput;
  let microphoneAvailable = false;
  let voiceState = 'idle';
  let voiceSeconds = 0;
  let continuousVoiceEnabled = false;
  let continuousVoiceState = 'off';
  let continuousQueueCount = 0;
  let speechLoadingKey = '';
  let speechPlayingKey = '';
  let systemThemeQuery;
  let rememberingId = 0;
  let rememberedIds = [];
  let searchModalOpen = false;
  let searchModalQuery = '';
  let libraryOpen = false;
  let libraryTab = 'memory';
  let libraryVisit = 0;

  const voiceController = createVoiceController({
    environment: () => window,
    transcribe: transcribeVoice,
    getActiveSessionId: () => activeId,
    isSessionRunning: (sessionId) => Boolean(sessionRuns[sessionId]),
    isUploading: () => uploadingAttachments,
    filterFillers: () => settings?.asr?.filter_fillers !== false,
    hasInput: (sessionId) => activeId === sessionId && Boolean(input.trim()),
    onTranscript: (_sessionId, transcript) => { input = input.trim() ? `${input.trimEnd()} ${transcript}` : transcript; },
    onAutoSend: () => send(),
    onFocus: (sessionId) => focusComposer(sessionId),
    onBeforeContinuous: () => composerInput?.blur(),
    onUtteranceStart: () => { if (speechLoadingKey) stopReplySpeech(); },
    onError: (sessionId, message) => setSessionError(sessionId, message),
    onState: (state) => {
      voiceState = state.manualState;
      voiceSeconds = state.seconds;
      continuousVoiceEnabled = state.continuousEnabled;
      continuousVoiceState = state.continuousState;
      continuousQueueCount = state.queueCount;
    },
  });

  const chatController = createChatSessionController({
    loadMessages: listMessages,
    hydrate: hydrateMessages,
    onActive: (id) => { activeId = id; },
    onMessages: (nextMessages, sessionId) => {
      const changedSession = messageSessionId !== sessionId;
      messages = nextMessages;
      messageSessionId = sessionId;
      scrollBottom(changedSession);
    },
    onRuns: (runs) => { sessionRuns = runs; scrollBottom(); },
    onError: (message) => { error = message; },
  });
  const recoveringChats = new Set();
  let chatRecoveryDisposed = false;

  const speechController = createSpeechController({
    stream: streamSpeech,
    cryptoSource: () => window.crypto,
    onStatus: ({ loadingKey, playingKey }) => {
      speechLoadingKey = loadingKey;
      speechPlayingKey = playingKey;
    },
    onPlaybackChange: (playing) => {
      voiceController.setPlaybackPaused(playing);
    },
    onError: (sessionId, message) => setSessionError(sessionId, message),
  });

  const attachmentController = createAttachmentController({
    getLimits: () => settings?.attachments,
    uploadFile: uploadAttachment,
    uploadURL: uploadMediaURL,
    onState: (state) => {
      attachmentDrafts = state.drafts;
      pendingAttachments = state.pending;
      uploadingAttachments = state.uploading;
      sourceDownloading = state.sourceDownloading;
    },
    onError: (sessionId, message) => {
      if (sessionId) setSessionError(sessionId, message);
      else error = message;
    },
    onQueueIdle: () => { if (attachmentInput) attachmentInput.value = ''; },
  });

  $: applyTheme(appearance?.theme || 'system');

  $: activeSession = sessions.find((item) => item.id === activeId);
  $: ungroupedSessions = sessions.filter((session) => !session.group_id);
  $: sessionsByGroup = groups.reduce((result, group) => {
    result[group.id] = sessions.filter((session) => session.group_id === group.id);
    return result;
  }, {});
  $: activeRun = sessionRuns[activeId] || null;
  $: running = Boolean(activeRun);
  $: retryingIndex = activeRun?.retryingIndex ?? -1;
  $: artifacts = codeProjectSession === activeId && codeProjects.length
    ? [...codeProjects, ...artifactsFromMessages(messages).filter(item => !item.id.endsWith(':0') || !codeProjects.some(project => project.source_key === `message:${item.messageId}`))]
    : artifactsFromMessages(messages);
  $: activeArtifact = artifacts.find((item) => item.id === selectedArtifactId) || artifacts[0];
  $: shellColumns = artifactOpen && !libraryOpen
    ? (sidebarVisible ? `${sidebarWidth}px minmax(420px, 1fr) ${artifactPanelWidth}px` : `minmax(420px, 1fr) ${artifactPanelWidth}px`)
    : (sidebarVisible ? `${sidebarWidth}px 1fr` : '1fr');

  onMount(() => {
    window.addEventListener("shorts-series",showSeries);
    const visualViewport = window.visualViewport;
    const syncViewportHeight = () => {
      mobileViewport = window.matchMedia('(max-width: 600px)').matches;
      const height = visualViewport?.height || window.innerHeight;
      document.documentElement.style.setProperty('--sparktalk-app-height', `${Math.round(height)}px`);
    };
    syncViewportHeight();
    window.addEventListener('resize', syncViewportHeight);
    visualViewport?.addEventListener('resize', syncViewportHeight);
    microphoneAvailable = voiceController.supported();
    const mobile = window.matchMedia('(max-width: 600px)').matches;
    sidebarOpen = mobile ? false : localStorage.getItem('sparktalk.sidebar-open') !== 'false';
    sidebarWidth = Number(localStorage.getItem('sparktalk.sidebar-width')) || 260;
    artifactPanelWidth = Number(localStorage.getItem('sparktalk.artifact-width')) || 560;
    try { collapsedGroups = JSON.parse(localStorage.getItem('sparktalk.collapsed-groups') || '{}'); } catch { collapsedGroups = {}; }
    foldersCollapsed = localStorage.getItem('sparktalk.folders-collapsed') === 'true';
    systemThemeQuery = window.matchMedia('(prefers-color-scheme: dark)');
    const syncSystemTheme = () => {
      if ((appearance?.theme || 'system') === 'system') applyTheme('system', false);
    };
    systemThemeQuery.addEventListener?.('change', syncSystemTheme);
    load();
    const healthTimer = setInterval(refreshHealth, 15000);
    const runtimeTimer = setInterval(refreshRuntime, 3000);
    const recoveryTimer = setInterval(() => recoverActiveChat(), 3000);
    const resumeVisibleChat = () => {
      if (document.visibilityState === 'hidden') return;
      const run = chatController.getRun(activeId);
      if (run && performance.now() - (run.lastEventAt || run.startedAt) > 10000) run.controller.abort();
      recoverActiveChat(true);
    };
    window.addEventListener('online', resumeVisibleChat);
    document.addEventListener('visibilitychange', resumeVisibleChat);
    window.addEventListener('dragenter', onWindowDragEnter, true);
    window.addEventListener('dragover', onWindowDragOver, true);
    window.addEventListener('dragleave', onWindowDragLeave, true);
    window.addEventListener('drop', onWindowDrop, true);
    return () => {
      chatRecoveryDisposed = true;
      window.removeEventListener("shorts-series",showSeries);
      chatController.dispose();
      clearInterval(recoveryTimer);
      window.removeEventListener('online', resumeVisibleChat);
      document.removeEventListener('visibilitychange', resumeVisibleChat);
      clearInterval(healthTimer);
      clearInterval(runtimeTimer);
      clearTimeout(dragResetTimer);
      voiceController.dispose().catch(() => {});
      stopReplySpeech();
      window.removeEventListener('dragenter', onWindowDragEnter, true);
      window.removeEventListener('dragover', onWindowDragOver, true);
      window.removeEventListener('dragleave', onWindowDragLeave, true);
      window.removeEventListener('drop', onWindowDrop, true);
      window.removeEventListener('resize', syncViewportHeight);
      visualViewport?.removeEventListener('resize', syncViewportHeight);
      document.documentElement.style.removeProperty('--sparktalk-app-height');
      systemThemeQuery?.removeEventListener?.('change', syncSystemTheme);
    };
  });

  async function load() {
    try {
      const cfg = await getConfig();
      normalizePublicSettings(cfg);
      settings = cfg;
      if (location.hash === '#youtube' || location.hash === '#youtube-transfer' || location.hash.startsWith('#youtube-link=')) {
        settingsInitialTab = 'system';
        settingsOpen = true;
        await tick();
        document.querySelector('#youtube-account')?.scrollIntoView({block:'start'});
      }
      reasoningEffort = cfg.model.reasoning_effort || '';
      modelType = cfg.model.model_type || 'generic';
      webToolsEnabled = cfg.tools?.enabled ?? false;
      appearance = cfg.appearance || appearance;
      assistantName = cfg.model.prompt_composer?.character_name?.trim() || 'SparkTalk';
      selectedModel = cfg.model.default_model || '';
      const initialSelection = { model: selectedModel, effort: reasoningEffort };
      await Promise.all([refreshModels(), refreshHealth(), refreshRuntime()]);
      [groups, sessions] = await Promise.all([listGroups(), listSessions()]);
      // Initial restoration must not close a mobile sidebar the user opened
      // while the startup requests were still in flight.
      if (sessions.length) await select(sessions[0].id, { closeMobile: false, closeWorkspace: false, baseline: initialSelection });
      else {
        await chatController.activate('');
        sshConversationGrants = [];
      }
    } catch (e) { error = e.message; }
  }

  async function refreshModels() {
    try {
      models = normalizeAvailableModels(await getModels());
      selectedModel = resolveAvailableModel(models, selectedModel, settings?.model?.default_model);
    }
    catch (e) { models = []; }
  }

  let healthRefresh = null, runtimeRefresh = null;
  async function refreshHealth() {
    if (healthRefresh) return healthRefresh;
    healthRefresh = loadHealth();
    try { await healthRefresh; } finally { healthRefresh = null; }
  }
  async function loadHealth() {
    try { health = await getHealth(); }
    catch (e) { health = { status: 'degraded', model: '', error: e.message }; }
  }

  async function refreshRuntime() {
    if (runtimeRefresh) return runtimeRefresh;
    runtimeRefresh = loadRuntime();
    try { await runtimeRefresh; } finally { runtimeRefresh = null; }
  }
  async function loadRuntime() {
    try {
      const previousOperation = runtimeState?.operation?.state;
      const next = await getRuntime();
      runtimeState = next;
      if (previousOperation === 'running' && next?.operation?.state !== 'running') {
        const cfg = await getConfig();
        normalizePublicSettings(cfg);
        settings = cfg;
        modelType = cfg.model.model_type || 'generic';
        reasoningEffort = cfg.model.reasoning_effort || '';
        selectedModel = cfg.model.default_model || selectedModel;
        await Promise.all([refreshModels(), refreshHealth()]);
      }
    }
    catch { runtimeState = null; }
  }

  async function runtimeAction(action, bundleId) {
    if (runtimeBusy) return;
    const bundle = runtimeState?.bundles?.find((item) => item.id === bundleId);
    if (action === 'start' && bundleId !== runtimeState?.selected_bundle && !confirm(`${bundle?.name || bundleId}(으)로 전환할까요? 세트에 맞춰 실행 중인 서비스를 전환합니다.`)) return;
    if (action === 'stop' && !confirm(`${bundle?.name || bundleId}를 중지할까요?`)) return;
    runtimeBusy = true;
    try {
      runtimeState = action === 'start' ? await startRuntimeBundle(bundleId) : await stopRuntimeBundle(bundleId);
      if (action === 'start') {
        const cfg = await getConfig();
        normalizePublicSettings(cfg);
        settings = cfg;
        modelType = cfg.model.model_type || 'generic';
        reasoningEffort = cfg.model.reasoning_effort || '';
        selectedModel = cfg.model.default_model || selectedModel;
      }
      await Promise.all([refreshRuntime(), refreshHealth()]);
    } catch (e) { error = e.message; }
    finally { runtimeBusy = false; }
  }

  async function refreshSessions() {
    sessions = await listSessions();
  }

  function toggleGroup(id) {
    collapsedGroups = { ...collapsedGroups, [id]: !collapsedGroups[id] };
    localStorage.setItem('sparktalk.collapsed-groups', JSON.stringify(collapsedGroups));
  }

  function toggleFolders() {
    foldersCollapsed = !foldersCollapsed;
    localStorage.setItem('sparktalk.folders-collapsed', String(foldersCollapsed));
  }

  async function addGroup() {
    const name = prompt('새 그룹 이름을 입력하세요.');
    if (name === null || !name.trim()) return;
    try {
      const group = await createGroup(name.trim());
      groups = [...groups, group];
      collapsedGroups = { ...collapsedGroups, [group.id]: false };
      error = '';
    } catch (e) { error = e.message; }
  }

  async function editGroup(group) {
    const name = prompt('그룹 이름을 수정하세요.', group.name);
    if (name === null || !name.trim() || name.trim() === group.name) return;
    try {
      const result = await renameGroup(group.id, name.trim());
      groups = groups.map((item) => item.id === group.id ? { ...item, name: result.name } : item);
      error = '';
    } catch (e) { error = e.message; }
  }

  async function reorderGroup(group, direction) {
    try {
      await moveGroup(group.id, direction);
      groups = await listGroups();
      error = '';
    } catch (e) { error = e.message; }
  }

  async function removeGroup(group) {
    if (!confirm(`'${group.name}' 그룹을 삭제할까요? 안의 대화는 그룹 없음으로 이동합니다.`)) return;
    try {
      await deleteGroup(group.id);
      groups = groups.filter((item) => item.id !== group.id);
      sessions = sessions.map((session) => session.group_id === group.id ? { ...session, group_id: '' } : session);
      error = '';
    } catch (e) { error = e.message; }
  }

  async function changeSessionGroup(session, groupId) {
    const previousGroupId = session.group_id || '';
    if (previousGroupId === groupId) return;
    sessions = sessions.map((item) => item.id === session.id ? { ...item, group_id: groupId } : item);
    try {
      await setSessionGroup(session.id, groupId);
      error = '';
    } catch (e) {
      sessions = sessions.map((item) => item.id === session.id ? { ...item, group_id: previousGroupId } : item);
      error = e.message;
    }
  }

  async function addSession() {
    // 빈 값으로 요청하면 서버가 YAML/설정 화면의 전역 기본값을 적용한다.
    const item = await createSession('새 대화', '', '');
    sessions = [item, ...sessions];
    await select(item.id);
  }

  async function select(id, { closeMobile = true, closeWorkspace = true, baseline = { model: selectedModel, effort: reasoningEffort } } = {}) {
    const version = ++selectionVersion;
    codeProjects = []; codeProjectSession = ''; codeLoadVersion++;
    if (activeId && activeId !== id) stopReplySpeech();
    await chatController.activate(id);
    if (activeId !== id || version !== selectionVersion) return;
    attachmentController.select(id);
    reasoningOpen = {};
    editingMessageId = null;
    editInput = '';
    editingTitle = false;
    if (closeWorkspace) {
      libraryOpen = false;
      artifactOpen = false;
      selectedArtifactId = '';
    }
    const session = sessions.find((item) => item.id === id);
    const restored = restoreSessionSelection({ models, session, settings, modelType, current: { model: selectedModel, effort: reasoningEffort }, baseline });
    selectedModel = restored.model;
    reasoningEffort = restored.effort;
    await Promise.all([refreshContext(id), refreshSSHGrants(id), refreshCodeProjects(id)]);
    recoverActiveChat(true);
    await tick();
    const pendingApproval = document.querySelector('[data-approval-id]:not([data-approval-id=""])');
    if (pendingApproval) pendingApproval.scrollIntoView({ behavior: 'smooth', block: 'center' });
    else await scrollBottom(true);
    if (closeMobile) closeSidebarOnMobile();
    const pendingTranscript = voiceController.consumePendingTranscript(id);
    if (pendingTranscript) input = input.trim() ? `${input.trimEnd()} ${pendingTranscript}` : pendingTranscript;
    voiceController.flushAutoSend(id);
    await focusComposer(id);
  }

  async function refreshContext(sessionId = activeId) {
    if (!sessionId) { contextState = null; return; }
    try {
      const next = await getContextState(sessionId, webToolsEnabled);
      if (activeId === sessionId) contextState = { ...next, last_request_tokens: contextUsageBySession.get(sessionId) || 0 };
    } catch (e) {
      if (activeId === sessionId) contextState = { notice: e.message, segments: [] };
    }
  }

  async function refreshSSHGrants(sessionId = activeId) {
    if (!sessionId) { sshConversationGrants = []; return; }
    try {
      const grants = await listSSHConversationGrants(sessionId);
      if (activeId === sessionId) sshConversationGrants = grants;
    } catch (e) {
      if (activeId === sessionId) sshConversationGrants = [];
    }
  }

  async function revokeSSHGrant(hostId) {
    if (!activeId) return;
    const sessionId = activeId;
    try {
      await revokeSSHConversationGrant(sessionId, hostId);
      if (activeId === sessionId) sshConversationGrants = sshConversationGrants.filter((grant) => grant.host_id !== hostId);
      error = '';
    } catch (e) { error = e.message; }
  }

  async function revokeAllSSHGrants() {
    if (!activeId || !sshConversationGrants.length || !confirm('이 대화의 SSH 자동 허용을 모두 해제할까요?')) return;
    const sessionId = activeId;
    try {
      await clearSSHConversationGrants(sessionId);
      if (activeId === sessionId) sshConversationGrants = [];
      error = '';
    } catch (e) { error = e.message; }
  }

  async function compactActiveContext() {
    if (!activeId || running || contextLoading) return;
    contextLoading = true;
    try {
      contextState = await compactContext(activeId);
      error = contextState.notice || '';
    } catch (e) { error = e.message; }
    finally { contextLoading = false; }
  }

  async function resetActiveContext() {
    if (!activeId || running || contextLoading || !confirm('저장된 컨텍스트 요약을 초기화할까요? 대화 원본은 삭제되지 않습니다.')) return;
    contextLoading = true;
    try {
      await clearContext(activeId);
      await refreshContext(activeId);
      error = '';
    } catch (e) { error = e.message; }
    finally { contextLoading = false; }
  }

  async function jumpToMessage(messageId) {
    contextOpen = false;
    await messageList?.revealMessage(messageId);
  }

  async function openRecalledItem(item) {
    if (!item?.session_id || !item?.message_id) return;
    contextOpen = false;
    if (activeId !== item.session_id) await select(item.session_id);
    await messageList?.revealMessage(item.message_id);
  }

  async function openSearchResult(item) {
    if (!item?.session_id) return;
    if (activeId !== item.session_id) await select(item.session_id);
	if (!item.message_id) return;
	await messageList?.revealMessage(item.message_id);
  }

  function openSearchModal(query) {
    searchModalQuery = query;
    searchModalOpen = true;
    closeSidebarOnMobile();
  }

  async function chooseSearchModalResult(item) {
    searchModalOpen = false;
    await openSearchResult(item);
  }

  async function rememberMessage(message) {
    if (!message?.id || !message.content?.trim() || rememberingId) return;
    const role = message.role === 'user' ? '질문' : '답변';
    const suggested = `${activeSession?.title || '대화'} · ${role}`;
    const title = prompt('기억 제목을 입력하세요.', suggested);
    if (title === null) return;
    rememberingId = message.id;
    try {
      await createMemory({ kind: 'memory', priority: 'reference', title: title.trim(), content: message.content.trim(), source_session_id: activeId, source_message_id: message.id });
      rememberedIds = [...rememberedIds, message.id];
      error = '';
    } catch (e) { error = e.message; }
    finally { rememberingId = 0; }
  }

  async function refreshCodeProjects(sessionId = activeId) {
    if (!sessionId || sessionId !== activeId) return [];
    const version = ++codeLoadVersion;
    try {
      const catalog = await loadCodeProjects(sessionId);
      const loaded = await Promise.all(catalog.map(project => readCodeProject(sessionId, project.id)));
      const next = loaded.map(artifactFromProject);
      if (activeId === sessionId && version === codeLoadVersion) { codeProjects = next; codeProjectSession = sessionId; }
      return next;
    } catch (e) { if (activeId === sessionId) error = e.message; return []; }
  }

  async function openArtifact(artifact) {
    if (!artifact) return;
    if (!artifact.persistent) {
      const sessionId = activeId;
      const projects = await refreshCodeProjects(sessionId);
      if (activeId !== sessionId) return;
      artifact = (artifact.id.endsWith(':0') ? projects.find(project => project.source_key === `message:${artifact.messageId}`) : null) || artifact;
    }
    libraryOpen = false;
    selectedArtifactId = artifact.id;
    artifactOpen = true;
    contextOpen = false;
    closeSidebarOnMobile();
    closeControls();
  }

  async function openLatestArtifact(nextMessages) {
    const sessionId = activeId;
    const before = new Map(codeProjects.map(project => [project.id, project.version]));
    const projects = await refreshCodeProjects(sessionId);
    if (activeId !== sessionId) return;
    if (projects.length) {
      const changed = projects.filter(project => before.get(project.id) !== project.version);
      if (changed.length) openArtifact(changed[changed.length - 1]);
      return;
    }
    let latestAssistantIndex = nextMessages.length - 1;
    while (latestAssistantIndex >= 0 && nextMessages[latestAssistantIndex]?.role !== 'assistant') latestAssistantIndex -= 1;
    if (latestAssistantIndex < 0) return;
    const nextArtifacts = artifactsFromMessages([nextMessages[latestAssistantIndex]]);
    if (nextArtifacts.length === 0) return;
    openArtifact(nextArtifacts[nextArtifacts.length - 1]);
  }

  function closeArtifact() {
    artifactOpen = false;
  }

  function openLibrary(tab = 'memory') {
    libraryVisit += 1;
    libraryTab = typeof tab === 'string' ? tab : 'memory';
    settingsOpen = false;
    libraryOpen = true;
    artifactOpen = false;
    selectedArtifactId = '';
    contextOpen = false;
    closeControls();
    closeSidebarOnMobile();
  }

  async function closeLibrary() {
    libraryOpen = false;
    await focusComposer();
  }

  function startArtifactResize(event) {
    event.preventDefault();
    const move = (nextEvent) => {
      const maximum = Math.min(900, window.innerWidth * 0.68);
      artifactPanelWidth = Math.round(Math.max(400, Math.min(maximum, window.innerWidth - nextEvent.clientX)));
      localStorage.setItem('sparktalk.artifact-width', String(artifactPanelWidth));
    };
    const stopResize = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', stopResize);
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', stopResize);
  }

  async function removeSelected(ids) {
    const targets = [...new Set(ids)].filter(id => sessions.some(s => s.id === id) && !sessionRuns[id]);
    if (!targets.length || !confirm(`선택한 대화 ${targets.length}개를 삭제할까요? 삭제 후 복구할 수 없습니다.`)) return false;
    try {
      await deleteSessions(targets);
      const removedActive = targets.includes(activeId);
      sessions = sessions.filter(s => !targets.includes(s.id));
      for (const id of targets) { attachmentController.discard(id); chatController.remove(id); }
      if (removedActive) {
        if (sessions.length) await select(sessions[0].id);
        else { attachmentController.select(''); sshConversationGrants = []; }
      }
      return true;
    } catch (e) { error = e.message; return false; }
  }

  async function remove(id) {
    if (sessionRuns[id]) return;
    if (!confirm('이 대화를 삭제할까요?')) return;
    const previousSessions = sessions;
    sessions = sessions.filter((item) => item.id !== id);
    try {
      await deleteSession(id);
      attachmentController.discard(id);
      const wasActive = activeId === id;
      chatController.remove(id);
      if (wasActive) {
        if (sessions.length) await select(sessions[0].id);
        else {
          attachmentController.select('');
          sshConversationGrants = [];
          error = '';
        }
      }
    } catch (e) {
      sessions = previousSessions;
      error = e.message;
    }
  }

  async function beginTitleEdit() {
    if (!activeSession || running) return;
    titleInput = activeSession.title;
    editingTitle = true;
    await tick();
    titleEditor?.focus();
    titleEditor?.select();
  }

  async function saveTitle() {
    const title = titleInput.trim();
    if (titleSaving || !activeSession || !title || title.length > 120) return;
    if (title === activeSession.title) {
      editingTitle = false;
      return;
    }
    titleSaving = true;
    try {
      const result = await renameSession(activeSession.id, title);
      sessions = sessions.map((item) => item.id === activeSession.id ? { ...item, title: result.title } : item);
      editingTitle = false;
      error = '';
    } catch (e) { error = e.message; }
    finally { titleSaving = false; }
  }

  function titleKeydown(event) {
    if (event.key === 'Enter') { event.preventDefault(); saveTitle(); }
    if (event.key === 'Escape') editingTitle = false;
  }

  function addTurnInput(run, reply, data, sessionId) {
    if (sessionRuns[sessionId] !== run) return;
    const index = run.messages.indexOf(reply);
    const parent = run.messages[index - 1];
    if (parent?.role !== 'user') return;
    if (!(parent.turn_inputs || []).some(item => item.id === data.id)) {
      parent.turn_inputs = [...(parent.turn_inputs || []), data];
      publishMessages(sessionId, run.messages);
    }
  }

  async function sendAdditionalInput(content) {
    const sessionId = activeId;
    stopReplySpeech();
    try {
      const sent = await chatController.sendInput(sessionId, content, steerChat, (run, saved) => {
        addTurnInput(run, run.messages[run.retryingIndex], saved, sessionId);
      });
      if (sent && activeId === sessionId && input.trim() === content) input = '';
      if (sent) setSessionError(sessionId, '');
    } catch (e) { setSessionError(sessionId, e.message); }
  }

  async function send() {
    const content = input.trim();
    if (!content || uploadingAttachments || voiceState !== 'idle' || !activeId) return;
    if (running) { await sendAdditionalInput(content); return; }
    const sessionId = activeId;
    stopReplySpeech();
    voiceController.clearAutoSend(sessionId);
    const attachments = pendingAttachments;
    input = '';
    setPendingAttachments(sessionId, []);
    setSessionError(sessionId, '');
    const chatMessages = [...messages,
      { role: 'user', status: 'pending', content, reasoning_content: '', attachments },
      { role: 'assistant', status: 'pending', content: '', reasoning_content: '', tool_trace: [], activity: '' },
    ];
    const replyIndex = chatMessages.length - 1;
    const run = startSessionRun(sessionId, chatMessages, replyIndex);
    run.sent = true;
    await scrollBottom(true);
    try {
      await streamChat(sessionId, content, attachments, selectedModel, reasoningEffort, webToolsEnabled, run.controller.signal,
        streamHandlersFor(run.messages[replyIndex], sessionId, run.messages));
      const completedMessages = hydrateMessages(await listMessages(sessionId));
      publishMessages(sessionId, completedMessages);
      if (activeId === sessionId) openLatestArtifact(completedMessages);
      await refreshContext(sessionId);
      await refreshSessions();
      setTimeout(refreshSessions, 1800);
      run.completed = true;
    } catch (e) {
      if (e.name !== 'AbortError') setSessionError(sessionId, e.message);
      if (e.name === 'AbortError') await new Promise((resolve) => setTimeout(resolve, 80));
      try {
        publishMessages(sessionId, hydrateMessages(await listMessages(sessionId)));
        await refreshContext(sessionId);
      } catch { /* keep the optimistic transcript if the refresh also fails */ }
    } finally {
      await refreshCodeProjects(sessionId);
      finishSessionRun(sessionId, run);
    }
  }

  function onKeydown(event) {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) { event.preventDefault(); send(); }
  }

  async function startVoiceInput() {
    await voiceController.startManual();
  }

  async function stopVoiceInput() {
    await voiceController.stopManual();
  }

  async function toggleContinuousVoice() {
    if (speechLoadingKey) stopReplySpeech();
    await voiceController.toggleContinuous();
  }

  async function stopContinuousVoice() {
    await voiceController.stopContinuous();
  }

  async function stop() {
    const sessionId = activeId, run = chatController.getRun(sessionId);
    if (!run) return;
    try {
      let turnId = run.serverTurnId || run.turnId;
      if (!turnId) turnId = (await getActiveChat(sessionId)).turn_id;
      if (turnId) await cancelChat(sessionId, turnId);
      run.controller.abort();
    } catch (e) { setSessionError(sessionId, `작업 중지 요청 실패: ${e.message}`); }
  }

  async function recoverActiveChat(refreshIdle = false) {
    const sessionId = activeId;
    if (chatRecoveryDisposed || !sessionId || chatController.isRunning(sessionId) || recoveringChats.has(sessionId)) return;
    recoveringChats.add(sessionId);
    let run;
    try {
      const state = await getActiveChat(sessionId);
      if (chatRecoveryDisposed || activeId !== sessionId || chatController.isRunning(sessionId)) return;
      if (!state.active) {
        if (refreshIdle || chatController.getMessages(sessionId).some(message => message.status === 'pending')) {
          const loaded = hydrateMessages(await listMessages(sessionId));
          if (!chatRecoveryDisposed && !chatController.isRunning(sessionId)) publishMessages(sessionId, loaded);
        }
        return;
      }
      if (!state.ready) return;
      const loaded = hydrateMessages(await listMessages(sessionId));
      if (chatRecoveryDisposed || activeId !== sessionId || chatController.isRunning(sessionId)) return;
      const anchor = loaded.findIndex(message => message.id === state.message_id);
      if (anchor < 0) return;
      const replyIndex = state.operation === 'retry' ? anchor : anchor + 1;
      const restored = loaded.slice(0, replyIndex);
      if (state.operation === 'edit') restored[anchor] = { ...restored[anchor], content: state.input };
      restored.push({ role: 'assistant', status: 'pending', content: '', reasoning_content: '', attachments: [], tool_trace: [], activity: '' });
      const elapsed = Math.max(0, Date.now() - Date.parse(state.started_at));
      run = chatController.start(sessionId, restored, replyIndex, { startedAt: performance.now() - elapsed, turnId: state.turn_id, serverTurnId: state.turn_id });
      setSessionError(sessionId, '');
      await resumeChat(sessionId, state.turn_id, run.controller.signal, streamHandlersFor(run.messages[replyIndex], sessionId, run.messages));
      run.completed = true;
    } catch (e) {
      if (run && e.name !== 'AbortError') setSessionError(sessionId, e.message);
    } finally {
      if (run && !chatRecoveryDisposed) {
        try { publishMessages(sessionId, hydrateMessages(await listMessages(sessionId))); await refreshSessions(); } catch { /* Reconnect on the next tick. */ }
        await finishSessionRun(sessionId, run);
      }
      recoveringChats.delete(sessionId);
    }
  }
  async function retry(message, index) {
    if (running || !message.id) return;
    if (index < messages.length - 1 && !confirm('이 답변을 재시도하면 이후 대화가 제거됩니다. 계속할까요?')) return;
    const sessionId = activeId;
    setSessionError(sessionId, '');
    const original = { content: message.content, reasoning_content: message.reasoning_content, tool_trace: message.tool_trace, performance: message.performance };
    message.content = '';
    message.reasoning_content = '';
    message.performance = null;
    message.tool_trace = [];
    message.activity = '';
    const run = startSessionRun(sessionId, messages, index);
    reasoningOpen = { ...reasoningOpen, [index]: false };
    try {
      const userVariant = run.messages[index - 1]?.role === 'user' ? (run.messages[index - 1].variant_index ?? 0) : 0;
      await retryMessage(message.id, selectedModel, reasoningEffort, webToolsEnabled, userVariant, run.controller.signal,
        streamHandlersFor(message, sessionId, run.messages));
      const updated = hydrateMessages(await listMessages(sessionId));
      const parent = updated[index - 1];
      const answer = updated[index];
      if (parent?.role === 'user' && answer?.role === 'assistant' && parent.variants?.[userVariant]) {
        applyVariant(parent, userVariant, index - 1, sessionId);
        const matching = variantIndices(answer, index, updated);
        if (matching.length) applyVariant(answer, matching[matching.length - 1], index, sessionId);
      }
      publishMessages(sessionId, updated);
      if (activeId === sessionId) openLatestArtifact(updated);
      await refreshContext(sessionId);
      await refreshSessions();
      run.completed = true;
    } catch (e) {
      message.content = original.content;
      message.reasoning_content = original.reasoning_content;
      message.tool_trace = original.tool_trace;
      message.performance = original.performance;
      message.activity = '';
      publishMessages(sessionId, run.messages);
      if (e.name !== 'AbortError') setSessionError(sessionId, e.message);
    } finally {
      await refreshCodeProjects(sessionId);
      finishSessionRun(sessionId, run);
    }
  }
  function beginEdit(message) {
    if (running || !message.id) return;
    editingMessageId = message.id;
    editInput = message.content;
  }
  function cancelEdit() {
    editingMessageId = null;
    editInput = '';
  }
  function onEditKeydown(event, message, index) {
    if (event.key === 'Escape') {
      cancelEdit();
      return;
    }
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      submitEdit(message, index);
    }
  }
  async function submitEdit(message, index) {
    const content = editInput.trim();
    if (!content || running || !message.id || (content === message.content && !['failed', 'cancelled'].includes(message.status))) return;
    const hasPairedAnswer = messages[index + 1]?.role === 'assistant';
    const firstDiscardedIndex = index + (hasPairedAnswer ? 2 : 1);
    if (firstDiscardedIndex < messages.length && !confirm('이 질문을 수정하면 이후 대화가 새 분기로 바뀝니다. 계속할까요?')) return;
    const sessionId = activeId;
    const originalMessages = structuredClone(messages);
    setSessionError(sessionId, '');
    message.content = content;
    let replyIndex = index + 1;
    if (messages[replyIndex]?.role !== 'assistant') {
      messages = [...messages.slice(0, replyIndex), { role: 'assistant', content: '', reasoning_content: '', tool_trace: [], activity: '' }];
    } else {
      messages = messages.slice(0, replyIndex + 1);
      messages[replyIndex].content = '';
      messages[replyIndex].reasoning_content = '';
      messages[replyIndex].performance = null;
      messages[replyIndex].tool_trace = [];
      messages[replyIndex].activity = '';
    }
    editingMessageId = null;
    reasoningOpen = { ...reasoningOpen, [replyIndex]: false };
    const run = startSessionRun(sessionId, messages, replyIndex);
    try {
      await editChatMessage(message.id, content, message.attachments || [], selectedModel, reasoningEffort, webToolsEnabled, run.controller.signal,
        streamHandlersFor(run.messages[replyIndex], sessionId, run.messages));
      const completedMessages = hydrateMessages(await listMessages(sessionId));
      publishMessages(sessionId, completedMessages);
      if (activeId === sessionId) openLatestArtifact(completedMessages);
      await refreshContext(sessionId);
      await refreshSessions();
      setTimeout(refreshSessions, 1800);
      editInput = '';
      run.completed = true;
    } catch (e) {
      publishMessages(sessionId, originalMessages);
      if (e.name !== 'AbortError') setSessionError(sessionId, e.message);
    } finally {
      await refreshCodeProjects(sessionId);
      finishSessionRun(sessionId, run);
    }
  }

  function startSessionRun(sessionId, runMessages, runRetryingIndex) {
    stopReplySpeech();
    const extra = { startedAt: performance.now() };
    runMessages[runRetryingIndex].responseStartedAt = extra.startedAt;
    runMessages[runRetryingIndex].response_status = { stage: 'sending', label: '요청 전송 중' };
    if (continuousVoiceEnabled && settings?.tts?.enabled && settings.tts.auto_play) {
      extra.speechChunker = createSpeechChunker({ omitParentheticals: settings?.tts?.omit_parentheticals === true });
      extra.speechBatcher = createSpeechBatcher();
      extra.speechSession = speechController.create(`live:${sessionId}:${Date.now()}`, sessionId);
    }
    return chatController.start(sessionId, runMessages, runRetryingIndex, extra);
  }
  async function finishSessionRun(sessionId, run) {
    if (sessionRuns[sessionId] !== run) return;
    const canAutoPlay = run.completed && activeId === sessionId && settings?.tts?.enabled && settings.tts.auto_play
      && !voiceController.hasAutoSendPending(sessionId);
    if (run.speechSession) {
      if (canAutoPlay) {
        const finalChunks = run.speechChunker?.finish() || [];
        for (const batch of run.speechBatcher?.push(finalChunks) || []) speechController.enqueue(run.speechSession, batch);
        for (const batch of run.speechBatcher?.finish() || []) speechController.enqueue(run.speechSession, batch);
        speechController.close(run.speechSession);
      } else if (speechController.isCurrent(run.speechSession)) {
        stopReplySpeech();
      }
    }
    chatController.finish(sessionId, run);
    const reply = chatController.getMessages(sessionId)?.[run.retryingIndex];
    if ((run.completed || (run.sent && reply?.status === 'failed')) && activeId === sessionId) {
      mediaUpdate = null;
      const check = checkYtdlp(run, reply);
      if (check) check.catch(() => ({ failed: true })).then(status => {
        if (chatRecoveryDisposed || activeId !== sessionId || chatController.isRunning(sessionId) ||
            chatController.getMessages(sessionId)?.[run.retryingIndex] !== reply) return;
        if (status.failed || status.update_available) mediaUpdate = { reply, status };
      });
    }
    if (canAutoPlay && !run.speechSession && reply?.role === 'assistant' && reply.content) {
      speakReply(reply);
    }
    await voiceController.flushAutoSend(sessionId);
    await focusComposer(sessionId);
  }

  async function focusComposer(sessionId = activeId) {
    await tick();
    if (activeId === sessionId && !sessionRuns[sessionId] && !settingsOpen && !libraryOpen && !controlsOpen && !continuousVoiceEnabled) {
      composerInput?.focus({ preventScroll: true });
    }
  }
  function publishMessages(sessionId, nextMessages) {
    // Saving gives optimistic messages database IDs. Keep their DOM identity so
    // the browser retains the reading anchor and expanded content.
    const previous = chatController.getMessages(sessionId);
    if (nextMessages !== previous) {
      const byId = new Map(previous.filter(message => message.id).map(message => [message.id, message]));
      nextMessages.forEach((message, index) => {
        const old = byId.get(message.id) || (!previous[index]?.id && previous[index]?.role === message.role ? previous[index] : null);
        if (old) message.render_key = old.render_key || (old.id ? `id:${old.id}` : `pending:${sessionId}:${index}:${old.role || ''}`);
      });
    }
    chatController.publish(sessionId, nextMessages);
  }
  function setSessionError(sessionId, message) {
    chatController.setError(sessionId, message);
  }
  function variantIndices(message, messageIndex, messageList = messages) {
    return getVariantIndices(message, messageIndex, messageList);
  }
  function variantPosition(message, messageIndex) {
    return variantIndices(message, messageIndex).indexOf(message.variant_index);
  }
  function showAdjacentVariant(message, messageIndex, direction) {
    const indices = variantIndices(message, messageIndex);
    const position = indices.indexOf(message.variant_index);
    const next = indices[position + direction];
    if (next !== undefined) showVariant(message, next, messageIndex);
  }
  function applyVariant(message, variantIndex, messageIndex, sessionId = activeId) {
    if (!applyMessageVariant(message, variantIndex)) return;
    if (sessionId === activeId) reasoningOpen = { ...reasoningOpen, [messageIndex]: false };
  }
  function showVariant(message, variantIndex, messageIndex) {
    if (running || !message.variants?.[variantIndex]) return;
    stopReplySpeech();
    applyVariant(message, variantIndex, messageIndex);
    if (message.role === 'user') {
      const answer = messages[messageIndex + 1];
      if (answer?.role === 'assistant') {
        const matching = variantIndices(answer, messageIndex + 1);
        if (matching.length) applyVariant(answer, matching[matching.length - 1], messageIndex + 1);
      }
    }
    messages = messages;
  }
  function streamHandlersFor(message, sessionId = activeId, messageList = messages) {
    const handlers = createStreamHandlers(message, () => {
      const run = sessionRuns[sessionId];
      if (run) run.lastEventAt = performance.now();
      publishMessages(sessionId, messageList);
    });
    handlers.assistantAvatar = data => updateAvatar('assistant', data);
    handlers.userAvatar = data => updateAvatar('user', data);
    function updateAvatar(role, data) {
      if (data.session_id !== sessionId || !/^\/api\/images\/[0-9a-f]{32}$/.test(data.url)) return;
      appearance = { ...appearance, [role + '_avatar']: data.url,
        ...(data.changed ? { [role + '_crop']: { zoom: 1, x: 0.5, y: 0.5 } } : {}) };
      if (settings) settings = { ...settings, appearance };
    };
    handlers.sessionTitle = data => {
      if (data.session_id !== sessionId || !data.changed || typeof data.title !== 'string') return;
      refreshSessions().catch(() => {});
    };
    handlers.sessionFolder = data => {
      if (data.session_id !== sessionId || !data.changed || typeof data.group_id !== 'string') return;
      Promise.all([listGroups(), listSessions()]).then(([nextGroups, nextSessions]) => {
        groups = nextGroups;
        sessions = nextSessions;
        const moved = sessions.find(item => item.id === sessionId);
        if (activeId === sessionId && moved) {
          const destination = ['create', 'rename', 'move_selected'].includes(data.action) ? data.folder?.id : moved.group_id;
          collapsedGroups = { ...collapsedGroups, [destination || moved.group_id || '__ungrouped__']: false };
          if (destination || moved.group_id) foldersCollapsed = false;
          localStorage.setItem('sparktalk.collapsed-groups', JSON.stringify(collapsedGroups));
          localStorage.setItem('sparktalk.folders-collapsed', String(foldersCollapsed));
        }
      }).catch(() => {});
    };
    const ownerRun = sessionRuns[sessionId];
    handlers.submissionDelayMS = () => ownerRun ? Math.max(0, performance.now() - ownerRun.startedAt) : 0;
    handlers.turnStarted = (data) => {
      if (ownerRun && sessionRuns[sessionId] === ownerRun) {
        ownerRun.serverTurnId = data.turn_id || ownerRun.serverTurnId;
        ownerRun.turnId = data.accepting ? data.turn_id : null;
        sessionRuns = { ...sessionRuns };
      }
    };
    handlers.steeringApplied = (inputs) => {
      if (!ownerRun || sessionRuns[sessionId] !== ownerRun) return;
      for (const item of inputs) addTurnInput(ownerRun, message, item, sessionId);
      message.content = ''; message.reasoning_content = ''; message.activity = 'reasoning';
      publishMessages(sessionId, messageList);
    };

    handlers.artifactUpdated = data => {
      refreshCodeProjects(sessionId).then(projects => {
        if (activeId !== sessionId) return;
        const project = projects.find(item => item.id === data.id);
        if (project) openArtifact(project);
      });
    };
    handlers.workflow = () => { workflowVersion++; };
    const discardGeneration = handlers.generationDiscard;
    handlers.generationDiscard = () => {
      discardGeneration();
      // Drop pending speech for abandoned text. The completed reply is read
      // through the ordinary non-streaming path if auto-play is still on.
      if (!ownerRun?.speechSession || sessionRuns[sessionId] !== ownerRun) return;
      if (speechController.isCurrent(ownerRun.speechSession)) stopReplySpeech();
      ownerRun.speechChunker = ownerRun.speechBatcher = ownerRun.speechSession = null;
    };
    const handleDelta = handlers.delta;
    handlers.delta = (delta) => {
      handleDelta(delta);
      const run = sessionRuns[sessionId];
      if (!run?.speechChunker || !run.speechBatcher || !run.speechSession) return;
      const chunks = run.speechChunker.push(delta);
      for (const batch of run.speechBatcher.push(chunks)) speechController.enqueue(run.speechSession, batch);
    };
    const handleToolApproval = handlers.toolApproval;
    handlers.toolApproval = (data) => {
      handleToolApproval(data);
      if (activeId === sessionId) tick().then(() => document.querySelector(`[data-approval-id="${data.approval_id}"]`)?.scrollIntoView({ behavior: 'smooth', block: 'center' }));
    };
    handlers.context = (next) => { if (next.actual_tokens) contextUsageBySession.set(sessionId, next.actual_tokens); if (activeId === sessionId) contextState = { ...next, last_request_tokens: contextUsageBySession.get(sessionId) || 0 }; };
    handlers.sshGrantChanged = () => { refreshSSHGrants(sessionId); };
    handlers.mediaAttached = (attachment) => {
      const assistantIndex = messageList.indexOf(message);
      if (attachment.target_role === 'assistant') {
        if (!(message.attachments || []).some((item) => item.id === attachment.id)) {
          message.attachments = [...(message.attachments || []), attachment];
          publishMessages(sessionId, messageList);
        }
        return;
      }
      const userMessage = assistantIndex > 0 ? messageList[assistantIndex - 1] : null;
      if (!userMessage || userMessage.role !== 'user') return;
      if (!(userMessage.attachments || []).some((item) => item.id === attachment.id)) {
        userMessage.attachments = [...(userMessage.attachments || []), attachment];
        publishMessages(sessionId, messageList);
      }
    };
    return handlers;
  }

  async function respondToToolApproval(tool, decision) {
    if (!tool.approval_id || tool.approving) return;
    tool.approving = true;
    tool.approval_error = '';
    messages = messages;
    try {
      await answerToolApproval(tool.approval_id, decision);
      tool.approval_required = false;
      tool.approval_answered = true;
      tool.approved = decision !== 'reject';
      tool.approval_decision = decision;
    } catch (approvalError) {
      tool.approval_error = approvalError.message;
    } finally {
      tool.approving = false;
      messages = messages;
    }
  }
  function addAttachmentFiles(files) {
    attachmentController.addFiles(files, { sessionId: activeId, blocked: running });
  }
  async function addMediaURL(rawURL) {
    return attachmentController.addURL(rawURL, { sessionId: activeId, blocked: running || uploadingAttachments });
  }
  function setPendingAttachments(sessionId, items) {
    attachmentController.setPending(sessionId, items);
  }
  function removePendingAttachment(id) {
    attachmentController.remove(id, { sessionId: activeId, blocked: running });
  }
  function onPaste(event) {
    const files = Array.from(event.clipboardData?.files || []);
    if (files.some(isSupportedAttachmentFile)) addAttachmentFiles(files);
  }
  function showDropOverlay() {
    clearTimeout(dragResetTimer);
    dragActive = true;
    // Some browsers emit dragover only a few times per second while the
    // pointer is stationary. Keep the overlay alive unless the drag really
    // leaves the viewport; this timer is only a stale-state fallback.
    dragResetTimer = setTimeout(() => { dragActive = false; }, 30000);
  }
  function onWindowDragEnter(event) {
    if (!hasFileDrag(event.dataTransfer)) return;
    event.preventDefault();
    if (settingsOpen || libraryOpen || running || !activeId) return;
    showDropOverlay();
  }
  function onWindowDragOver(event) {
    if (!hasFileDrag(event.dataTransfer)) return;
    event.preventDefault();
    if (settingsOpen || libraryOpen || running || !activeId) return;
    showDropOverlay();
    if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy';
  }
  function onWindowDragLeave(event) {
    const outside = event.clientX <= 0 || event.clientY <= 0
      || event.clientX >= window.innerWidth || event.clientY >= window.innerHeight;
    if (!event.relatedTarget && outside) {
      clearTimeout(dragResetTimer);
      dragActive = false;
    }
  }
  function onWindowDrop(event) {
    if (!hasFileDrag(event.dataTransfer)) return;
    // Process DataTransfer.files directly. Native drops onto a transparent
    // file input do not reliably emit change in Chromium/Linux.
    event.preventDefault();
    event.stopPropagation();
    clearTimeout(dragResetTimer);
    dragActive = false;
    const files = Array.from(event.dataTransfer?.files || []);
    if (!settingsOpen && !libraryOpen && !running && activeId && files.length) addAttachmentFiles(files);
  }
  function onAttachmentInputChange(event) {
    const files = Array.from(event.currentTarget.files || []);
    clearTimeout(dragResetTimer);
    dragActive = false;
    addAttachmentFiles(files);
  }
  async function scrollBottom(force = false) {
    if (!messagePane) return;
    const nearBottom = messagePane.scrollHeight - messagePane.scrollTop - messagePane.clientHeight < 90;
    await tick();
    if (force || nearBottom) {
      const behavior = messagePane.style.scrollBehavior;
      if (force) messagePane.style.scrollBehavior = 'auto';
      messagePane.scrollTop = messagePane.scrollHeight;
      if (force) requestAnimationFrame(() => { if (messagePane) messagePane.style.scrollBehavior = behavior; });
    }
  }

  function toggleSidebar() {
    sidebarOpen = !sidebarOpen;
    if (sidebarOpen) controlsOpen = false;
    localStorage.setItem('sparktalk.sidebar-open', String(sidebarOpen));
  }

  function closeSidebar() {
    sidebarOpen = false;
    localStorage.setItem('sparktalk.sidebar-open', 'false');
  }

  function closeSidebarOnMobile() {
    if (window.matchMedia('(max-width: 600px)').matches) closeSidebar();
  }

  function toggleControls() {
    controlsOpen = !controlsOpen;
    if (controlsOpen) closeSidebarOnMobile();
  }

  function closeControls() {
    controlsOpen = false;
  }

  function startResize(event) {
    event.preventDefault();
    const move = (e) => {
      sidebarWidth = Math.max(190, Math.min(480, e.clientX));
      localStorage.setItem('sparktalk.sidebar-width', String(sidebarWidth));
    };
    const stopResize = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', stopResize);
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', stopResize);
  }

  async function openSettings(profile = null) {
    try {
      settings = await getConfig();
      normalizePublicSettings(settings);
      settingsInitialTab = ['character', 'user'].includes(profile) ? 'profile' : 'chat';
      settingsInitialProfile = profile === 'user' ? 'user' : 'character';
      settingsOpen = true;
      closeSidebarOnMobile();
      closeControls();
    } catch (e) { error = e.message; }
  }

  async function applySavedSettings(next) {
    stopReplySpeech();
    settings = next;
    reasoningEffort = settings.model.reasoning_effort || reasoningEffort;
    modelType = settings.model.model_type || 'generic';
    webToolsEnabled = settings.tools?.enabled ?? false;
    appearance = settings.appearance || appearance;
    assistantName = settings.model.prompt_composer?.character_name?.trim() || 'SparkTalk';
    await Promise.all([refreshModels(), refreshHealth()]);
    if (settings.model.default_model) selectedModel = settings.model.default_model;
  }

  function replySpeechKey(message) {
    return `${message?.id || 'pending'}:${message?.variant_index ?? 0}`;
  }

  function replySpeechText(message) {
    return speechTextFromMarkdown(message?.content || '', { omitParentheticals: settings?.tts?.omit_parentheticals === true });
  }

  function stopReplySpeech() {
    speechController.stop();
  }

  async function speakReply(message) {
    const key = replySpeechKey(message);
    if (speechLoadingKey === key || speechPlayingKey === key) {
      stopReplySpeech();
      return;
    }
    if (!settings?.tts?.enabled) {
      setSessionError(activeId, '설정에서 답변 음성을 활성화해야 합니다.');
      return;
    }
    const text = replySpeechText(message);
    if (!text) return;
    stopReplySpeech();
    const session = speechController.create(key, activeId);
    speechController.enqueue(session, text);
    speechController.close(session);
  }
</script>

<div class="shell" class:artifact-open={artifactOpen && !libraryOpen} style:grid-template-columns={shellColumns}>
  {#if sidebarVisible}
    <Sidebar
      {groups}
      {sessionsByGroup}
      {ungroupedSessions}
      {collapsedGroups}
      {foldersCollapsed}
      {activeId}
      {sessionRuns}
      {assistantName}
      assistantAvatar={appearance.assistant_avatar} assistantCrop={appearance.assistant_crop}
      onclose={closeSidebar}
      onAddSession={addSession}
      onAddGroup={addGroup}
      onToggleGroup={toggleGroup}
      onToggleFolders={toggleFolders}
      onEditGroup={editGroup}
      onReorderGroup={reorderGroup}
      onRemoveGroup={removeGroup}
      onSelect={select}
      onChangeSessionGroup={changeSessionGroup}
      onRemoveSession={remove}
      onRemoveSelected={removeSelected}
      onOpenSettings={openSettings}
      onViewAvatar={() => avatarPreviewRole = 'assistant'}
      onOpenLibrary={openLibrary}
      {libraryOpen}
      onStartResize={startResize}
      onSearchResult={openSearchResult}
      onSearchMore={openSearchModal}
    />
  {/if}

  {#if libraryOpen}
    <main class="library-main">
      {#key libraryVisit}<KnowledgeHub initialTab={libraryTab} {health} onclose={closeLibrary} />{/key}
    </main>
  {:else}
  <main>
    <div class="chat-header-group">
    <ChatHeader
      catalog={settings?.runtime?.catalog}
      {activeSession}
      {running}
      {editingTitle}
      bind:titleInput
      bind:titleEditor
      {models}
      bind:selectedModel
      {modelType}
      bind:reasoningEffort
      bind:webToolsEnabled
      {health}
      runtime={settings?.runtime?.mode === 'managed' ? runtimeState : null}
      {runtimeBusy}
      {microphoneAvailable}
      {continuousVoiceEnabled}
      {continuousVoiceState}
      {continuousQueueCount}
      sshGrants={sshConversationGrants}
      {controlsOpen}
      onToggleSidebar={toggleSidebar}
      onBeginTitleEdit={beginTitleEdit}
      onTitleKeydown={titleKeydown}
      onSaveTitle={saveTitle}
      onToggleControls={toggleControls}
      onCloseControls={closeControls}
      onRevokeSSHGrant={revokeSSHGrant}
      onClearSSHGrants={revokeAllSSHGrants}
      onToggleContinuousVoice={toggleContinuousVoice}
      onRefreshHealth={refreshHealth}
      onRuntimeAction={runtimeAction}
      onRefreshRuntime={refreshRuntime}
    />
    {#if codeProjectSession === activeId && codeProjects.length}
      <div class="code-project-bar"><button onclick={() => openArtifact(codeProjects.find(project => project.id === selectedArtifactId) || codeProjects[0])}>코드 프로젝트 · {codeProjects.length === 1 ? codeProjects[0].title : `${codeProjects.length}개`}</button></div>
    {/if}
    </div>
    <MessageList
      bind:this={messageList}
      {mediaUpdate}
      {messages}
      {messageSessionId}
      {running}
      {retryingIndex}
      bind:reasoningOpen
      {editingMessageId}
      bind:editInput
      bind:element={messagePane}
      {assistantName}
      assistantAvatar={appearance.assistant_avatar} assistantCrop={appearance.assistant_crop}
      userName={appearance.user_name || '나'}
      userAvatar={appearance.user_avatar} userCrop={appearance.user_crop}
      onViewAvatar={role => avatarPreviewRole = role}
      {variantIndices}
      {variantPosition}
      onShowAdjacentVariant={showAdjacentVariant}
      onRetry={retry}
      {onEditKeydown}
      onCancelEdit={cancelEdit}
      onSubmitEdit={submitEdit}
      onBeginEdit={beginEdit}
      onToolApproval={respondToToolApproval}
      ttsEnabled={settings?.tts?.enabled ?? false}
      speechOmitParentheticals={settings?.tts?.omit_parentheticals === true}
      {speechLoadingKey}
      {speechPlayingKey}
      onSpeakReply={speakReply}
      onOpenArtifact={openArtifact}
      onRemember={rememberMessage}
      {rememberingId}
      {rememberedIds}
    />
    <ContextRail
      state={contextState}
      open={contextOpen}
      loading={contextLoading}
      disabled={running || !activeId}
      onToggle={() => contextOpen = !contextOpen}
      onCompact={compactActiveContext}
      onReset={resetActiveContext}
      onJump={jumpToMessage}
      onRecall={openRecalledItem}
    />
    {#if error}<div class="error chat-error" role="alert"><span>{error}</span><button type="button" aria-label="오류 알림 닫기" onclick={() => { if (activeId) setSessionError(activeId, ''); error = ''; }}>×</button></div>{/if}
    <WorkflowRuns sessionId={activeId} version={workflowVersion} {running} onResume={(id)=>{input=`@resume:${id}\n${input || '이어서 진행해.'}`;}} />
    <Composer
      onManageWorkflows={() => openLibrary('workflows')}
      {pendingAttachments}
      {uploadingAttachments}
      {sourceDownloading}
      {running}
      {activeId}
      bind:input
      bind:element={composerInput}
      bind:attachmentInput
      {webToolsEnabled}
      {microphoneAvailable}
      {voiceState}
      {voiceSeconds}
      {continuousVoiceEnabled}
      onRemoveAttachment={removePendingAttachment}
      {onAttachmentInputChange}
      onAttachURL={addMediaURL}
      {onKeydown}
      {onPaste}
      onStop={stop}
      onSend={send}
      steeringReady={Boolean(sessionRuns[activeId]?.turnId)}
      steeringSending={Boolean(sessionRuns[activeId]?.steeringSending)}
      onStartVoice={startVoiceInput}
      onStopVoice={stopVoiceInput}
    />
  </main>
  {/if}
  {#if artifactOpen && !libraryOpen}
    <ArtifactPanel
      sessionId={activeId}
      {running}
      onUpdated={() => refreshCodeProjects(activeId)}
      {artifacts}
      selectedId={activeArtifact?.id || selectedArtifactId}
      onSelect={(id) => selectedArtifactId = id}
      onClose={closeArtifact}
      onStartResize={startArtifactResize}
    />
  {/if}
</div>

{#if dragActive}
  <div class="drop-overlay" role="region" aria-label="미디어 드롭 영역"><div><span>＋</span><strong>미디어를 여기에 놓으세요</strong><small>이미지 · MP3/WAV/OGG · AVI/MOV/MP4/OGG/WMV/WebM · 최대 6개</small></div></div>
{/if}

{#if avatarPreviewRole}
  {@const role = avatarPreviewRole}
  <AvatarPreview crop={appearance[role + "_crop"]}
    value={role === 'user' ? appearance.user_avatar : appearance.assistant_avatar}
    fallback={role === 'user' ? 'person-blue' : 'spark'}
    name={role === 'user' ? (appearance.user_name || '나') : assistantName}
    onclose={() => avatarPreviewRole = null}
    onsettings={() => openSettings(role === 'user' ? 'user' : 'character')}
  />
{/if}

{#if settingsOpen && settings}
  <SettingsModal
    {settings}
    initialTab={settingsInitialTab}
    initialProfileSection={settingsInitialProfile}
    runtime={runtimeState}
    keepMediaIds={Object.values(attachmentDrafts).flat().map((item) => item.id)}
    onclose={() => settingsOpen = false}
    onsaved={applySavedSettings}
    onManageSkills={() => openLibrary('skills')}
  />
{/if}

{#if searchModalOpen}
  <SearchModal initialQuery={searchModalQuery} onclose={() => searchModalOpen = false} onselect={chooseSearchModalResult} />
{/if}
<YouTubeReview {messageSessionId} />
{#if seriesOpen}
 {#key seriesVisit}
  <ShortsSeries intent={seriesIntent} close={()=>seriesOpen=false} schedule={(rows,project)=>seriesBatch={rows,project:rows[0]?.project||project}}/>
 {/key}
{/if}
{#if seriesBatch}
 <SeriesCalendar topics={seriesBatch.rows} project={seriesBatch.project} initialClock={seriesClock} close={()=>{seriesIntent={project:seriesBatch.project};seriesBatch=null;seriesVisit++}}/>
{/if}
