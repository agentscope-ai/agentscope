import type { AgentEvent } from '@agentscope-ai/agentscope/event';
import type { ContentBlock } from '@agentscope-ai/agentscope/message';
import type { PermissionContext } from '@agentscope-ai/agentscope/permission';
import type { TaskContext } from '@agentscope-ai/agentscope/state';
import {
	Activity,
	BookText,
	BrainCircuit,
	ChevronDown,
	Database,
	ListTodo,
	Mic,
	PanelRight,
	RefreshCw,
	ShieldCheck,
	UsersRound,
	X,
} from 'lucide-react';
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { toast } from 'sonner';

import type {
	ASRModelConfig,
	ChatModelConfig,
	PermissionConstraints,
	PermissionMode,
	PipelineVoiceConfig,
	RealtimeModelConfig,
	SessionKnowledgeConfig,
	SessionView,
	TTSModelConfig,
	UpdateSessionRequest,
} from '@/api';
import { asrApi, sessionApi } from '@/api';
import { isOAuth, oauthProviders, useOAuthStatus } from '@/api/oauth';
import MCPSvg from '@/assets/images/mcp.svg?react';
import { ChatContent } from '@/components/chat/ChatContent.tsx';
import { SubagentHitlCard } from '@/components/chat/SubagentHitlCard';
import { CreateCredentialDialog } from '@/components/dialog/CreateCredentialDialog';
import { BackgroundTasksPanel } from '@/components/panel/BackgroundTasksPanel';
import { KnowledgeBasePanel } from '@/components/panel/KnowledgeBasePanel';
import { McpPanel } from '@/components/panel/McpPanel';
import { PanelDock, type PanelDescriptor, type PanelKey } from '@/components/panel/PanelDock.tsx';
import { PermissionPanel } from '@/components/panel/PermissionPanel';
import { SkillPanel } from '@/components/panel/SkillPanel';
import { TaskPanel } from '@/components/panel/TaskPanel';
import { TeamPanel } from '@/components/panel/TeamPanel';
import { KnowledgeBaseParametersPopover } from '@/components/popover/KnowledgeBaseParametersPopover';
import { ModelParametersPopover } from '@/components/popover/ModelParametersPopover';
import { PipelineVoiceSettings } from '@/components/popover/PipelineVoiceSettings';
import { LlmSelect } from '@/components/select/LlmSelect';
import { PermissionModeSelect } from '@/components/select/PermissionModeSelect.tsx';
import { RealtimeModelSelect } from '@/components/select/RealtimeModelSelect';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import {
	DropdownMenu,
	DropdownMenuCheckboxItem,
	DropdownMenuContent,
	DropdownMenuItem,
	DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';
import {
	ResizableHandle,
	ResizablePanel,
	ResizablePanelGroup,
} from '@/components/ui/resizable.tsx';
import {
	Select,
	SelectContent,
	SelectItem,
	SelectTrigger,
	SelectValue,
} from '@/components/ui/select';
import { Sheet, SheetClose, SheetContent, SheetHeader, SheetTitle } from '@/components/ui/sheet';
import { SidebarTrigger } from '@/components/ui/sidebar';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { findASRModelCard, useAvailableASRModels } from '@/hooks/useAvailableASRModels';
import { useAvailableModels } from '@/hooks/useAvailableModels';
import { useAvailableRealtimeModels } from '@/hooks/useAvailableRealtimeModels';
import { useBackgroundTasks } from '@/hooks/useBackgroundTasks';
import { useKnowledgeBaseMiddlewareSchema } from '@/hooks/useKnowledgeBaseMiddlewareSchema';
import { useKnowledgeBases } from '@/hooks/useKnowledgeBases';
import { memberCardKey, useMessages } from '@/hooks/useMessages';
import { usePipelineVoice } from '@/hooks/usePipelineVoice';
import { useRealtimeVoice } from '@/hooks/useRealtimeVoice';
import { useSessions } from '@/hooks/useSessions';
import { useVoiceEngines } from '@/hooks/useVoiceEngines';
import { useVoiceProfiles } from '@/hooks/useVoiceProfiles';
import { useWorkspace } from '@/hooks/useWorkspace.ts';
import { useWorkspaceStatus } from '@/hooks/useWorkspaceStatus';
import { useTranslation } from '@/i18n/useI18n';
import { getPendingHitlCalls } from '@/lib/pendingToolCalls';
import type { VoicePlayback } from '@/lib/pipelineVoiceSession';

const REALTIME_EXCLUDED_ENUM_VALUES: Record<string, unknown[]> = {
	turn_detection: ['none'],
};

type SessionPermissions = PermissionContext & PermissionConstraints;

interface ChatViewportProps {
	compressionToolEnabled?: boolean;
	onBackToLatest: () => void;
	/**
	 * The agent that owns the session being viewed. May be the
	 * user-facing leader agent or — when drilled into a team member
	 * via the URL's `:memberId` slot — a worker agent.
	 */
	agentId: string | null;
	/**
	 * The session whose messages, model config, permission mode, and
	 * workspace drive every control rendered here.
	 */
	sessionId: string | null;
	/**
	 * Optional hook invoked when a server-side change to this session
	 * or its team arrives on the SSE stream. The outer page owns the
	 * session list that backs the sidebar, so it must be told to
	 * refetch too; passing this callback wires that signal up.
	 */
	onSessionsChanged?: () => void;
	/** Create a default agent/session when sending with no session open. */
	onCreateDefaultSession?: (model: ChatModelConfig | null) => Promise<void>;
}

/** Maximum number of panels stacked in a single dock column. */
const MAX_PANELS_PER_COLUMN = 2;

/** localStorage key holding the dock layout across page navigations. */
const PANEL_LAYOUT_KEY = 'chat_panel_layout';

/** localStorage key holding the preferred voice mode. */
const VOICE_MODE_KEY = 'chat_voice_mode';

// Typed as a full Record so adding a PanelKey without listing it here
// is a compile error rather than a silently unrestorable panel.
const KNOWN_PANELS: Record<PanelKey, true> = {
	plan: true,
	mcp: true,
	skill: true,
	permission: true,
	knowledge: true,
	team: true,
	background: true,
};

/**
 * Restore the persisted dock layout, dropping anything that is no
 * longer a known panel (keys get renamed/removed across releases).
 *
 * @returns The stored layout, or an empty one when absent or corrupt.
 */
function loadPanelLayout(): PanelKey[][] {
	try {
		const parsed: unknown = JSON.parse(localStorage.getItem(PANEL_LAYOUT_KEY) ?? '[]');
		if (!Array.isArray(parsed)) return [];
		return parsed
			.map((column: unknown) =>
				Array.isArray(column)
					? column.filter((key): key is PanelKey => key in KNOWN_PANELS)
					: [],
			)
			.filter((column) => column.length > 0);
	} catch {
		return [];
	}
}

/**
 * Insert a panel into the dock layout. Scans columns left to right and
 * appends to the first one with spare room; if every column is full a
 * new rightmost column is created. No-op when the panel is already
 * open.
 *
 * @param layout - The current column/panel arrangement.
 * @param key - The panel to open.
 * @returns A new layout array (the input is never mutated).
 */
function openPanelInLayout(layout: PanelKey[][], key: PanelKey): PanelKey[][] {
	if (layout.some((column) => column.includes(key))) return layout;
	const targetIndex = layout.findIndex((column) => column.length < MAX_PANELS_PER_COLUMN);
	if (targetIndex === -1) return [...layout, [key]];
	return layout.map((column, index) => (index === targetIndex ? [...column, key] : column));
}

/**
 * Remove a panel from the dock layout, dropping its column entirely if
 * it becomes empty.
 *
 * @param layout - The current column/panel arrangement.
 * @param key - The panel to close.
 * @returns A new layout array (the input is never mutated).
 */
function closePanelInLayout(layout: PanelKey[][], key: PanelKey): PanelKey[][] {
	return layout
		.map((column) => column.filter((panelKey) => panelKey !== key))
		.filter((column) => column.length > 0);
}

/**
 * The right-hand main panel of the chat page — every UI element that
 * operates on a single `(agentId, sessionId)` pair lives here:
 * model selector, permission mode select, message stream, workspace
 * drawer, and the team sidebar.
 *
 * Self-contained by design. The outer page passes in the
 * `(agentId, sessionId)` it wants displayed (which may be the leader
 * session or a focused team member's session) and this component
 * does the rest — fetching the session view, syncing local UI state
 * with it, and writing changes back to the same session. Switching
 * between leader and member is just a prop change; no internal
 * branching is needed.
 *
 * @param agentId - The agent to operate on. `null` while no agent is
 *   selected yet (renders an empty / disabled state).
 * @param sessionId - The session to operate on. `null` while no
 *   session is selected yet.
 * @returns The right-side main JSX of the chat page.
 */
export function ChatViewport({
	compressionToolEnabled,
	agentId,
	sessionId,
	onSessionsChanged,
	onCreateDefaultSession,
	onBackToLatest,
}: ChatViewportProps) {
	const { t } = useTranslation();
	const { sessions, refetch: refetchSessions, update: updateSession } = useSessions(agentId);
	const view = sessions.find((v) => v.session.id === sessionId) ?? null;
	const { groups } = useAvailableModels();
	const { groups: realtimeGroups } = useAvailableRealtimeModels();
	const { groups: asrGroups, loading: asrModelsLoading } = useAvailableASRModels();

	const [selectedModel, setSelectedModel] = useState<ChatModelConfig | null>(null);
	const pendingModelRef = useRef<ChatModelConfig | null>(null);
	const pendingSendRef = useRef<ContentBlock[] | null>(null);
	const provider = isOAuth(selectedModel?.type) ? oauthProviders[selectedModel.type] : null;
	const usingOAuth = !!provider;
	const oauthCredentialId = usingOAuth ? selectedModel?.credential_id : undefined;
	const connection = useOAuthStatus(oauthCredentialId);
	const oauthBlocked =
		usingOAuth && (connection.isError || connection.data?.connection !== 'connected');
	const [selectedFallbackModel, setSelectedFallbackModel] = useState<ChatModelConfig | null>(
		null,
	);
	const [selectedTTSModel, setSelectedTTSModel] = useState<TTSModelConfig | null>(null);
	const [selectedASRModel, setSelectedASRModel] = useState<ASRModelConfig | null>(null);
	const pipelineConfig = view?.session.config.pipeline_voice_config ?? null;
	const [selectedRealtimeModel, setSelectedRealtimeModel] = useState<RealtimeModelConfig | null>(
		null,
	);
	const [selectedKnowledgeConfig, setSelectedKnowledgeConfig] =
		useState<SessionKnowledgeConfig | null>(null);
	const [credentialOpen, setCredentialOpen] = useState(false);
	const [tasksContext, setTasksContext] = useState<TaskContext | null>(null);
	const [livePolicy, setLivePolicy] = useState<{
		agentId: string | null;
		sessionId: string;
		updatedAt?: string;
		context: SessionPermissions;
	} | null>(null);
	const snapshot = view?.session;
	const sameSession = livePolicy?.sessionId === sessionId && livePolicy?.agentId === agentId;
	const permissionContext =
		sameSession && livePolicy
			? livePolicy.context
			: ((snapshot?.state.permission_context as SessionPermissions | undefined) ?? null);

	// A running session can still list pre-run permissions. Keep SSE state
	// until a newer persisted snapshot is available outside that run.
	useLayoutEffect(() => {
		if (!livePolicy) return;
		if (!sameSession) {
			setLivePolicy(null);
		} else if (snapshot && !livePolicy.updatedAt) {
			// SSE arrived before the first list response. Use it as a baseline.
			setLivePolicy({ ...livePolicy, updatedAt: snapshot.updated_at });
		} else if (
			view &&
			view.status !== 'running' &&
			livePolicy.updatedAt &&
			view.session.updated_at > livePolicy.updatedAt
		) {
			setLivePolicy(null);
		}
	}, [livePolicy, sameSession, snapshot, view]);

	const [configPending, setConfigPending] = useState(false);
	const configWrite = useRef<symbol | null>(null);
	useLayoutEffect(() => {
		setConfigPending(false);
		return () => {
			configWrite.current = null;
		};
	}, [agentId, sessionId]);
	// Dock layout: columns laid out left→right, each holding up to 2
	// panels stacked top→bottom. Open order determines placement.
	// Persisted so leaving and returning to /chat keeps the same panels.
	const [panelLayout, setPanelLayout] = useState<PanelKey[][]>(loadPanelLayout);
	const viewportRef = useRef<HTMLElement>(null);
	const [panelsInSheet, setPanelsInSheet] = useState<boolean | null>(null);
	// Dismissing the narrow-screen overlay must preserve the desktop layout.
	const [sheetOpen, setSheetOpen] = useState(true);
	const [selectedSheetPanel, setSelectedSheetPanel] = useState<PanelKey | null>(null);

	useEffect(() => {
		const viewport = viewportRef.current;
		if (!viewport) return;
		let frame = 0;
		// Measure available chat space, including changes to the app sidebars.
		const observer = new ResizeObserver(([entry]) => {
			// Change layout in the next frame, outside the observer's delivery loop.
			window.cancelAnimationFrame(frame);
			frame = window.requestAnimationFrame(() => {
				setPanelsInSheet(entry.contentRect.width < 768);
			});
		});
		observer.observe(viewport);
		return () => {
			observer.disconnect();
			window.cancelAnimationFrame(frame);
		};
	}, []);

	const dockLayout = panelsInSheet ? [] : panelLayout;
	const sheetPanelKeys = panelLayout.flat();
	const activeSheetPanel =
		selectedSheetPanel && sheetPanelKeys.includes(selectedSheetPanel)
			? selectedSheetPanel
			: sheetPanelKeys[0];

	useEffect(() => {
		localStorage.setItem(PANEL_LAYOUT_KEY, JSON.stringify(panelLayout));
	}, [panelLayout]);

	// When the viewport agent differs from the outer page's selected
	// agent (i.e. user drilled into a team member), `refetchSessions`
	// only refreshes the member's session list, so we also fire the
	// parent's refetch to keep its copy in sync.
	//
	// Surfacing the team panel here is what makes a team visible at all
	// — `TeamCreate` / `AgentCreate` / `AgentInvite` are agent tools, so
	// the user never opened a dialog that could have opened the panel.
	// `team_updated` also fires on `TeamDelete` and carries no payload,
	// hence checking the refetched list rather than opening blindly.
	const handleTeamUpdated = useCallback(async () => {
		const next = await refetchSessions();
		if (next.some((v) => v.session.id === sessionId && v.team)) {
			// `openPanelInLayout`, not `togglePanel` — the latter would
			// close a panel the user already has open.
			setPanelLayout((layout) => openPanelInLayout(layout, 'team'));
		}
		onSessionsChanged?.();
	}, [refetchSessions, sessionId, onSessionsChanged]);

	// Auto-naming replaced the session's placeholder name. The outer
	// page shares this cached list whenever both are looking at the same
	// agent; when they are not — drilled into a team member — it needs
	// its own nudge.
	const handleSessionUpdated = useCallback(async () => {
		await refetchSessions();
		onSessionsChanged?.();
	}, [refetchSessions, onSessionsChanged]);

	// Surface the plan panel the first time a session's tasks arrive over
	// the stream, and only then — reopening it on every update would undo
	// the user closing it. `state_updated` also fires for permission-only
	// changes and always carries `tasks_context`, hence gating on a
	// non-empty task list rather than the field being present.
	const taskPanelOpenedForRef = useRef<string | null>(null);
	const handleStateUpdated = useCallback(
		(value: Record<string, unknown>) => {
			if (value.tasks_context) {
				const incoming = value.tasks_context as TaskContext;
				setTasksContext(incoming);
				if (incoming.tasks.length > 0 && taskPanelOpenedForRef.current !== sessionId) {
					taskPanelOpenedForRef.current = sessionId;
					setPanelLayout((layout) => openPanelInLayout(layout, 'plan'));
				}
			}
			if (value.permission_context && sessionId) {
				setLivePolicy({
					agentId,
					sessionId,
					updatedAt: snapshot?.updated_at,
					context: value.permission_context as SessionPermissions,
				});
			}
		},
		[agentId, sessionId, snapshot?.updated_at],
	);

	const realtimeVoice = useRealtimeVoice(agentId, sessionId);
	const realtimeBusy = realtimeVoice.state === 'active' || realtimeVoice.state === 'connecting';
	const [voiceMode, setVoiceMode] = useState<'realtime' | 'pipeline'>(() => {
		try {
			return localStorage.getItem(VOICE_MODE_KEY) === 'pipeline' ? 'pipeline' : 'realtime';
		} catch {
			return 'realtime';
		}
	});
	useEffect(() => {
		try {
			localStorage.setItem(VOICE_MODE_KEY, voiceMode);
		} catch {
			// Keep mode switching available when browser storage is unavailable.
		}
	}, [voiceMode]);
	const pipelineEventsRef = useRef<(event: AgentEvent) => VoicePlayback>(() => false);
	const pipelineStopRef = useRef<() => void>(() => undefined);
	const {
		msgs,
		loading: messagesLoading,
		hasEarlierMessages,
		streamConnected,
		phase,
		activeReplyId,
		queuedCount,
		hasPendingInput,
		queuedItems,
		queueReorderDisabled,
		send,
		updateQueued,
		deleteQueued,
		steerQueued,
		moveQueued,
		reorderQueued,
		onUserConfirm,
		onClientExternalToolResult,
		onSubagentConfirm,
		subagentHitl,
		interrupt,
	} = useMessages(agentId, sessionId, {
		oauthCredentialId,
		onSendAccepted: onBackToLatest,
		sessionName: view?.session.config.name,
		onTeamUpdated: handleTeamUpdated,
		onStateUpdated: handleStateUpdated,
		onSessionUpdated: handleSessionUpdated,
		isRealtimeAudioActive: () => realtimeBusy,
		onVoiceEvent: (event) => pipelineEventsRef.current(event),
		onStreamClosed: () => pipelineStopRef.current(),
		sendRealtimeUserConfirm: realtimeVoice.userConfirm,
		sendRealtimeExternalExecutionResult: realtimeVoice.externalExecutionResult,
	});
	const isPanelOpen = useCallback(
		(key: PanelKey) => panelLayout.some((column) => column.includes(key)),
		[panelLayout],
	);
	const mcpVisible =
		panelsInSheet !== null &&
		(panelsInSheet ? sheetOpen && activeSheetPanel === 'mcp' : isPanelOpen('mcp'));
	const {
		mcps,
		loading: mcpsLoading,
		refreshing: mcpsRefreshing,
		mcpError,
		refetch: refetchMcps,
		addMcps,
		addMcpsFromLibrary,
		removeMcp,
		setMcpEnabled,
		setMcpToolEnabled,
		skills,
		skillsLoading,
		uploadSkill,
		addSkillsFromLibrary,
		removeSkill,
	} = useWorkspace(agentId, sessionId, mcpVisible);
	const { knowledgeBases, loading: knowledgeBasesLoading } = useKnowledgeBases();
	const { schema: kbMiddlewareSchema } = useKnowledgeBaseMiddlewareSchema();

	// Toggle a panel open/closed from the top-bar buttons.
	const togglePanel = useCallback((key: PanelKey) => {
		setPanelLayout((layout) =>
			layout.some((column) => column.includes(key))
				? closePanelInLayout(layout, key)
				: openPanelInLayout(layout, key),
		);
	}, []);

	// Close a panel (driven by the panel's own close button).
	const closePanel = useCallback((key: PanelKey) => {
		setPanelLayout((layout) => closePanelInLayout(layout, key));
	}, []);

	const backgroundOpen = isPanelOpen('background');
	const {
		data: backgroundData,
		isPending: backgroundLoading,
		error: backgroundError,
		isPaused: backgroundPaused,
		isFetching: backgroundRefreshing,
		dataUpdatedAt: backgroundUpdatedAt,
		refetch: refetchBackground,
		visible: backgroundVisible,
	} = useBackgroundTasks(
		sessionId,
		panelsInSheet ? sheetOpen && activeSheetPanel === 'background' : backgroundOpen,
	);
	const backgroundUnavailable = !!backgroundError || backgroundPaused;

	/**
	 * Persist a knowledge-base attachment change. `null` detaches every
	 * knowledge base from this session, removing the `RAGMiddleware`.
	 *
	 * Declared above `panels` (rather than alongside the other model
	 * handlers below) because `panels` is built inside `useMemo` and
	 * references this handler eagerly — a later `const` would still be
	 * in the temporal dead zone when the memo factory runs on first
	 * render.
	 *
	 * @param config - New attachment, or `null` to detach all.
	 */
	/**
	 * Persist a session config change, applying it locally only once
	 * the server accepts it.
	 *
	 * The backend rejects config writes with 409 while a chat run holds
	 * the session, so an optimistic update would leave the control
	 * showing a value the session does not have. Waiting for the
	 * response keeps the control on its previous value with no rollback
	 * bookkeeping; `client.ts` has already surfaced the error toast by
	 * the time we land in `catch`.
	 *
	 * Declared above `panels` for the same temporal-dead-zone reason as
	 * `handleKnowledgeConfigChange` below.
	 *
	 * @param body - The PATCH body.
	 * @param apply - Mirrors the change into local state on success.
	 */
	const patchConfig = useCallback(
		async (body: UpdateSessionRequest, apply?: (session: SessionView['session']) => void) => {
			if (!sessionId || !agentId) return;
			const write = Symbol();
			configWrite.current = write;
			setConfigPending(true);
			try {
				const saved = await updateSession(sessionId, body);
				if (configWrite.current === write) apply?.(saved);
			} catch {
				// Toast already shown; local state deliberately untouched.
			} finally {
				if (configWrite.current === write) setConfigPending(false);
			}
		},
		[sessionId, agentId, updateSession],
	);

	const handleKnowledgeConfigChange = useCallback(
		async (config: SessionKnowledgeConfig | null) => {
			await patchConfig({ knowledge_config: config }, () =>
				setSelectedKnowledgeConfig(config),
			);
		},
		[patchConfig],
	);

	const { status: workspaceStatus, refetch: refetchWorkspaceStatus } = useWorkspaceStatus(
		agentId,
		sessionId,
		view?.session.config.cwd ?? null,
	);

	// A finished reply is the one moment the agent may have changed the
	// working tree, and it is why nothing polls for git status. Watching
	// `phase` rather than the REPLY_END event also covers the interrupt
	// timeout, which reaches idle without one.
	const prevPhaseRef = useRef(phase);
	useEffect(() => {
		const wasRunning = prevPhaseRef.current !== 'idle';
		prevPhaseRef.current = phase;
		if (wasRunning && phase === 'idle') void refetchWorkspaceStatus();
	}, [phase, refetchWorkspaceStatus]);

	// Build the panel descriptors with live data. Rebuilt on every
	// data change so the dock always renders the latest state — the
	// dock itself stays free of any data dependency.
	const panels = useMemo<Record<PanelKey, PanelDescriptor>>(
		() => ({
			background: {
				title: (
					<span className="flex items-center gap-2">
						{t('panel.background.title')}
						{backgroundData && !backgroundUnavailable && (
							<Badge variant="outline" className="tabular-nums">
								{t('panel.background.runningCount', {
									count: backgroundData.tasks.filter(
										(task) => task.status === 'running',
									).length,
								})}
							</Badge>
						)}
					</span>
				),
				icon: <Activity className="size-4" />,
				actions: (
					<Button
						variant="ghost"
						size="icon-sm"
						aria-label={t('panel.background.refresh')}
						tooltip={t('panel.background.refresh')}
						disabled={!sessionId || backgroundRefreshing}
						onClick={() => void refetchBackground()}
					>
						<RefreshCw
							className={
								backgroundRefreshing ? 'motion-safe:animate-spin' : undefined
							}
						/>
					</Button>
				),
				content: (
					<BackgroundTasksPanel
						key={sessionId}
						sessionId={sessionId}
						tasks={backgroundData?.tasks}
						loading={backgroundLoading && !backgroundUnavailable}
						error={backgroundUnavailable}
						refreshing={backgroundRefreshing}
						visible={backgroundVisible}
						updatedAt={backgroundUpdatedAt}
						onRefresh={() => void refetchBackground()}
					/>
				),
			},
			plan: {
				title: t('panel.plan.title'),
				icon: <ListTodo className="size-4" />,
				content: <TaskPanel tasksContext={tasksContext} />,
			},
			mcp: {
				title: 'MCP',
				icon: <MCPSvg className="size-4" />,
				content: (
					<McpPanel
						mcps={mcps}
						loading={mcpsLoading}
						refreshing={mcpsRefreshing}
						error={mcpError}
						onRetry={refetchMcps}
						onAdd={addMcps}
						onAddFromLibrary={addMcpsFromLibrary}
						onRemove={removeMcp}
						onSetEnabled={setMcpEnabled}
						onSetToolEnabled={setMcpToolEnabled}
					/>
				),
			},
			skill: {
				title: t('panel.skill.title'),
				icon: <BookText className="size-4" />,
				content: (
					<SkillPanel
						skills={skills}
						loading={skillsLoading}
						onUpload={uploadSkill}
						onAddFromLibrary={addSkillsFromLibrary}
						onRemove={removeSkill}
					/>
				),
			},
			permission: {
				title: (
					<span className="flex items-center gap-x-2">
						{t('panel.permission.title')}
						{permissionContext?.mode ? (
							<Badge variant="outline" className="capitalize">
								{t('panel.permission.mode', { mode: permissionContext.mode })}
							</Badge>
						) : null}
					</span>
				),
				icon: <ShieldCheck className="size-4" />,
				content: <PermissionPanel permissionContext={permissionContext} />,
			},
			knowledge: {
				title: (
					<span className="flex items-center gap-x-2">
						{t('panel.knowledge.title')}
						{selectedKnowledgeConfig?.knowledge_base_ids.length ? (
							<Badge variant="outline">
								{selectedKnowledgeConfig.knowledge_base_ids.length}
							</Badge>
						) : null}
					</span>
				),
				icon: <Database className="size-4" />,
				actions: (
					<KnowledgeBaseParametersPopover
						value={selectedKnowledgeConfig}
						schema={kbMiddlewareSchema}
						onChange={handleKnowledgeConfigChange}
						disabled={!sessionId}
					/>
				),
				content: (
					<KnowledgeBasePanel
						knowledgeBases={knowledgeBases}
						loading={knowledgeBasesLoading}
						value={selectedKnowledgeConfig}
						onChange={handleKnowledgeConfigChange}
						disabled={!sessionId}
					/>
				),
			},
			team: {
				title: (
					<span className="flex items-center gap-x-2">
						{t('common.team')}
						{view?.team ? (
							<Badge variant="outline">{view.team.members.length}</Badge>
						) : null}
					</span>
				),
				icon: <UsersRound className="size-4" />,
				content: <TeamPanel team={view?.team ?? null} currentSessionId={sessionId} />,
			},
		}),
		[
			t,
			backgroundData,
			backgroundUnavailable,
			backgroundLoading,
			backgroundRefreshing,
			backgroundUpdatedAt,
			backgroundVisible,
			refetchBackground,
			tasksContext,
			mcps,
			mcpsLoading,
			mcpsRefreshing,
			mcpError,
			refetchMcps,
			addMcps,
			addMcpsFromLibrary,
			removeMcp,
			setMcpEnabled,
			setMcpToolEnabled,
			skills,
			skillsLoading,
			uploadSkill,
			addSkillsFromLibrary,
			removeSkill,
			permissionContext,
			knowledgeBases,
			knowledgeBasesLoading,
			selectedKnowledgeConfig,
			kbMiddlewareSchema,
			handleKnowledgeConfigChange,
			sessionId,
			view,
		],
	);

	// Safety net for a `view` that never arrives. A session created from
	// the outer page reaches this list on its own, since both mount the
	// same cached query — but not when the two are looking at different
	// agents (drilled into a team member), and not for a write that
	// happened outside either. Without a `view` every effect below
	// early-returns on `!view`, leaving the model select and friends
	// pinned to whatever the previously-viewed session had configured.
	useEffect(() => {
		if (!sessionId) return;
		if (view) return;
		refetchSessions();
	}, [sessionId, view, refetchSessions]);

	// Reset local UI state when the target session changes. Otherwise
	// the model select (and disabled-state guards on `send`) would
	// show the previous session's model during the in-flight window
	// before `view` repopulates — and an immediate send would post to
	// a session whose backend config doesn't actually have that model.
	useEffect(() => {
		setSelectedModel(null);
		setSelectedFallbackModel(null);
		setSelectedTTSModel(null);
		setSelectedASRModel(null);
		setSelectedRealtimeModel(null);
		setSelectedKnowledgeConfig(null);
	}, [sessionId]);

	const selectedModelCard = useMemo(() => {
		if (!selectedModel) return null;
		const items = groups[selectedModel.type];
		if (!items) return null;
		for (const { models } of items) {
			const card = models.find(
				(m) =>
					m.name === selectedModel.model &&
					(!selectedModel.model_class || m.model_class === selectedModel.model_class),
			);
			if (card) return card;
		}
		return null;
	}, [groups, selectedModel]);

	const selectedRealtimeModelCard = useMemo(() => {
		if (!selectedRealtimeModel) return null;
		for (const items of Object.values(realtimeGroups)) {
			for (const { credential, models } of items) {
				if (credential.id !== selectedRealtimeModel.credential_id) continue;
				const card = models.find(
					(model) =>
						model.model_type === selectedRealtimeModel.type &&
						model.name === selectedRealtimeModel.model,
				);
				if (card) return card;
			}
		}
		return null;
	}, [realtimeGroups, selectedRealtimeModel]);
	const realtimeUsesSessionChat =
		selectedRealtimeModelCard?.delegation_backend === 'session_chat';

	const selectedASRModelCard = useMemo(
		() => findASRModelCard(asrGroups, selectedASRModel),
		[asrGroups, selectedASRModel],
	);

	const pipelineASR = pipelineConfig?.asr_model_config ?? null;
	const pipelineTTS = pipelineConfig?.tts_model_config ?? null;
	const pipelineLLM = pipelineConfig?.chat_model_config ?? selectedModel;
	const pipelineASRCard = useMemo(
		() => findASRModelCard(asrGroups, pipelineASR),
		[asrGroups, pipelineASR],
	);
	const pipelineConfigured =
		!!pipelineLLM &&
		!!pipelineTTS &&
		!!pipelineASR &&
		!!pipelineASRCard &&
		(pipelineASRCard.realtime ||
			pipelineASRCard.input_types.some((type) =>
				['audio/wav', 'audio/x-wav', 'audio/*'].includes(type),
			));
	const storedPCM = pipelineTTS?.parameters?.response_format === 'pcm';
	const checkProfile = storedPCM && !!pipelineTTS.voice_profile_id;
	const { profiles, loading: profilesLoading } = useVoiceProfiles(checkProfile);
	const { engineDetails, loading: enginesLoading } = useVoiceEngines(checkProfile);
	const profile = profiles.find((item) => item.id === pipelineTTS?.voice_profile_id)?.data;
	// A change of model or provider discards the saved format during server resolution.
	const pipelineUnsupportedPCM =
		storedPCM &&
		(!pipelineTTS.voice_profile_id ||
			(profile?.model === pipelineTTS.model &&
				engineDetails.some(
					(engine) =>
						engine.name === profile.engine &&
						engine.credential_type === pipelineTTS.type,
				)));
	const pipelineCanStart =
		pipelineConfigured &&
		!(checkProfile && (profilesLoading || enginesLoading)) &&
		!pipelineUnsupportedPCM &&
		streamConnected &&
		!messagesLoading &&
		!configPending &&
		phase === 'idle' &&
		!hasPendingInput &&
		!realtimeBusy &&
		getPendingHitlCalls(msgs).length === 0 &&
		subagentHitl.length === 0;
	const pipelineVoice = usePipelineVoice({
		agentId,
		sessionId,
		asr: pipelineASR,
		realtimeASR: !!pipelineASRCard?.realtime,
		canStart: pipelineCanStart,
		send: (blocks, observer) => send(blocks, 'pipeline_voice', observer),
	});
	const { onEvent: onPipelineEvent, stop: stopPipelineVoice, busy: pipelineBusy } = pipelineVoice;
	useEffect(() => {
		pipelineEventsRef.current = onPipelineEvent;
		pipelineStopRef.current = () => {
			if (pipelineBusy) {
				toast.error(t('pipelineVoice.disconnected'));
				void stopPipelineVoice();
			}
		};
	}, [onPipelineEvent, stopPipelineVoice, pipelineBusy, t]);
	const voiceBusy = realtimeBusy || pipelineVoice.busy;
	const pipelineDisabledReason = !pipelineConfigured
		? t('pipelineVoice.configure')
		: pipelineUnsupportedPCM
			? t('pipelineVoice.unsupportedPCM')
			: t('pipelineVoice.busy');

	/**
	 * Pick the first model the available-models endpoint surfaces, used
	 * as a sensible default when the current session has no model
	 * configured yet.
	 *
	 * @returns The first available `ChatModelConfig`, or `null` when
	 *   no credentials / models are configured.
	 */
	const getFirstAvailableModel = useCallback((): ChatModelConfig | null => {
		const firstType = Object.keys(groups).find((type) => !isOAuth(type));
		if (!firstType) return null;
		const items = groups[firstType];
		if (!items || items.length === 0) return null;
		const firstItem = items[0];
		const firstModel = firstItem.models[0];
		if (!firstModel) return null;
		return {
			type: firstType,
			credential_id: firstItem.credential.id,
			model: firstModel.name,
			model_class: firstModel.model_class,
			parameters: {},
		};
	}, [groups]);

	// Seed tasks once. Mid-run refreshes must not roll back live task updates.
	const seededSessionRef = useRef<string | null>(null);
	useEffect(() => {
		if (!view) {
			seededSessionRef.current = null;
			setTasksContext(null);
			return;
		}
		if (seededSessionRef.current === view.session.id) return;
		seededSessionRef.current = view.session.id;
		const state = view.session.state as Record<string, unknown> | undefined;
		setTasksContext((state?.tasks_context as TaskContext) ?? null);
	}, [view]);

	// Sync selectedModel + selectedFallbackModel from the session
	// record. If the session has no model configured yet, auto-pick
	// the first available one and persist it back so subsequent
	// reasoning has a model to call.
	//
	// Important: skip while `view` is still loading. Otherwise the
	// in-flight window between "agentId changed" and "useSessions
	// returned the new list" looks like "session has no model" and
	// we would racily auto-select + persist the first available
	// model, clobbering whatever the user had configured.
	useEffect(() => {
		if (!view) return;
		const sessionModel = view.session.config.chat_model_config;

		if (sessionModel) {
			pendingModelRef.current = null;
			setSelectedModel(sessionModel);
		} else {
			// A missing inherited OAuth connection requires an explicit choice.
			const pendingModel = pendingModelRef.current;
			pendingModelRef.current = null;
			const firstModel =
				pendingModel ??
				(view.session.config.auto_select_chat_model === false
					? null
					: getFirstAvailableModel());
			if (firstModel) {
				setSelectedModel(firstModel);
				if (sessionId && agentId) {
					// `silent` because the user did not ask for this write —
					// surfacing a toast for a revoked credential or a network
					// blip they never triggered is pure noise.
					sessionApi
						.update(
							sessionId,
							agentId,
							{ chat_model_config: firstModel },
							{ silent: true },
						)
						.then(() => refetchSessions())
						.catch(() => {});
				}
			} else {
				setSelectedModel(null);
			}
		}

		setSelectedFallbackModel(view.session.config.fallback_chat_model_config ?? null);
		setSelectedTTSModel(view.session.config.tts_model_config ?? null);
		setSelectedASRModel(view.session.config.asr_model_config ?? null);
		setSelectedRealtimeModel(view.session.config.realtime_model_config ?? null);
		setSelectedKnowledgeConfig(view.session.config.knowledge_config ?? null);
	}, [view, getFirstAvailableModel, sessionId, agentId, refetchSessions]);

	// Flush a message typed before the bootstrap session finished opening.
	useEffect(() => {
		if (!agentId || !sessionId || !pendingSendRef.current) return;
		const content = pendingSendRef.current;
		pendingSendRef.current = null;
		void send(content).catch(() => {});
	}, [agentId, sessionId, send]);

	/** Send immediately when a session exists, else bootstrap one first. */
	const handleSend = useCallback(
		async (content: ContentBlock[]) => {
			if (!agentId || !sessionId) {
				if (!onCreateDefaultSession) return;
				pendingSendRef.current = content;
				try {
					await onCreateDefaultSession(selectedModel);
				} catch (error) {
					pendingSendRef.current = null;
					throw error;
				}
				return;
			}
			await send(content);
		},
		[agentId, sessionId, send, onCreateDefaultSession, selectedModel],
	);

	/**
	 * Persist a model change to the session and refetch so the local
	 * view picks up the new value.
	 *
	 * @param config - New chat model config; `null` is ignored
	 *   because the primary selector does not allow clearing.
	 */
	const handleLlmChange = async (config: ChatModelConfig | null) => {
		if (!config) return;
		if (!sessionId || !agentId) {
			pendingModelRef.current = config;
			setSelectedModel(config);
			return;
		}
		if (isOAuth(config.type)) {
			if (
				(selectedFallbackModel ||
					selectedTTSModel ||
					Object.keys(selectedModel?.parameters ?? {}).length) &&
				!window.confirm(t('oauth.reset'))
			)
				return;
			await patchConfig(
				{
					chat_model_config: config,
					fallback_chat_model_config: null,
					tts_model_config: null,
				},
				() => {
					setSelectedModel(config);
					setSelectedFallbackModel(null);
					setSelectedTTSModel(null);
				},
			);
			return;
		}
		await patchConfig({ chat_model_config: config }, () => setSelectedModel(config));
	};

	/**
	 * Persist a parameter change on the currently selected model.
	 *
	 * @param parameters - New parameter map (model-provider specific).
	 */
	const handleParametersChange = async (parameters: Record<string, unknown>) => {
		if (!selectedModel) return;
		const updated = { ...selectedModel, parameters };
		await patchConfig({ chat_model_config: updated }, () => setSelectedModel(updated));
	};

	/**
	 * Persist a fallback-model change. `null` clears the fallback.
	 *
	 * @param config - New fallback config or `null` to clear.
	 */
	const handleFallbackChange = async (config: ChatModelConfig | null) => {
		await patchConfig({ fallback_chat_model_config: config }, () =>
			setSelectedFallbackModel(config),
		);
	};

	/**
	 * Persist a TTS model change. `null` disables TTS.
	 *
	 * @param config - New TTS config or `null` to disable.
	 */
	const handleTTSChange = async (config: TTSModelConfig | null) => {
		await patchConfig({ tts_model_config: config }, () => setSelectedTTSModel(config));
	};

	/** Persist an ASR model change. `null` disables speech input. */
	const handleASRChange = async (config: ASRModelConfig | null) => {
		await patchConfig({ asr_model_config: config }, () => setSelectedASRModel(config));
	};

	/** Update pipeline speech settings without changing ordinary chat. */
	const handlePipelineChange = async (patch: Partial<PipelineVoiceConfig>) => {
		await patchConfig({ pipeline_voice_config: patch });
	};

	/** Persist the model used by browser realtime voice mode. */
	const handleRealtimeModelChange = async (config: RealtimeModelConfig | null) => {
		await patchConfig({ realtime_model_config: config }, () =>
			setSelectedRealtimeModel(config),
		);
	};

	/** Persist parameters for the browser realtime voice model. */
	const handleRealtimeParametersChange = async (parameters: Record<string, unknown>) => {
		if (!selectedRealtimeModel) return;
		const updated = { ...selectedRealtimeModel, parameters };
		await patchConfig({ realtime_model_config: updated }, () =>
			setSelectedRealtimeModel(updated),
		);
	};

	/** Transcribe one browser recording with the configured batch ASR model. */
	const handleTranscribe = useCallback(
		async (file: File) => {
			if (!selectedASRModel || selectedASRModelCard?.realtime) return '';
			const response = await asrApi.transcribe({
				file,
				credentialId: selectedASRModel.credential_id,
				model: selectedASRModel.model,
				parameters: selectedASRModel.parameters,
			});
			return response.text;
		},
		[selectedASRModel, selectedASRModelCard],
	);

	/**
	 * Persist a permission-mode change.
	 *
	 * @param mode - New permission mode (`ask`, `auto`, or `bypass`).
	 */
	/**
	 * Persist a new working directory.
	 *
	 * The displayed directory comes from the session list cache.
	 *
	 * @param next - Directory relative to the workspace root, or `null`
	 *   for the root itself.
	 */
	const handleCwdChange = async (next: string | null) => {
		// Bypasses `patchConfig`: the dialog shows the failure inline and
		// stays open on it, so the toast would be a duplicate and the
		// swallowed rejection would let the dialog close as if it worked.
		if (!sessionId || !agentId) return;
		const write = Symbol();
		configWrite.current = write;
		setConfigPending(true);
		try {
			await updateSession(sessionId, { cwd: next }, { silent: true });
		} finally {
			if (configWrite.current === write) setConfigPending(false);
		}
	};

	const updatePermissions = (updates: UpdateSessionRequest) => patchConfig(updates);

	return (
		<>
			<main ref={viewportRef} className="flex size-full min-w-0">
				<ResizablePanelGroup orientation="horizontal">
					<ResizablePanel
						className="flex flex-1 rounded-[22px] bg-card shadow-panel"
						minSize={panelsInSheet ? '100%' : '24rem'}
					>
						<div className="flex flex-col flex-1 min-h-0 min-w-0 overflow-x-hidden p-2">
							<div className="flex flex-row gap-x-2 justify-between">
								<div
									className={
										panelsInSheet
											? 'flex min-w-0 max-w-24 self-start items-center gap-x-1'
											: 'flex min-w-0 flex-row items-center gap-x-1'
									}
								>
									<SidebarTrigger className="md:hidden" />
									{/* The open session, named opposite its own
									    settings. The sidebar is the only other
									    place the name appears, and it collapses
									    on mobile — so on a narrow screen this is
									    the only thing saying which conversation
									    is on screen.

									    Withheld until the session has something
									    in it: an untouched one is still named
									    after the timestamp it was created at,
									    and a date is worse than no title at all.
									    The first reply replaces that with a real
									    one. */}
									{msgs.length > 0 && (
										<span
											className="truncate px-2 text-sm text-muted-foreground"
											title={view?.session.config.name}
										>
											{view?.session.config.name}
										</span>
									)}
								</div>
								{/* Keep the panel menu reachable when chat space is narrow. */}
								<div
									className={
										panelsInSheet
											? 'flex min-w-0 flex-1 flex-wrap justify-end gap-1'
											: 'flex shrink-0 flex-row gap-x-1'
									}
								>
									{!usingOAuth && (
										<>
											<Select
												value={voiceMode}
												onValueChange={(value) =>
													setVoiceMode(value as 'realtime' | 'pipeline')
												}
												disabled={voiceBusy}
											>
												<SelectTrigger
													size="sm"
													aria-label={t('pipelineVoice.mode')}
													className="max-w-full"
												>
													<SelectValue />
												</SelectTrigger>
												<SelectContent>
													<SelectItem value="realtime">
														{t('pipelineVoice.realtime')}
													</SelectItem>
													<SelectItem value="pipeline">
														{t('pipelineVoice.pipeline')}
													</SelectItem>
												</SelectContent>
											</Select>
											{voiceMode === 'pipeline' && (
												<PipelineVoiceSettings
													config={pipelineConfig}
													chatModel={selectedModel}
													onChange={(patch) =>
														void handlePipelineChange(patch)
													}
													disabled={configPending || voiceBusy}
												/>
											)}
											{voiceMode === 'realtime' && (
												<>
													<RealtimeModelSelect
														value={selectedRealtimeModel}
														onChange={handleRealtimeModelChange}
														onAddCredential={() =>
															setCredentialOpen(true)
														}
														disabled={configPending || voiceBusy}
														className="text-muted-foreground hover:text-foreground"
													/>
													<ModelParametersPopover
														selectedModel={selectedRealtimeModel}
														modelCard={selectedRealtimeModelCard}
														onChange={handleRealtimeParametersChange}
														idPrefix="realtime"
														triggerLabel={t('realtime.parameters')}
														disabled={configPending || voiceBusy}
														hideArrayParameters
														excludedEnumValues={
															REALTIME_EXCLUDED_ENUM_VALUES
														}
													/>
												</>
											)}
										</>
									)}
									<LlmSelect
										requireTools={compressionToolEnabled}
										allowOAuth={
											view?.session.origin.type === 'user' &&
											!view?.session.team_id
										}
										id="tour-llm-select"
										variant="ghost"
										className="max-w-full font-mono text-muted-foreground hover:text-foreground"
										value={selectedModel}
										onChange={handleLlmChange}
										onAddCredential={() => setCredentialOpen(true)}
										disabled={configPending || voiceBusy}
									/>
									{provider && (
										<a
											className="shrink-0 text-xs underline"
											href={oauthBlocked ? '/credential' : provider.manage}
											target={oauthBlocked ? undefined : '_blank'}
											rel="noreferrer"
										>
											{t(
												oauthBlocked
													? 'oauth.reconnect'
													: provider.manageLabel,
											)}
										</a>
									)}
									{!usingOAuth && (
										<ModelParametersPopover
											selectedModel={selectedModel}
											modelCard={selectedModelCard}
											onChange={handleParametersChange}
											selectedFallbackModel={selectedFallbackModel}
											onFallbackChange={handleFallbackChange}
											selectedTTSModel={selectedTTSModel}
											onTTSChange={handleTTSChange}
											selectedASRModel={selectedASRModel}
											onASRChange={handleASRChange}
											disabled={configPending || voiceBusy}
										/>
									)}
									<PermissionModeSelect
										id="tour-permission-mode"
										variant={'ghost'}
										className="font-mono text-muted-foreground hover:text-foreground"
										value={
											(permissionContext?.mode as
												| PermissionMode
												| undefined) ?? 'ask'
										}
										disabled={!view || configPending}
										onChange={(permission_mode) =>
											updatePermissions({ permission_mode })
										}
										constraints={permissionContext ?? undefined}
										unattended={view?.session.origin.type === 'schedule'}
										onConstraintsChange={updatePermissions}
									/>
									<DropdownMenu>
										<DropdownMenuTrigger asChild>
											<Button
												variant="ghost"
												size="sm"
												className="gap-1 px-2"
											>
												<PanelRight />
												<ChevronDown className="size-3 text-muted-foreground" />
											</Button>
										</DropdownMenuTrigger>
										<DropdownMenuContent align="end" className="w-auto">
											{(
												[
													['background', t('panel.background.title')],
													['plan', t('panel.plan.title')],
													['mcp', 'MCP'],
													['skill', t('panel.skill.title')],
													['permission', t('panel.permission.title')],
													['knowledge', t('panel.knowledge.title')],
													['team', t('common.team')],
												] satisfies [PanelKey, string][]
											).map(([key, title]) =>
												panelsInSheet ? (
													<DropdownMenuItem
														key={key}
														onSelect={() => {
															setPanelLayout((layout) =>
																openPanelInLayout(layout, key),
															);
															setSelectedSheetPanel(key);
															setSheetOpen(true);
														}}
													>
														{panels[key].icon}
														{title}
													</DropdownMenuItem>
												) : (
													<DropdownMenuCheckboxItem
														key={key}
														checked={isPanelOpen(key)}
														onCheckedChange={() => togglePanel(key)}
														onSelect={(e) => e.preventDefault()}
													>
														{panels[key].icon}
														{title}
													</DropdownMenuCheckboxItem>
												),
											)}
										</DropdownMenuContent>
									</DropdownMenu>
								</div>
							</div>
							{voiceMode === 'pipeline' &&
								(pipelineVoice.busy ||
									!pipelineConfigured ||
									pipelineUnsupportedPCM) && (
									<div className="mx-auto w-full max-w-3xl px-4 py-2 text-sm">
										<div className="flex items-start gap-3">
											<Mic className="mt-0.5 size-4 shrink-0 text-muted-foreground" />
											<div
												className="min-w-0 flex-1"
												role="status"
												aria-live="polite"
											>
												<p className="font-medium">
													{t(
														`pipelineVoice.states.${pipelineVoice.state}`,
													)}
												</p>
												<p className="text-xs text-muted-foreground break-words">
													{(pipelineUnsupportedPCM &&
														t('pipelineVoice.unsupportedPCM')) ||
														pipelineVoice.transcript ||
														(pipelineConfigured
															? t('pipelineVoice.description')
															: t('pipelineVoice.configure'))}
												</p>
											</div>
											{pipelineVoice.busy && (
												<Button
													size="sm"
													variant="outline"
													onClick={() => {
														void pipelineVoice.stop();
													}}
												>
													{t('realtime.stop')}
												</Button>
											)}
										</div>
									</div>
								)}
							{voiceMode === 'realtime' && realtimeUsesSessionChat && (
								<div
									className={
										'flex min-h-7 items-center justify-end gap-1.5 px-2 ' +
										'text-xs text-muted-foreground'
									}
								>
									<BrainCircuit className="size-3.5 shrink-0" />
									<span className="max-w-full truncate">
										{selectedModel
											? t('realtime.backendFollows', {
													model: selectedModel.model,
												})
											: t('realtime.backendMissing')}
									</span>
								</div>
							)}
							<div className="flex flex-1 justify-center min-h-0 overflow-hidden relative [--chat-content-w:48rem]">
								<ChatContent
									className={'max-w-[var(--chat-content-w)] w-full'}
									msgs={msgs}
									hasEarlierMessages={hasEarlierMessages}
									loading={messagesLoading}
									agentId={agentId}
									sessionId={sessionId}
									cwd={view?.session.config.cwd ?? null}
									onCwdChange={handleCwdChange}
									git={workspaceStatus?.git ?? null}
									onRefreshGit={refetchWorkspaceStatus}
									phase={phase}
									activeReplyId={activeReplyId}
									queuedCount={queuedCount}
									queuedItems={queuedItems}
									queueReorderDisabled={queueReorderDisabled}
									disabled={
										selectedModel === null ||
										configPending ||
										voiceBusy ||
										oauthBlocked
									}
									textOnly={usingOAuth}
									onSend={handleSend}
									onBackToLatest={onBackToLatest}
									onUserConfirm={onUserConfirm}
									onClientExternalToolResult={onClientExternalToolResult}
									onInterrupt={
										pipelineVoice.busy
											? () => {
													void pipelineVoice.stop();
												}
											: interrupt
									}
									onUpdateQueued={updateQueued}
									onDeleteQueued={deleteQueued}
									onSteerQueued={steerQueued}
									onMoveQueued={moveQueued}
									onReorderQueued={reorderQueued}
									voiceState={
										voiceMode === 'pipeline'
											? pipelineVoice.busy
												? 'active'
												: 'idle'
											: realtimeVoice.state
									}
									voiceDisabledReason={
										voiceMode === 'pipeline'
											? pipelineDisabledReason
											: undefined
									}
									onVoiceToggle={() => {
										if (voiceMode === 'pipeline') {
											void pipelineVoice.toggle();
											return;
										}
										if (
											!voiceBusy &&
											realtimeUsesSessionChat &&
											getPendingHitlCalls(msgs).length > 0
										) {
											toast.error(t('realtime.pendingChatInteraction'));
											return;
										}
										void realtimeVoice.toggle();
									}}
									voiceDisabled={
										usingOAuth ||
										(voiceMode === 'pipeline'
											? !pipelineCanStart
											: !selectedRealtimeModel ||
												!agentId ||
												!sessionId ||
												(realtimeUsesSessionChat && !selectedModel))
									}
									asrInputTypes={selectedASRModelCard?.input_types ?? []}
									onTranscribe={handleTranscribe}
									asrRealtime={!!selectedASRModelCard?.realtime}
									realtimeASRConfig={
										selectedASRModel && selectedASRModelCard?.realtime
											? {
													credentialId: selectedASRModel.credential_id,
													model: selectedASRModel.model,
													parameters: selectedASRModel.parameters,
												}
											: null
									}
									asrDisabled={
										usingOAuth ||
										asrModelsLoading ||
										!selectedASRModel ||
										!selectedASRModelCard ||
										!agentId ||
										!sessionId ||
										voiceBusy
									}
									asrResetKey={`${usingOAuth}:${agentId ?? ''}:${sessionId ?? ''}:${selectedASRModel?.credential_id ?? ''}:${selectedASRModel?.model ?? ''}`}
									footerSlot={
										subagentHitl.length > 0 ? (
											<div className="max-h-[60vh] space-y-2 overflow-y-auto">
												{subagentHitl.map((entry) => (
													<SubagentHitlCard
														key={memberCardKey(entry)}
														entry={entry}
														onResult={(call, result, state) =>
															onClientExternalToolResult(
																call,
																result,
																entry.reply_id,
																undefined,
																entry,
																state,
															)
														}
														onConfirm={(toolCall, confirm, rules) =>
															onSubagentConfirm(
																entry,
																toolCall,
																confirm,
																rules,
															)
														}
													/>
												))}
											</div>
										) : null
									}
									allowedInputTypes={(
										selectedModelCard?.input_types ?? []
									).filter(
										(t) =>
											/^(image|video|audio|text)\/.+/.test(t) ||
											t === 'application/pdf' ||
											t.startsWith('application/vnd.') ||
											t.startsWith('application/msword') ||
											t.startsWith('application/vnd.openxmlformats'),
									)}
									fileProcessor={async (file) => {
										if (usingOAuth) throw new Error(t('oauth.textOnly'));
										const filePath = (file as File & { path?: string }).path;
										if (filePath) {
											return {
												id: crypto.randomUUID(),
												type: 'data' as const,
												source: {
													type: 'url' as const,
													url: `file://${filePath}`,
													media_type:
														file.type || 'application/octet-stream',
												},
												name: file.name,
												created_at: new Date().toISOString(),
											};
										}
										if (file.type === 'text/plain') {
											const text = await file.text();
											return {
												id: crypto.randomUUID(),
												type: 'text' as const,
												text: `[File: ${file.name}]\n${text}`,
												created_at: new Date().toISOString(),
											};
										}
										const buffer = await file.arrayBuffer();
										const bytes = new Uint8Array(buffer);
										let binary = '';
										for (let i = 0; i < bytes.byteLength; i++) {
											binary += String.fromCharCode(bytes[i]);
										}
										const base64 = btoa(binary);
										return {
											id: crypto.randomUUID(),
											type: 'data' as const,
											source: {
												type: 'base64' as const,
												media_type: file.type || 'application/octet-stream',
												data: base64,
											},
											name: file.name,
											created_at: new Date().toISOString(),
										};
									}}
								/>
							</div>
						</div>
					</ResizablePanel>
					{dockLayout.length > 0 && (
						<ResizableHandle withHandle className="bg-transparent w-1.5" />
					)}
					<PanelDock layout={dockLayout} panels={panels} onClosePanel={closePanel} />
				</ResizablePanelGroup>
			</main>
			{panelsInSheet && activeSheetPanel && (
				<Sheet open={sheetOpen} onOpenChange={setSheetOpen}>
					<SheetContent
						className="gap-0 data-[side=right]:w-full sm:max-w-md"
						aria-describedby={undefined}
						showCloseButton={false}
					>
						<SheetHeader className="flex-row items-center justify-between gap-2">
							<SheetTitle className="min-w-0 text-sm">
								{panels[activeSheetPanel].title}
							</SheetTitle>
							<div className="flex shrink-0 items-center gap-1">
								{panels[activeSheetPanel].actions}
								<SheetClose asChild>
									<Button
										variant="ghost"
										size="icon-sm"
										aria-label={t('common.close')}
									>
										<X />
									</Button>
								</SheetClose>
							</div>
						</SheetHeader>
						<Tabs
							value={activeSheetPanel}
							onValueChange={(key) => setSelectedSheetPanel(key as PanelKey)}
							className="min-h-0 flex-1 gap-3 px-4 pb-4"
						>
							<div className="shrink-0 overflow-x-auto">
								<TabsList>
									{sheetPanelKeys.map((key) => (
										<TabsTrigger key={key} value={key}>
											{panels[key].icon}
											{panels[key].title}
										</TabsTrigger>
									))}
								</TabsList>
							</div>
							{sheetPanelKeys.map((key) => (
								<TabsContent
									key={key}
									value={key}
									className="min-h-0 overflow-y-auto"
								>
									{panels[key].content}
								</TabsContent>
							))}
						</Tabs>
					</SheetContent>
				</Sheet>
			)}
			<CreateCredentialDialog open={credentialOpen} onOpenChange={setCredentialOpen} />
		</>
	);
}
