import {
	type ExternalExecutionResultEvent,
	ReplyFinishedReason,
} from '@agentscope-ai/agentscope/event';
import {
	type ContentBlock,
	type Msg,
	type TextBlock,
	type ToolCallBlock,
} from '@agentscope-ai/agentscope/message';
import { FolderOpen, GitBranch, TriangleAlert } from 'lucide-react';
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useLocation } from 'react-router-dom';

import { ArtifactDrawer } from './artifacts/ArtifactDrawer';
import {
	extractArtifacts,
	type FileArtifact,
	fileChangeVersion,
	isPrimaryDeliverable,
} from './artifacts/artifacts';
import { useFileChanges } from './artifacts/useFileChanges';
import { WorkspaceFilesDrawer } from './artifacts/WorkspaceFilesDrawer';
import type { GitStatus } from '@/api';
import type { ChatQueueItem } from '@/api/chat';
import { getBaseUrl, getUserId } from '@/api/client';
import { ASMessageBubble, SteeringMessageBubble } from '@/components/chat/ASMessageBubble.tsx';
import { ClientToolsMenu } from '@/components/chat/ClientToolsMenu';
import { ConfirmCard } from '@/components/chat/ConfirmCard.tsx';
import { ExternalExecutionCard } from '@/components/chat/ExternalExecutionCard.tsx';
import { FlipCard } from '@/components/chat/FlipCard.tsx';
import { ManualClientToolCard } from '@/components/chat/ManualClientToolCard';
import { QueuedMessages } from '@/components/chat/QueuedMessages.tsx';
import { TextInput, type TextInputRef } from '@/components/chat/TextInput.tsx';
import { DiffStats } from '@/components/chat/tool-renderers/_shared';
import { TurnHistory } from '@/components/chat/TurnHistory';
import { WorkingDirectoryDialog } from '@/components/dialog/WorkingDirectoryDialog';
import { Alert, AlertAction, AlertDescription, AlertTitle } from '@/components/ui/alert.tsx';
import { Button } from '@/components/ui/button';
import { Marker, MarkerContent } from '@/components/ui/marker';
import {
	MessageScroller,
	MessageScrollerButton,
	MessageScrollerContent,
	MessageScrollerItem,
	MessageScrollerProvider,
	MessageScrollerViewport,
	useMessageScroller,
} from '@/components/ui/message-scroller.tsx';
import { Spinner } from '@/components/ui/spinner';
import { UnacknowledgedToolSubmission, type ReplyPhase } from '@/hooks/useMessages';
import { useSearchHistory } from '@/hooks/useSearchHistory';
import { useTranslation } from '@/i18n/useI18n';
import type { RealtimeASRConfig } from '@/lib/browserRealtimeASRTransport';
import type { RealtimeConnectionState } from '@/lib/browserWebRTCTransport';
import {
	getClientExternalToolRegistration,
	type ClientExternalToolResult,
} from '@/lib/client-external-tools';
import { getPendingHitlCalls } from '@/lib/pendingToolCalls';
import { cn } from '@/lib/utils';

/** How long a load may run before it is worth showing a spinner. */
const SPINNER_DELAY_MS = 150;

/**
 * A gap this long between two messages gets a marker stamping when the
 * conversation resumed — long enough that it *was* resumed, rather than
 * merely paused to read the last reply.
 */
const TIME_MARKER_GAP_MS = 10 * 60 * 1000;

/**
 * Stamp for a resumed conversation. The time alone is enough while the
 * marker and the message above it share a day; once the gap crosses
 * midnight the date has to come with it. Both come from `Intl`, so
 * "Aug 13, 13:03" and "8月13日 13:03" fall out of the active language
 * rather than out of a hand-written pattern per locale.
 */
function markerStamp(at: Date, previous: Date, language: string): string {
	const sameDay = at.toDateString() === previous.toDateString();
	return new Intl.DateTimeFormat(language, {
		...(sameDay ? {} : { month: 'short', day: 'numeric' }),
		hour: '2-digit',
		minute: '2-digit',
		hour12: false,
	}).format(at);
}

interface ChatContentProps {
	msgs: Msg[];
	hasEarlierMessages: boolean;
	/**
	 * Whether the history for the currently selected session is still on
	 * the wire. Takes precedence over {@link msgs}, which still holds the
	 * *previous* session's messages until the fetch effect clears them.
	 */
	loading?: boolean;
	/**
	 * Reply lifecycle phase from ``useMessages`` — forwarded to
	 * ``TextInput`` to select the primary action for the current draft.
	 */
	phase: ReplyPhase;
	/** Number of locally submitted user turns waiting to start. */
	queuedCount: number;
	queuedItems: ChatQueueItem[];
	queueReorderDisabled: boolean;
	activeReplyId: string | null;
	disabled: boolean;
	onSend: (content: ContentBlock[], source?: 'continue') => Promise<void> | void;
	onBackToLatest: () => void;
	onUserConfirm: (
		toolCall: ToolCallBlock,
		confirm: boolean,
		replyId: string,
		rules?: ToolCallBlock['suggested_rules'],
	) => Promise<void>;
	onClientExternalToolResult: (
		toolCall: ToolCallBlock,
		result: ClientExternalToolResult,
		replyId: string,
		onUnconfirmed?: (error: Error) => void,
	) => Promise<void>;
	onExternalExecutionResult: (
		event: ExternalExecutionResultEvent,
		onUnconfirmed?: (error: Error) => void,
	) => Promise<void>;
	autoComplete?: (input: string) => string | null;
	className?: string;
	/** Called when the user clicks the stop button. */
	onInterrupt?: () => void;
	onUpdateQueued: (itemId: string, text: string) => Promise<void>;
	onDeleteQueued: (itemId: string) => Promise<void>;
	onSteerQueued: (itemId: string, replyId: string) => Promise<void>;
	onMoveQueued: (itemId: string, direction: -1 | 1) => Promise<void>;
	onReorderQueued: (itemIds: string[]) => Promise<void>;
	voiceState?: RealtimeConnectionState;
	onVoiceToggle?: () => void;
	voiceDisabled?: boolean;
	voiceDisabledReason?: string;
	/** Audio media types accepted by the selected ASR model. */
	asrInputTypes?: string[];
	/** Transcribes one completed browser recording. */
	onTranscribe?: (file: File) => Promise<string>;
	/** Whether the selected model uses streaming recognition. */
	asrRealtime?: boolean;
	/** Configuration for the realtime ASR browser transport. */
	realtimeASRConfig?: RealtimeASRConfig | null;
	/** Whether speech-to-text recording is unavailable. */
	asrDisabled?: boolean;
	/** Identity used to discard recording state after context changes. */
	asrResetKey?: string;
	/**
	 * Optional content pinned at the bottom of the chat — between the
	 * message scroll area and the text input (e.g. pending subagent HITL
	 * cards on a team leader's view). Rendered below the conversation so
	 * a pending confirmation sits next to the input, where the user is
	 * looking, rather than scrolled off the top.
	 */
	footerSlot?: React.ReactNode;
	/** @see TextInputProps.allowedInputTypes */
	allowedInputTypes: string[];
	/** @see TextInputProps.fileProcessor */
	fileProcessor: (file: File) => Promise<ContentBlock | null>;
	/** Agent owning the open session — drives the directory picker. */
	agentId: string | null;
	/** The open session, whose working directory the picker edits. */
	sessionId: string | null;
	/** Current working directory, relative to the workspace root. */
	cwd: string | null;
	/** Persists a new working directory. */
	onCwdChange: (cwd: string | null) => void | Promise<void>;
	/** Git state of {@link cwd}; `null` hides the branch badge entirely. */
	git?: GitStatus | null;
	/** Re-reads the git state, since nothing polls for it. */
	onRefreshGit?: () => void | Promise<void>;
}

/** Release the form for a manual retry while the hook still listens for its receipt. */
function waitForReceiptOrRetry(submit: (allowRetry: (error: Error) => void) => Promise<void>) {
	return new Promise<void>((resolve, reject) => {
		submit(reject).then(resolve, reject);
	});
}

function ScrollToMatch({ id }: { id: string }) {
	const { scrollToMessage } = useMessageScroller();
	useEffect(() => {
		const frame = requestAnimationFrame(() =>
			scrollToMessage(id, { align: 'center', behavior: 'instant' }),
		);
		return () => cancelAnimationFrame(frame);
	}, [id, scrollToMessage]);
	return null;
}

const ChatContentComponent: React.FC<ChatContentProps> = ({
	msgs: liveMessages,
	hasEarlierMessages,
	loading = false,
	phase,
	queuedCount,
	queuedItems,
	queueReorderDisabled,
	activeReplyId,
	disabled,
	onSend,
	onBackToLatest,
	onUserConfirm,
	onClientExternalToolResult,
	onExternalExecutionResult,
	autoComplete,
	className,
	onInterrupt,
	onUpdateQueued,
	onDeleteQueued,
	onSteerQueued,
	onMoveQueued,
	onReorderQueued,
	voiceState,
	onVoiceToggle,
	voiceDisabled,
	voiceDisabledReason,
	asrInputTypes,
	onTranscribe,
	asrRealtime,
	realtimeASRConfig,
	asrDisabled,
	asrResetKey,
	footerSlot,
	allowedInputTypes,
	fileProcessor,
	agentId,
	sessionId,
	cwd,
	onCwdChange,
	git,
	onRefreshGit,
}) => {
	const { t, i18n } = useTranslation();
	const location = useLocation();
	const target = location.state?.messageId as string | undefined;
	const history = useSearchHistory(
		agentId,
		sessionId,
		target,
		liveMessages,
		loading,
		hasEarlierMessages,
	);
	const { messages: msgs, pending, error, retry, browsing } = history;
	const inputRef = useRef<TextInputRef>(null);
	const scope = JSON.stringify([getBaseUrl(), getUserId(), agentId, sessionId]);
	const fileChanges = useFileChanges(liveMessages, scope, loading);
	const [fileView, setFileView] = useState<
		| { scope: string; kind: 'preview'; artifact: FileArtifact }
		| { scope: string; kind: 'browse' }
		| null
	>(null);
	useEffect(() => setFileView(null), [scope]);
	const openArtifact = useCallback(
		(artifact: FileArtifact) => {
			setFileView({ scope, kind: 'preview', artifact });
		},
		[scope],
	);
	// Auto-open Office/PDF/HTML deliverables when a live reply finishes, matching
	// common agent workbench UX (e.g. Doubao Work). Skip history hydration:
	// only transitions from in-flight → finished open the panel.
	const finishedAssistant = useRef(new Map<string, boolean>());
	useEffect(() => {
		if (loading || !agentId || !sessionId) return;
		for (const message of msgs) {
			if (message.role !== 'assistant') continue;
			const wasFinished = finishedAssistant.current.get(message.id);
			const isFinished = Boolean(message.finished_at);
			finishedAssistant.current.set(message.id, isFinished);
			if (wasFinished !== false || !isFinished) continue;
			const deliverable = extractArtifacts(message.content).find((artifact) =>
				isPrimaryDeliverable(artifact.path),
			);
			if (deliverable) setFileView({ scope, kind: 'preview', artifact: deliverable });
		}
	}, [msgs, loading, agentId, sessionId, scope]);
	const referenceFile = (path: string) => {
		inputRef.current?.insertText(t('artifacts.referenceText', { path: JSON.stringify(path) }));
		setFileView(null);
		requestAnimationFrame(() => inputRef.current?.focus());
	};

	const { deferredItems, steeringMessages } = useMemo(() => {
		const deferred: ChatQueueItem[] = [];
		const steering: Pick<Msg, 'id' | 'content' | 'created_at'>[] = [];
		for (const item of queuedItems) {
			if (item.state !== 'steering') {
				deferred.push(item);
				continue;
			}
			const messages = Array.isArray(item.input) ? item.input : [item.input];
			for (const message of messages) {
				steering.push({
					id: `${item.id}:${message.id}`,
					content: message.content,
					created_at: message.created_at,
				});
			}
		}
		return { deferredItems: deferred, steeringMessages: steering };
	}, [queuedItems]);

	// Only a session that finished loading with nothing in it is empty.
	// Treating "no messages yet" as empty would flash the greeting over
	// every session that does have history.
	const isEmpty = !loading && msgs.length === 0 && steeringMessages.length === 0;

	// A spinner that appears and vanishes inside a couple of frames reads
	// as a flicker, not as feedback — so hold it back until the load has
	// gone on long enough to be worth reporting. The gap renders blank,
	// which is invisible at this duration.
	const [showSpinner, setShowSpinner] = useState(false);
	useEffect(() => {
		if (!loading) {
			setShowSpinner(false);
			return;
		}
		const timer = setTimeout(() => setShowSpinner(true), SPINNER_DELAY_MS);
		return () => clearTimeout(timer);
	}, [loading]);

	const pendingHitlCalls = useMemo(() => getPendingHitlCalls(liveMessages), [liveMessages]);
	const toConfirmedToolCalls = pendingHitlCalls.filter((call) => call.kind === 'confirmation');
	const externalToolCalls = pendingHitlCalls.filter((call) => call.kind === 'external_execution');

	const pendingExternalTool = externalToolCalls[0];
	const pendingExternalToolRegistration = pendingExternalTool
		? getClientExternalToolRegistration(pendingExternalTool.toolCall.name)
		: undefined;
	const PendingExternalToolComponent = pendingExternalToolRegistration?.PendingComponent;
	const isManualClientTool =
		pendingExternalTool?.toolCall.name.startsWith('client__') === true &&
		!PendingExternalToolComponent;
	const acceptsInput =
		Boolean(pendingExternalToolRegistration?.composerResult) &&
		(!pendingExternalToolRegistration?.canCompose ||
			Boolean(
				pendingExternalTool &&
				pendingExternalToolRegistration.canCompose(pendingExternalTool.toolCall),
			));

	const submitClientToolResult = (result: ClientExternalToolResult) => {
		if (!pendingExternalTool) return Promise.resolve();
		const { toolCall, replyId } = pendingExternalTool;
		return waitForReceiptOrRetry((retry) =>
			onClientExternalToolResult(toolCall, result, replyId, retry),
		);
	};
	const handleSend = async (content: ContentBlock[], allowRetry?: () => void) => {
		const pending = pendingExternalTool;
		if (!pending || !acceptsInput) {
			await onSend(content);
			return;
		}

		const result = pendingExternalToolRegistration?.composerResult?.(content, pending.toolCall);
		if (result === null || result === undefined) return;
		try {
			await onClientExternalToolResult(pending.toolCall, result, pending.replyId, allowRetry);
		} catch (error) {
			// The question already has an answer. Keep the draft for the next question.
			if (!(error instanceof UnacknowledgedToolSubmission)) throw error;
		}
	};

	// On an empty session the prompt and the input centre together, so every box
	// down to the message list shrinks to its content instead of filling.
	return (
		<div
			className={cn(
				'flex flex-col h-full w-full items-center gap-4',
				isEmpty && 'justify-center',
				className,
			)}
		>
			{!loading &&
				agentId &&
				sessionId &&
				fileView?.scope === scope &&
				(fileView.kind === 'preview' ? (
					<ArtifactDrawer
						key={JSON.stringify([scope, fileView.artifact.path])}
						artifact={fileView.artifact}
						changeVersion={fileChangeVersion(fileChanges, fileView.artifact.path)}
						agentId={agentId}
						sessionId={sessionId}
						onClose={() => setFileView(null)}
						referenceDisabled={disabled}
						onReference={referenceFile}
					/>
				) : (
					<WorkspaceFilesDrawer
						key={scope}
						agentId={agentId}
						sessionId={sessionId}
						initialPath={cwd ?? ''}
						fileChanges={fileChanges}
						onClose={() => setFileView(null)}
						referenceDisabled={disabled}
						onReference={referenceFile}
					/>
				))}
			{(pending || error) && (
				<p role="status" className="text-xs text-muted-foreground">
					{t(
						history.notFoundKey ??
							(error ? 'chat.session.jumpError' : 'chat.session.loadingMatch'),
					)}
					{error && !history.notFoundKey && (
						<Button variant="ghost" size="sm" onClick={() => void retry()}>
							{t('common.retry')}
						</Button>
					)}
				</p>
			)}
			{target && !loading && (
				<Button variant="secondary" size="sm" onClick={onBackToLatest}>
					{t('chat.session.backToLatest')}
				</Button>
			)}
			{loading ? (
				<div className="flex flex-1 w-full items-center justify-center">
					{showSpinner ? <Spinner className="size-5 text-muted-foreground" /> : null}
				</div>
			) : isEmpty ? (
				<span className="text-center text-4xl font-light tracking-[-0.035em] text-foreground mb-2">
					{t('chat.greeting')}
				</span>
			) : (
				<MessageScrollerProvider
					key={browsing ? 'history' : target ? 'match' : 'latest'}
					autoScroll={!target}
					defaultScrollPosition={browsing ? 'start' : 'end'}
				>
					<MessageScroller className="flex-row">
						<TurnHistory key={scope} messages={msgs} />
						{target && msgs.some((msg) => msg.id === target) && (
							<ScrollToMatch key={location.key} id={target} />
						)}
						<MessageScrollerViewport className="flex-1" preserveScrollOnPrepend>
							<MessageScrollerContent>
								{history.hasOlder && (
									<Button
										variant="ghost"
										size="sm"
										disabled={history.fetching}
										onClick={history.loadOlder}
									>
										{t('chat.session.loadOlder')}
									</Button>
								)}
								{msgs.map((message, index) => {
									const previous = msgs[index - 1];
									const at = new Date(message.created_at);
									const previousAt = previous
										? new Date(previous.finished_at ?? previous.created_at)
										: at;
									return (
										<MessageScrollerItem
											key={message.id}
											messageId={message.id}
											className={
												target ? '[content-visibility:visible]' : undefined
											}
										>
											{at.getTime() - previousAt.getTime() >
												TIME_MARKER_GAP_MS && (
												<Marker
													variant="separator"
													className="mb-6 font-mono text-xs"
												>
													<MarkerContent>
														{markerStamp(at, previousAt, i18n.language)}
													</MarkerContent>
												</Marker>
											)}
											<ASMessageBubble
												message={message}
												onUserConfirm={onUserConfirm}
												onOpenArtifact={
													agentId && sessionId ? openArtifact : undefined
												}
											/>
										</MessageScrollerItem>
									);
								})}
								{history.hasNewer && (
									<Button
										variant="ghost"
										size="sm"
										disabled={history.fetching}
										onClick={history.loadNewer}
									>
										{t('chat.session.loadNewer')}
									</Button>
								)}
								{!browsing &&
									steeringMessages.map((message) => (
										<MessageScrollerItem
											key={message.id}
											messageId={`steering:${message.id}`}
										>
											<SteeringMessageBubble
												blocks={message.content}
												createdAt={message.created_at}
												status="steering"
											/>
										</MessageScrollerItem>
									))}
								{!browsing &&
									msgs.length > 0 &&
									msgs[msgs.length - 1].finished_reason ===
										ReplyFinishedReason.EXCEED_MAX_ITERS &&
									phase === 'idle' && (
										<Alert
											variant={'default'}
											className="border-amber-200 bg-amber-50 text-amber-900 dark:border-amber-900 dark:bg-amber-950 dark:text-amber-50"
										>
											<TriangleAlert />
											<AlertTitle>
												{t('chat.maxItersExceeded.title')}
											</AlertTitle>
											<AlertDescription>
												{t('chat.maxItersExceeded.description')}
											</AlertDescription>
											<AlertAction>
												<Button
													size={'xs'}
													onClick={() => {
														const block: TextBlock = {
															id: crypto.randomUUID(),
															type: 'text',
															text: t(
																'chat.maxItersExceeded.continue',
															),
															created_at: new Date().toISOString(),
															finished_at: new Date().toISOString(),
														};
														void Promise.resolve(
															onSend([block], 'continue'),
														).catch(() => {
															// The send handler reports the failure.
														});
													}}
												>
													{t('chat.maxItersExceeded.continue')}
												</Button>
											</AlertAction>
										</Alert>
									)}
							</MessageScrollerContent>
						</MessageScrollerViewport>
						{!browsing && <MessageScrollerButton className="rounded-full" />}
					</MessageScroller>
				</MessageScrollerProvider>
			)}

			{loading ? null : (
				<div className="relative min-w-full max-w-full w-full">
					<FlipCard
						visible={
							toConfirmedToolCalls.length > 0 ||
							externalToolCalls.length > 0 ||
							footerSlot !== null
						}
						className="absolute bottom-full left-0 right-0 mb-2 z-50"
					>
						{toConfirmedToolCalls.length > 0 ? (
							<ConfirmCard
								key={`${toConfirmedToolCalls[0].replyId}:${toConfirmedToolCalls[0].toolCall.id}`}
								toolCall={toConfirmedToolCalls[0].toolCall}
								onUserConfirm={(confirm, rules) =>
									onUserConfirm(
										toConfirmedToolCalls[0].toolCall,
										confirm,
										toConfirmedToolCalls[0].replyId,
										rules,
									)
								}
							/>
						) : pendingExternalTool ? (
							PendingExternalToolComponent ? (
								<PendingExternalToolComponent
									key={`${pendingExternalTool.replyId}:${pendingExternalTool.toolCall.id}`}
									toolCall={pendingExternalTool.toolCall}
									onSubmit={submitClientToolResult}
									onCancel={onInterrupt}
									cancelling={phase === 'interrupting'}
								/>
							) : isManualClientTool ? (
								<ManualClientToolCard
									key={`${pendingExternalTool.replyId}:${pendingExternalTool.toolCall.id}`}
									toolCall={pendingExternalTool.toolCall}
									onSubmit={submitClientToolResult}
									onCancel={onInterrupt}
									cancelling={phase === 'interrupting'}
								/>
							) : (
								<ExternalExecutionCard
									key={`${pendingExternalTool.replyId}:${pendingExternalTool.toolCall.id}`}
									replyId={pendingExternalTool.replyId}
									toolCall={pendingExternalTool.toolCall}
									onResult={(event) =>
										waitForReceiptOrRetry((retry) =>
											onExternalExecutionResult(event, retry),
										)
									}
								/>
							)
						) : (
							footerSlot
						)}
					</FlipCard>
					<QueuedMessages
						items={deferredItems}
						reorderDisabled={queueReorderDisabled}
						activeReplyId={activeReplyId}
						onUpdate={onUpdateQueued}
						onDelete={onDeleteQueued}
						onSteer={onSteerQueued}
						onMove={onMoveQueued}
						onReorder={onReorderQueued}
					/>
					{/* Concentric radii: the pill stays rounded-[28px] on all four
				    corners and floats on this surface, whose own radius is
				    28 + the 4px padding. Matching them is what keeps the two
				    edges parallel — a plain rectangle here would show the
				    pill's corners cutting into it. */}
					<TextInput
						key={scope}
						ref={inputRef}
						draftKey={scope}
						className="min-w-full max-w-full w-full rounded-[32px] bg-muted p-1"
						onSend={handleSend}
						disabled={disabled}
						autoComplete={autoComplete}
						allowedInputTypes={acceptsInput ? [] : allowedInputTypes}
						fileProcessor={fileProcessor}
						phase={phase}
						acceptsInput={acceptsInput}
						queuedCount={queuedCount}
						onInterrupt={onInterrupt}
						voiceState={voiceState}
						onVoiceToggle={onVoiceToggle}
						voiceDisabled={voiceDisabled}
						voiceDisabledReason={voiceDisabledReason}
						asrInputTypes={asrInputTypes}
						onTranscribe={onTranscribe}
						asrRealtime={asrRealtime}
						realtimeASRConfig={realtimeASRConfig}
						asrDisabled={asrDisabled}
						asrResetKey={asrResetKey}
						headerSlot={
							<div className="flex w-full flex-wrap items-center justify-between gap-1 px-2 py-1 text-sm text-muted-foreground">
								<div className="flex min-w-0 flex-wrap items-center gap-1">
									<WorkingDirectoryDialog
										agentId={agentId}
										sessionId={sessionId}
										value={cwd}
										onChange={onCwdChange}
									/>
									<Button
										variant="ghost"
										size="sm"
										disabled={!agentId || !sessionId || loading}
										onClick={() => setFileView({ scope, kind: 'browse' })}
									>
										<FolderOpen />
										{t('artifacts.browseFiles')}
									</Button>
								</div>
								<div className="flex flex-wrap items-center gap-1.5">
									<ClientToolsMenu agentId={agentId} sessionId={sessionId} />
									{git && (
										<Button
											className="font-mono"
											variant="secondary"
											size="sm"
											onClick={() => void onRefreshGit?.()}
											title={t('workdir.gitTooltip', {
												staged: git.staged,
												unstaged: git.unstaged,
												untracked: git.untracked,
											})}
										>
											<GitBranch />
											{/* A detached HEAD has no branch to name, so
											    fall back to the commit it sits on. The
											    server sends no git at all when it has
											    neither. */}
											{git.branch ?? git.head?.slice(0, 7)}
											{git.ahead !== null && git.ahead > 0 && (
												<span className="text-xs">↑{git.ahead}</span>
											)}
											{git.behind !== null && git.behind > 0 && (
												<span className="text-xs">↓{git.behind}</span>
											)}
											{/* Renders nothing when both are zero, so a
											    clean tree shows just the branch. */}
											<DiffStats
												className="text-xs font-mono"
												insertions={git.insertions}
												deletions={git.deletions}
											/>
										</Button>
									)}
								</div>
							</div>
						}
					/>
				</div>
			)}
		</div>
	);
};

export const ChatContent = React.memo(ChatContentComponent);
