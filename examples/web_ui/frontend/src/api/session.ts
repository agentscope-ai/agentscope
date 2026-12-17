import { client, type ApiRequestOptions } from './client';
import type {
	AgentEvent,
	CreateSessionRequest,
	CreateSessionResponse,
	InterruptSessionResponse,
	SessionListResponse,
	SessionRecord,
	UpdateSessionRequest,
	Msg,
} from './types';

export interface MessagesResponse {
	messages: Msg[];
	event_cursor: string | null;
	is_running: boolean;
	has_more: boolean;
}

export interface InputResult {
	queue_item_id?: string;
	state: 'unknown' | 'reply' | 'finished';
	reply_id: string | null;
}

export interface MessageWindow {
	messages: Msg[];
	before: string | null;
	after: string | null;
}

export interface SessionSearchResult {
	session_id: string;
	name: string;
	message: { message_id: string; prefix: string; match: string; suffix: string } | null;
}

/**
 * Sessions this tab created and has not opened yet.
 *
 * A session created here cannot have any history, so asking the server
 * for it is a guaranteed-empty round trip — and one that paints a
 * loading state over a conversation the user is about to start.
 *
 * Entries are consumed on first read: once the session has been opened,
 * anything written to it afterwards (a scheduled run, a team member)
 * must be fetched normally.
 */
const freshlyCreated = new Set<string>();

// Legacy replay can spend three 30-second intervals waiting for its barrier.
const LEGACY_REPLAY_GRACE_MS = 90_000;

/**
 * Whether `sessionId` was created by this tab and not yet opened.
 * Consumes the flag, so a second call for the same id returns false.
 *
 * @param sessionId - The session about to be opened.
 * @returns True when its history can safely be assumed empty.
 */
export function takeFreshlyCreated(sessionId: string): boolean {
	return freshlyCreated.delete(sessionId);
}

export const sessionApi = {
	inputResult: (
		sessionId: string,
		agentId: string,
		messageId: string,
		submissionId: string,
		options?: ApiRequestOptions,
	) =>
		client.get<InputResult>(
			`/sessions/${sessionId}/inputs/${messageId}/result`,
			{ agent_id: agentId, submission_id: submissionId },
			options,
		),
	list: (agentId: string) => client.get<SessionListResponse>('/sessions/', { agent_id: agentId }),
	search: (agentId: string, q: string, options: ApiRequestOptions) =>
		client.get<SessionSearchResult[]>('/sessions/search', { agent_id: agentId, q }, options),

	create: async (body: CreateSessionRequest) => {
		const res = await client.post<CreateSessionResponse>('/sessions/', body);
		freshlyCreated.add(res.session_id);
		return res;
	},

	/**
	 * Update a session's configuration.
	 *
	 * Returns 409 while a chat run holds the session — the agent
	 * snapshots its configuration at run start, so the change could not
	 * apply to the reply in flight. Pass `silent` for automatic writes
	 * the user did not initiate, where a toast would be noise.
	 */
	update: (
		sessionId: string,
		agentId: string,
		body: UpdateSessionRequest,
		options?: { silent?: boolean },
	) =>
		client.patch<SessionRecord>(`/sessions/${sessionId}`, body, { agent_id: agentId }, options),

	delete: (sessionId: string, agentId: string) =>
		client.delete(`/sessions/${sessionId}`, { agent_id: agentId }),

	/**
	 * Request interruption of an in-progress reply (running or parked).
	 * When replyId is provided, later replies are never interrupted by this request.
	 *
	 * Backend contract:
	 * - 202 Accepted → returns `InterruptSessionResponse`; the cancel
	 *   signal was broadcast (running) or a wakeup-interrupt was
	 *   enqueued (parked). Idempotent: an idle target is a silent
	 *   no-op at the agent layer.
	 * - 404 Not Found → the session does not exist.
	 */
	interrupt: (
		sessionId: string,
		agentId: string,
		replyId?: string,
		options?: ApiRequestOptions,
	) =>
		client.post<InterruptSessionResponse>(
			`/sessions/${sessionId}/interrupt`,
			null,
			{ agent_id: agentId, ...(replyId !== undefined && { reply_id: replyId }) },
			options,
		),

	messageWindow: (
		sessionId: string,
		agentId: string,
		anchor: string,
		direction: 'around' | 'older' | 'newer',
		signal: AbortSignal,
	) =>
		client.get<MessageWindow>(
			`/sessions/${encodeURIComponent(sessionId)}/messages/window`,
			{
				agent_id: agentId,
				anchor,
				...(direction === 'older' && { newer: '0' }),
				...(direction === 'newer' && { older: '0' }),
			},
			{ signal, silent: true },
		),

	messages: (
		sessionId: string,
		agentId: string,
		params?: { before?: string; limit?: number },
		options?: ApiRequestOptions,
	) =>
		client.get<MessagesResponse>(
			`/sessions/${sessionId}/messages`,
			{
				agent_id: agentId,
				...(params?.before != null && { before: params.before }),
				...(params?.limit != null && { limit: String(params.limit) }),
			},
			options,
		),

	/**
	 * Subscribe to a session's live event stream via SSE.
	 *
	 * Opens a long-lived ``GET /sessions/{sid}/stream`` connection and
	 * yields each ``AgentEvent`` as it arrives. The connection stays
	 * open until the caller aborts via the ``signal`` or closes the
	 * generator.
	 *
	 * Uses fetch-based SSE (not native ``EventSource``) so the
	 * ``X-User-ID`` custom header is sent.
	 *
	 * @param sessionId - The session to subscribe to.
	 * @param agentId - The agent that owns the session.
	 * @param signal - Optional abort signal to close the connection.
	 * @param after - Optional persisted-event cursor to resume after.
	 * @returns An async generator yielding ``AgentEvent`` objects.
	 */
	streamEvents: async function* (
		sessionId: string,
		agentId: string,
		signal?: AbortSignal,
		after?: string | null,
		onConnected?: () => void,
		options?: Pick<ApiRequestOptions, 'baseUrl' | 'userId' | 'silent'> & {
			onReplayComplete?: () => void;
			onHistoryStatus?: (status: 'current' | 'changed' | 'pending') => void;
			/**
			 * When false, skip ``validate_history`` even if ``onHistoryStatus``
			 * is set. Used to replay a truncated live suffix after the server
			 * reports ``history-pending`` mid-reply.
			 */
			validateHistory?: boolean;
		},
	): AsyncGenerator<AgentEvent> {
		const { onReplayComplete, onHistoryStatus, validateHistory, ...requestOptions } =
			options ?? {};
		const shouldValidate = Boolean(onHistoryStatus) && validateHistory !== false;
		const res = await client.stream(`/sessions/${sessionId}/stream`, {
			method: 'GET',
			params: {
				agent_id: agentId,
				...(after != null && { after }),
				...((onReplayComplete || onHistoryStatus) && { replay_notice: 'true' }),
				...(shouldValidate && { validate_history: 'true' }),
			},
			signal,
			...requestOptions,
		});

		const reader = res.body!.getReader();
		onConnected?.();
		const decoder = new TextDecoder();
		const fragments: string[] = [];
		let finishReplay = onReplayComplete;
		let checkHistory = onHistoryStatus;
		let legacyDeadline: ReturnType<typeof setTimeout> | undefined;
		const complete = () => {
			clearTimeout(legacyDeadline);
			finishReplay?.();
			finishReplay = undefined;
		};

		try {
			while (true) {
				const { done, value } = await reader.read();
				if (done) break;

				const lines = decoder.decode(value, { stream: true }).split('\n');
				const tail = lines.pop()!;
				for (let line of lines) {
					if (fragments.length) {
						fragments.push(line);
						line = fragments.join('');
						fragments.length = 0;
					}
					if (onHistoryStatus && line.startsWith(': history-')) {
						const comment = line.trimEnd();
						if (comment === ': history-changed' || comment === ': history-pending') {
							onHistoryStatus(
								comment === ': history-changed' ? 'changed' : 'pending',
							);
							return;
						}
					}
					if (checkHistory && (line.startsWith(':') || line.startsWith('data: '))) {
						// Older servers begin directly with replay data or a heartbeat.
						checkHistory('current');
						checkHistory = undefined;
					}
					if (line.startsWith('data: ')) {
						const json = line.slice(6).trim();
						if (json) yield JSON.parse(json) as AgentEvent;
					} else if (finishReplay && line.startsWith(':')) {
						const comment = line.trimEnd();
						if (comment === ': replay-complete') complete();
						else if (comment === ':' && legacyDeadline === undefined) {
							// Older servers also send heartbeats while replay is pending.
							legacyDeadline = setTimeout(complete, LEGACY_REPLAY_GRACE_MS);
						}
					}
				}
				if (tail) fragments.push(tail);
			}
		} finally {
			clearTimeout(legacyDeadline);
			reader.releaseLock();
		}
	},
};
