import type { ExternalExecutionResultEvent } from '@agentscope-ai/agentscope/event';
import type { Msg } from '@agentscope-ai/agentscope/message';

import { client, type ApiRequestOptions } from './client.ts';
import type { ChatRequest } from './types';
import {
	getEnabledClientBuiltinTools,
	getEnabledClientExternalToolDefinitions,
} from '../lib/client-external-tool-store.ts';

export interface ChatQueueItem {
	/** Stable business id used by queue mutation endpoints. */
	id: string;
	/** UTC ISO-8601 timestamp recorded when the item was queued. */
	created_at: string;
	/** One message or an ordered message group executed as one turn. */
	input: Msg | Msg[];
	/** Whether this turn can be injected into a running reply. */
	steerable: boolean;
	/** Current deferred-send or steering lifecycle state. */
	state: 'queued' | 'steering' | 'failed';
	/** Visible preparation failure for a failed steering attempt. */
	error: string | null;
}

export interface ChatQueueResponse {
	/** Complete editable pending queue in FIFO order. */
	items: ChatQueueItem[];
}

function withClientTools(
	body: ChatRequest,
	toolSession: Pick<ChatRequest, 'agent_id' | 'session_id'> = body,
) {
	return {
		...body,
		client_builtin_tools:
			body.client_builtin_tools ??
			getEnabledClientBuiltinTools(toolSession.agent_id, toolSession.session_id),
		client_external_tools:
			body.client_external_tools ??
			getEnabledClientExternalToolDefinitions(toolSession.agent_id, toolSession.session_id),
	};
}

/**
 * Chat API — accept queued user turns and fire-and-forget control triggers.
 *
 * Events produced by the run are delivered via the session's SSE
 * stream endpoint (``GET /sessions/{sid}/stream``), not in the
 * response body of this POST.
 */
export const chatApi = {
	createSubmission: (agentId: string, sessionId: string, options?: ApiRequestOptions) =>
		client.post<{ submission_id: string; expires_at: number }>(
			'/chat/submissions',
			null,
			{ agent_id: agentId, session_id: sessionId },
			options,
		),
	cancelSubmission: (
		submissionId: string,
		agentId: string,
		sessionId: string,
		options?: ApiRequestOptions,
	) =>
		client.post<{
			state: 'cancelled' | 'started' | 'unknown';
			reply_id?: string;
			queue_item_id: string | null;
			before_claim?: boolean;
		}>(
			`/chat/submissions/${encodeURIComponent(submissionId)}/cancel`,
			null,
			{ agent_id: agentId, session_id: sessionId },
			options,
		),
	/**
	 * Trigger a chat run for the specified session.
	 *
	 * Accepts user messages, human-in-the-loop confirmation events,
	 * or ``null`` (continue from current state). Returns immediately;
	 * the caller should already be subscribed to the session's SSE
	 * stream to receive the resulting events.
	 *
	 * @param body - The chat request payload.
	 * @returns Acceptance status (``queued`` for ordinary user turns).
	 */
	trigger: (
		body: ChatRequest,
		options?: ApiRequestOptions,
		toolSession?: Pick<ChatRequest, 'agent_id' | 'session_id'>,
	) =>
		client.post<{
			status: 'started' | 'queued';
			session_id: string;
			queue_item_id: string | null;
		}>('/chat/', withClientTools(body, toolSession), undefined, options),

	/** Only the SSE receipt confirms execution. Ignore the 2xx response body. */
	submitExternalResult: async (
		body: ChatRequest & { input: ExternalExecutionResultEvent },
		options?: ApiRequestOptions,
		toolSession?: Pick<ChatRequest, 'agent_id' | 'session_id'>,
	) => {
		const response = await client.stream('/chat/', {
			method: 'POST',
			body: withClientTools(body, toolSession),
			...options,
		});
		await response.body?.cancel().catch(() => {});
	},

	/**
	 * Read the complete editable pending queue.
	 *
	 * @param agentId - Agent that owns the target session.
	 * @param sessionId - Session whose FIFO should be read.
	 * @param silent - Suppress global error notifications for repair polling.
	 * @returns Current pending items in FIFO order.
	 */
	queue: (agentId: string, sessionId: string, silent = false, options?: ApiRequestOptions) =>
		client.get<ChatQueueResponse>(
			'/chat/queue',
			{
				agent_id: agentId,
				session_id: sessionId,
			},
			{ silent, ...options },
		),

	/**
	 * Replace one item that has not started execution.
	 *
	 * @param itemId - Stable id of the pending item.
	 * @param body - Target ownership fields and replacement input.
	 * @returns Complete queue snapshot after the update.
	 */
	updateQueued: (
		itemId: string,
		body: { agent_id: string; session_id: string; input: Msg | Msg[] },
	) => client.patch<ChatQueueResponse>(`/chat/queue/${encodeURIComponent(itemId)}`, body),

	/**
	 * Delete one item that has not started execution.
	 *
	 * @param itemId - Stable id of the pending item.
	 * @param agentId - Agent that owns the target session.
	 * @param sessionId - Session whose item should be deleted.
	 * @returns Complete queue snapshot after deletion.
	 */
	deleteQueued: (
		itemId: string,
		agentId: string,
		sessionId: string,
		options?: ApiRequestOptions,
	) =>
		client.delete<ChatQueueResponse>(
			`/chat/queue/${encodeURIComponent(itemId)}`,
			{ agent_id: agentId, session_id: sessionId },
			options,
		),

	/**
	 * Reserve one pending item for the reply that is currently active.
	 *
	 * @param itemId - Stable id of the pending item.
	 * @param agentId - Agent that owns the target session.
	 * @param sessionId - Session whose reply should be steered.
	 * @param replyId - Active reply observed by the client.
	 * @returns Complete queue snapshot with the item marked as steering.
	 */
	steerQueued: (itemId: string, agentId: string, sessionId: string, replyId: string) =>
		client.post<ChatQueueResponse>(`/chat/queue/${encodeURIComponent(itemId)}/steer`, {
			agent_id: agentId,
			session_id: sessionId,
			reply_id: replyId,
		}),

	/**
	 * Apply an exact permutation of the current pending queue.
	 *
	 * @param agentId - Agent that owns the target session.
	 * @param sessionId - Session whose FIFO should be reordered.
	 * @param itemIds - All pending item ids in the desired order.
	 * @returns Complete queue snapshot after reordering.
	 */
	reorderQueued: (agentId: string, sessionId: string, itemIds: string[]) =>
		client.patch<ChatQueueResponse>('/chat/queue/order', {
			agent_id: agentId,
			session_id: sessionId,
			item_ids: itemIds,
		}),
};
