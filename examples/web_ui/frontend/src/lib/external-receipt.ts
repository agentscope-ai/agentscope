import type { ToolResultEndEvent } from '@agentscope-ai/agentscope/event';
import type { ToolResultBlock } from '@agentscope-ai/agentscope/message';

import { ASK_USER_TOOL_NAME, parseAskUserResult } from './ask-user.ts';

export const EXTERNAL_REQUEST_ID = '_agentscope_external_request_id';

const EXTERNAL_RECEIPT_TIMEOUT_MS = 60_000;

/** HTTP acceptance alone does not confirm execution. A receipt is final
 * even when the transport has not returned yet. */
export async function waitForExternalReceipt(
	receipt: Promise<void>,
	send: (signal: AbortSignal) => Promise<unknown>,
	timeoutError: Error,
): Promise<void> {
	const controller = new AbortController();
	let timer: ReturnType<typeof setTimeout> | undefined;
	try {
		await new Promise<void>((resolve, reject) => {
			timer = setTimeout(() => reject(timeoutError), EXTERNAL_RECEIPT_TIMEOUT_MS);
			receipt.then(resolve, reject);
			send(controller.signal).catch(reject);
		});
	} finally {
		clearTimeout(timer);
		controller.abort();
	}
}

export type ToolSubmissionIssue = 'superseded' | 'unconfirmed' | 'rejected';

export interface ExternalSubmission {
	realtime: boolean;
	sourceSession: string;
	replyId: string;
	pendingResults: Map<string, ToolResultBlock>;
	ambiguousCalls: Set<string>;
	issue?: ToolSubmissionIssue;
	allowRetry: () => void;
	finish: (issue?: ToolSubmissionIssue) => void;
	reject: (error: Error) => void;
}

export function settleToolResult(
	submission: ExternalSubmission,
	requestId: string,
	callId: string,
	{ state, metadata }: Pick<ToolResultEndEvent, 'state' | 'metadata'>,
	receiptId?: string,
): boolean {
	const expected = submission.pendingResults.get(callId);
	if (!expected || state === 'running') return false;
	submission.pendingResults.delete(callId);
	// Chat ownership comes from the event or saved receipt, never tool metadata.
	const owner = receiptId ?? (submission.realtime ? metadata?.[EXTERNAL_REQUEST_ID] : undefined);
	if (typeof owner === 'string' && owner && owner !== requestId) {
		submission.issue = 'superseded';
	} else if (state !== expected.state) {
		submission.finish('rejected');
		return true;
	} else if (owner !== requestId) {
		// Older servers echo AskUser answers without a submission ID.
		const answers = parseAskUserResult(metadata);
		if (
			!submission.realtime ||
			owner !== undefined ||
			submission.ambiguousCalls.has(callId) ||
			(expected.name === ASK_USER_TOOL_NAME &&
				(!answers ||
					JSON.stringify(answers) !==
						JSON.stringify(parseAskUserResult(expected.metadata))))
		) {
			submission.issue ??= 'unconfirmed';
		}
	}
	if (submission.pendingResults.size) return false;
	submission.finish(submission.issue);
	return true;
}
