import assert from 'node:assert/strict';
import { test } from 'node:test';
import { setImmediate } from 'node:timers/promises';

import { chatApi } from '../src/api/chat.ts';
import {
	EXTERNAL_REQUEST_ID,
	settleToolResult,
	waitForExternalReceipt,
} from '../src/lib/external-receipt.ts';

const answer = (id) => ({ answers: [{ question: 'Which?', selected: [id], other: null }] });

function submit(id, outcomes, realtime = false) {
	return {
		realtime,
		pendingResults: new Map([
			['call', { state: 'success', name: 'AskUser', metadata: answer(id) }],
		]),
		ambiguousCalls: new Set(),
		finish: (issue) => outcomes.push([id, issue ?? 'accepted']),
	};
}

test('a retry after reconnect supersedes the old answer without a failure toast', () => {
	const outcomes = [];
	const attempts = new Map();
	attempts.set('A', submit('A', outcomes));
	attempts.set('B', submit('B', outcomes));
	for (const [id, pending] of attempts) {
		pending.ambiguousCalls.add('call');
		const result = { state: 'success', metadata: answer('B') };
		if (settleToolResult(pending, id, 'call', result, 'B')) attempts.delete(id);
	}
	assert.equal(attempts.size, 0);
	assert.deepEqual(outcomes, [
		['A', 'superseded'],
		['B', 'accepted'],
	]);
});

test('one deadline covers a stalled POST and the wait after HTTP acceptance', async (t) => {
	t.mock.timers.enable({ apis: ['setTimeout'] });
	for (const stalled of [true, false]) {
		const post = Promise.withResolvers();
		const timeout = new Error('unconfirmed');
		let signal;
		const result = waitForExternalReceipt(
			new Promise(() => {}),
			(current) => {
				signal = current;
				return post.promise;
			},
			timeout,
		);
		t.mock.timers.tick(59_999);
		if (!stalled) post.resolve();
		await Promise.resolve();
		assert.equal(signal.aborted, false);
		t.mock.timers.tick(1);
		await assert.rejects(result, timeout);
		assert.equal(signal.aborted, true);
	}
});

test('a matching receipt completes a pending POST and wins over a late failure', async () => {
	const receipt = Promise.withResolvers();
	const post = Promise.withResolvers();
	let signal;
	const result = waitForExternalReceipt(
		receipt.promise,
		(current) => {
			signal = current;
			return post.promise;
		},
		new Error('timeout'),
	);
	receipt.resolve();
	await result;
	assert.equal(signal.aborted, true);
	post.reject(new Error('late transport failure'));
});

const postResult = (signal) =>
	chatApi.submitExternalResult(
		{
			agent_id: 'agent',
			session_id: 'session',
			input: { type: 'EXTERNAL_EXECUTION_RESULT', id: 'A' },
		},
		{ baseUrl: 'https://test.invalid', userId: 'user', signal, silent: true },
	);

test('a broken HTTP 200 body leaves the submission pending for its SSE receipt', async (t) => {
	let body;
	const response = new Response(
		new ReadableStream({
			start(controller) {
				body = controller;
				body.enqueue(new TextEncoder().encode('{"status":'));
			},
		}),
		{ status: 200 },
	);
	t.mock.method(globalThis, 'fetch', async () => response);
	const receipt = Promise.withResolvers();
	const pending = submit('A', []);
	pending.finish = (issue) => (issue ? receipt.reject(issue) : receipt.resolve());
	const result = waitForExternalReceipt(receipt.promise, postResult, new Error('timeout'));
	const outcome = result.then(
		() => 'accepted',
		(error) => error,
	);
	await setImmediate();
	body.error(new TypeError('terminated'));
	assert.equal(await Promise.race([outcome, setImmediate('pending')]), 'pending');
	settleToolResult(pending, 'A', 'call', { state: 'success', metadata: answer('A') }, 'A');
	assert.equal(await outcome, 'accepted');
});

test('a broken error body preserves the HTTP status for receipt handling', async (t) => {
	for (const status of [408, 503, 403]) {
		const response = new Response(
			new ReadableStream({
				start(controller) {
					controller.error(new TypeError('terminated'));
				},
			}),
			{ status },
		);
		const fetch = t.mock.method(globalThis, 'fetch', async () => response);
		await assert.rejects(postResult(), { name: 'ApiError', status });
		fetch.mock.restore();
	}
});

test('ordinary chat triggers still return the queue acknowledgement', async (t) => {
	const queued = { status: 'queued', session_id: 'session', queue_item_id: 'queued-1' };
	t.mock.method(globalThis, 'fetch', async () => Response.json(queued));
	const response = await chatApi.trigger(
		{ agent_id: 'agent', session_id: 'session', input: null },
		{ baseUrl: 'https://test.invalid', userId: 'user' },
	);
	assert.deepEqual(response, queued);
});

test('an HTTP rejection still ends the submission before any receipt', async (t) => {
	t.mock.method(globalThis, 'fetch', async () => new Response('denied', { status: 403 }));
	await assert.rejects(
		waitForExternalReceipt(new Promise(() => {}), postResult, new Error('timeout')),
		{ name: 'ApiError', status: 403, message: 'denied' },
	);
});

test('a definitive submission error ends the wait without a receipt', async () => {
	await assert.rejects(
		waitForExternalReceipt(
			new Promise(() => {}),
			() => Promise.reject(new Error('denied')),
			new Error('timeout'),
		),
		/denied/,
	);
});

test('missing chat receipts are unconfirmed even for matching answers', () => {
	const outcomes = [];
	settleToolResult(submit('A', outcomes), 'A', 'call', {
		state: 'success',
		metadata: { ...answer('A'), [EXTERNAL_REQUEST_ID]: 'A' },
	});
	assert.deepEqual(outcomes, [['A', 'unconfirmed']]);
});

test('a missing receipt does not imply acceptance or execution failure', () => {
	const outcomes = [];
	settleToolResult(submit('A', outcomes), 'A', 'call', { state: 'success' });
	assert.deepEqual(outcomes, [['A', 'unconfirmed']]);
});

test('failed execution rejects the matching submission', () => {
	const outcomes = [];
	settleToolResult(submit('B', outcomes), 'B', 'call', { state: 'error' }, 'B');
	assert.deepEqual(outcomes, [['B', 'rejected']]);
});

test('only an unambiguous legacy realtime answer can settle without an ID', () => {
	const outcomes = [];
	const result = { state: 'success', metadata: answer('A') };
	settleToolResult(submit('A', outcomes, true), 'A', 'call', result);
	const retry = submit('B', outcomes, true);
	retry.ambiguousCalls.add('call');
	settleToolResult(retry, 'B', 'call', { ...result, metadata: answer('B') });
	assert.deepEqual(outcomes, [
		['A', 'accepted'],
		['B', 'unconfirmed'],
	]);
});
