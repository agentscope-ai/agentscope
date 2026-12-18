import assert from 'node:assert/strict';
import { test } from 'node:test';

import { EXTERNAL_REQUEST_ID, settleToolResult } from '../src/lib/external-receipt.ts';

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
