import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createServer } from 'vite';

let server;
let McpToolParameters;

before(async () => {
	server = await createServer({
		root: fileURLToPath(new URL('../', import.meta.url)),
		cacheDir: 'node_modules/.vite-tests',
		server: { middlewareMode: true, ws: false, watch: null },
	});
	const { default: i18n } = await server.ssrLoadModule('/src/i18n/index.ts');
	await i18n.changeLanguage('en');
	({ McpToolParameters } = await server.ssrLoadModule(
		'/src/components/panel/McpToolParameters.tsx',
	));
});

after(() => server?.close());

function renderField(field, definitions = {}) {
	const schema = { type: 'object', properties: { input: field }, $defs: definitions };
	return renderToStaticMarkup(createElement(McpToolParameters, { schema }));
}

test('nullable arrays retain the required fields of each item', () => {
	const tag = { type: 'object', properties: { label: { type: 'string' } }, required: ['label'] };
	for (const items of [tag, { $ref: '#/$defs/Tag' }]) {
		const html = renderField(
			{ anyOf: [{ type: 'array', items }, { type: 'null' }] },
			{ Tag: tag },
		);
		assert.match(html, /List \/ Null/);
		assert.match(html, /<code[^>]*>label<\/code><span[^>]*>Required<\/span>/);
	}
});

test('null is allowed when at least one anyOf branch or exactly one oneOf branch accepts it', () => {
	const branches = [{ enum: ['csv', null] }, { type: 'null' }];
	assert.match(renderField({ anyOf: branches }), /<p>Allowed values: csv, null<\/p>/);
	assert.match(renderField({ oneOf: branches }), /<p>Allowed values: csv<\/p>/);
});

test('oneOf counts matches after applying branch and parent restrictions', () => {
	const oneOf = [{ type: 'string', enum: ['csv', null] }, { type: 'null' }];
	assert.match(renderField({ oneOf }), /<p>Allowed values: csv, null<\/p>/);
	assert.match(renderField({ oneOf, type: 'string' }), /<p>Allowed values: csv<\/p>/);
	const overlapping = [{ enum: ['csv', 'json'] }, { const: 'json' }, { const: 'xml' }];
	assert.match(renderField({ oneOf: overlapping }), /<p>Allowed values: csv, xml<\/p>/);
});

test('additional assertions fall back to the original definition', () => {
	const field = { oneOf: [{ enum: ['csv'], not: { const: 'csv' } }, { type: 'null' }] };
	const html = renderField(field);
	assert.doesNotMatch(html, /<p>Allowed values:/);
	assert.match(html, /See the original definition for input requirements/);
});

for (const keyword of ['anyOf', 'oneOf']) {
	test(`parent ${keyword} constraints hide choices only for the affected field`, () => {
		const schema = {
			type: 'object',
			properties: {
				format: { enum: ['csv', 'xml'] },
				mode: { enum: ['compact', 'full'] },
			},
			required: ['format'],
			[keyword]: ['csv', 'json'].map((value) => ({
				properties: { format: { const: value } },
			})),
		};
		const html = renderToStaticMarkup(createElement(McpToolParameters, { schema }));
		const choices = [...html.matchAll(/<p>Allowed values: ([^<]*)<\/p>/g)];
		assert.deepEqual(
			choices.map((match) => match[1]),
			['compact, full'],
		);
		assert.match(html, /See the original definition for input requirements/);
	});
}

test('referenced choices must satisfy every definition and its sibling constraints', () => {
	const definitions = {
		Format: { enum: ['csv', 'json', 'yaml'] },
		Export: { $ref: '#/$defs/Format', enum: ['json', 'csv', 'xml'] },
	};
	const html = renderField({ $ref: '#/$defs/Export', enum: ['csv', 'xml', 'yaml'] }, definitions);
	assert.match(html, /<p>Allowed values: csv<\/p>/);
	const constant = renderField({ $ref: '#/$defs/Format', const: 'xml' }, definitions);
	assert.doesNotMatch(constant, /<p>Allowed values:/);
});

test('unsupported or unresolved references cannot certify sibling choices', () => {
	const definitions = {
		Format: { type: 'string', pattern: '^c' },
		Cycle: { $ref: '#/$defs/Cycle' },
	};
	for (const name of ['Format', 'Cycle', 'Missing']) {
		const html = renderField({ $ref: `#/$defs/${name}`, enum: ['csv', 'xml'] }, definitions);
		assert.doesNotMatch(html, /<p>Allowed values:/);
		assert.match(html, /See the original definition for input requirements/);
	}
});
