import type {
	ContentBlock,
	ToolCallBlock,
	ToolResultBlock,
} from '@agentscope-ai/agentscope/message';
import { fromMarkdown } from 'mdast-util-from-markdown';

export interface FileTarget {
	path: string;
	name: string;
}

export interface FileArtifact extends FileTarget {
	change?: 'written' | 'modified' | 'produced';
	/** Prefer deliverables in chat cards; intermediate files stay available but ranked lower. */
	role?: 'deliverable' | 'intermediate';
}

/** Append a backend directory entry without interpreting it as a browser URL. */
export function workspaceChildPath(directory: string, name: string): string {
	const windows = /^[a-z]:[\\/]/i.test(directory) || directory.startsWith('\\\\');
	const separator = windows && directory.includes('\\') ? '\\' : '/';
	return `${directory}${directory.endsWith(separator) ? '' : separator}${name}`;
}

function isAbsoluteFilePath(path: string): boolean {
	return (
		!path.includes('\0') &&
		(path.startsWith('/') ||
			/^[a-z]:[\\/]/i.test(path) ||
			/^\\\\[^\\]+\\[^\\]+(?:\\|$)/.test(path))
	);
}

function fileName(path: string): string {
	return path.split(/[/\\]/).pop() || path;
}

function fileExtension(path: string): string {
	const name = fileName(path).toLowerCase();
	const dot = name.lastIndexOf('.');
	return dot >= 0 ? name.slice(dot + 1) : '';
}

/** Shell tools that can create files without going through Write/Edit. */
function isShellToolName(name: string): boolean {
	return ['bash', 'powershell', 'shell', 'cmd', 'zsh', 'pwsh'].includes(name.toLowerCase());
}

/** Flatten tool result output the same way the tool renderers do. */
function getToolResultText(result: ToolResultBlock): string {
	if (typeof result.output === 'string') return result.output;
	if (Array.isArray(result.output)) {
		return result.output.map((block) => (block.type === 'text' ? block.text : '')).join('\n');
	}
	return '';
}

const DELIVERABLE_EXTENSIONS = new Set([
	'docx',
	'xlsx',
	'pptx',
	'pdf',
	'html',
	'htm',
	'md',
	'markdown',
	'csv',
	'png',
	'jpg',
	'jpeg',
	'gif',
	'webp',
	'svg',
	'txt',
]);

const PRIMARY_PREVIEW_EXTENSIONS = new Set(['docx', 'xlsx', 'pptx', 'pdf', 'html', 'htm']);

/** Office / PDF / HTML deliverables that warrant an automatic side-panel preview. */
export function isPrimaryDeliverable(path: string): boolean {
	return PRIMARY_PREVIEW_EXTENSIONS.has(fileExtension(path));
}

export function artifactRole(path: string): 'deliverable' | 'intermediate' {
	const name = fileName(path);
	const lower = name.toLowerCase();
	if (
		lower === '.gitignore' ||
		lower === '.dockerignore' ||
		lower.startsWith('.git') ||
		/[/\\]scratch[/\\]/i.test(path) ||
		/^(check_|probe_|tmp_|temp_)/i.test(name)
	) {
		return 'intermediate';
	}
	if (DELIVERABLE_EXTENSIONS.has(fileExtension(path))) return 'deliverable';
	if (/\.(py|js|jsx|ts|tsx|sh|bash|zsh|ps1|bat|cmd)$/i.test(name)) return 'intermediate';
	return 'deliverable';
}

/** Lower ranks surface first in the chat file cards. */
function deliverableRank(path: string): number {
	const ext = fileExtension(path);
	if (['docx', 'xlsx', 'pptx', 'pdf'].includes(ext)) return 0;
	if (['html', 'htm'].includes(ext)) return 1;
	if (['png', 'jpg', 'jpeg', 'gif', 'webp', 'svg'].includes(ext)) return 2;
	if (['md', 'markdown', 'csv', 'txt'].includes(ext)) return 3;
	if (artifactRole(path) === 'intermediate') return 9;
	return 5;
}

function trimAbsolutePath(raw: string): string | null {
	let path = raw.trim().replace(/^['"`]+|['"`]+$/g, '');
	// Drop trailing punctuation copied from prose ("file.docx.")
	path = path.replace(/[.,;:]+$/g, '');
	if (!isAbsoluteFilePath(path)) return null;
	const name = fileName(path);
	if (!name || name === '.' || name === '..' || path.startsWith('//')) return null;
	return path;
}

/** Last ``cd`` target in a shell command, used to resolve relative outputs. */
export function extractShellCwd(command: string): string | null {
	const matches = command.matchAll(
		/(?:^|[;&|\n\r]\s*)cd\s+(?:"([^"]+)"|'([^']+)'|([^\s;&|\n\r]+))/gi,
	);
	let cwd: string | null = null;
	for (const match of matches) {
		const dir = (match[1] ?? match[2] ?? match[3] ?? '').trim();
		if (dir && isAbsoluteFilePath(dir)) cwd = dir.replace(/[\\/]+$/, '');
	}
	return cwd;
}

function resolveReportedPath(raw: string, cwd?: string | null): string | null {
	const absolute = trimAbsolutePath(raw);
	if (absolute) return absolute;
	if (!cwd) return null;
	let relative = raw.trim().replace(/^['"`]+|['"`]+$/g, '');
	relative = relative.replace(/[.,;:]+$/g, '');
	if (
		!relative ||
		relative.includes('\0') ||
		relative.includes('..') ||
		isAbsoluteFilePath(relative) ||
		/^[<>|?*]/.test(relative)
	) {
		return null;
	}
	return trimAbsolutePath(workspaceChildPath(cwd, relative));
}

/**
 * Pull paths that shell tools report as written. Labeled lines such as
 * ``saved:`` are preferred; bare deliverable paths are a fallback so scripted
 * Office generation still surfaces in the chat cards. Relative names are
 * resolved against the command's ``cd`` directory when provided.
 */
export function extractWrittenPathsFromText(text: string, cwd?: string | null): string[] {
	if (!text) return [];
	const found: string[] = [];
	const seen = new Set<string>();
	const push = (raw: string) => {
		const path = resolveReportedPath(raw, cwd);
		if (!path) return;
		const key = filePathKey(path);
		if (seen.has(key)) return;
		seen.add(key);
		found.push(path);
	};

	const labeled =
		/(?:^|\n)\s*(?:saved(?:\s+to)?|wrote(?:\s+to)?|written(?:\s+to)?|output|输出|已保存|已写入)\s*[:：]\s*([^\r\n]+)/gi;
	for (const match of text.matchAll(labeled)) {
		push(match[1]);
	}

	const winDeliverable =
		/(?:^|[\s"'`=(])([A-Za-z]:\\(?:[^<>:"|?*\r\n]+\\)*[^<>:"|?*\r\n]+?\.(?:docx|xlsx|pptx|pdf|html?|md|markdown|csv|png|jpe?g|gif|webp|svg|txt))(?=$|[\s"'`)<\]])/gi;
	for (const match of text.matchAll(winDeliverable)) {
		push(match[1]);
	}

	const unixDeliverable =
		/(?:^|[\s"'`=(])(\/(?:[^<>:"|?*\r\n]+\/)*[^<>:"|?*\r\n]+?\.(?:docx|xlsx|pptx|pdf|html?|md|markdown|csv|png|jpe?g|gif|webp|svg|txt))(?=$|[\s"'`)<\]])/gi;
	for (const match of text.matchAll(unixDeliverable)) {
		push(match[1]);
	}

	return found;
}

function withArtifactMeta(
	path: string,
	change: FileArtifact['change'],
): FileArtifact & { id: string } {
	return {
		id: '',
		path,
		name: fileName(path),
		change,
		role: artifactRole(path),
	};
}

/** Keep operation IDs so repeated changes to one file remain distinguishable. */
export function extractFileChanges(
	content: ContentBlock[],
	seen?: ReadonlySet<string>,
): (FileArtifact & { id: string })[] {
	const calls = new Map<string, ToolCallBlock>();
	for (const block of content) {
		if (block.type === 'tool_call') calls.set(block.id, block);
	}
	const changes: (FileArtifact & { id: string })[] = [];
	for (const result of content) {
		if (result.type !== 'tool_result') continue;
		if (seen?.has(result.id)) continue;
		const call = calls.get(result.id);
		if (!call) continue;

		if (call.name === 'Write' || call.name === 'Edit') {
			if (result.state !== 'success') continue;
			let input: unknown;
			try {
				input = JSON.parse(call.input);
			} catch {
				continue;
			}
			if (!input || typeof input !== 'object' || !('file_path' in input)) continue;
			const path = (input as { file_path: unknown }).file_path;
			if (typeof path !== 'string' || !isAbsoluteFilePath(path)) continue;
			// Keep backend paths verbatim: %, # and backslashes are not URL syntax.
			changes.push({
				...withArtifactMeta(path, call.name === 'Write' ? 'written' : 'modified'),
				id: call.id,
			});
			continue;
		}

		if (!isShellToolName(call.name)) continue;
		// Shell commands may still write deliverables when the process exits
		// non-zero after printing a saved path; skip only non-terminal states.
		if (
			result.state === 'running' ||
			result.state === 'interrupted' ||
			result.state === 'denied'
		) {
			continue;
		}
		let cwd: string | null = null;
		try {
			const input: unknown = JSON.parse(call.input);
			if (
				input &&
				typeof input === 'object' &&
				'command' in input &&
				typeof (input as { command: unknown }).command === 'string'
			) {
				cwd = extractShellCwd((input as { command: string }).command);
			}
		} catch {
			// Ignore malformed shell input and still try absolute paths.
		}
		for (const path of extractWrittenPathsFromText(getToolResultText(result), cwd)) {
			// Reuse the tool-result id so useFileChanges can mark the call seen.
			changes.push({
				...withArtifactMeta(path, 'produced'),
				id: result.id,
			});
		}
	}
	return changes;
}

/** Read standalone path fences only from the answer following the last tool. */
function replyFileReferences(content: ContentBlock[]): FileTarget[] {
	const references: FileTarget[] = [];
	const lastTool = content.findLastIndex(
		(b) => b.type === 'tool_call' || b.type === 'tool_result',
	);
	for (const block of content.slice(lastTool + 1)) {
		if (block.type !== 'text' || !/(?:`{3}|~{3})/.test(block.text)) continue;
		const lines = block.text.split(/\r\n?|\n/);
		for (const node of fromMarkdown(block.text).children) {
			if (
				node.type !== 'code' ||
				node.meta ||
				(node.lang && !['text', 'plaintext'].includes(node.lang))
			)
				continue;
			const pos = node.position;
			// Exclude indented, unclosed and multi-line code examples.
			if (
				!pos ||
				pos.end.line !== pos.start.line + 2 ||
				!/^ {0,3}(?:`{3,}|~{3,})[ \t]*$/.test(lines[pos.end.line - 1])
			)
				continue;
			const path = node.value.trim();
			const name = path.split(/[/\\]/).pop();
			if (
				!isAbsoluteFilePath(path) ||
				!name ||
				name === '.' ||
				name === '..' ||
				path.startsWith('//')
			)
				continue;
			// An absolute executable followed by options or redirection is a command.
			if (/\s(?:-{1,2}\S|[/\\]|[<>|;&])|[|;&]\s/.test(path)) continue;
			references.push({ path, name });
		}
	}
	return references;
}

function sortArtifacts(artifacts: FileArtifact[]): FileArtifact[] {
	return [...artifacts].sort((a, b) => {
		const rank = deliverableRank(a.path) - deliverableRank(b.path);
		if (rank !== 0) return rank;
		return 0;
	});
}

/**
 * Prefer explicit deliverables (including shell-produced Office files) while
 * retaining Write/Edit provenance. Intermediate build scripts are kept but
 * ranked after user-facing outputs.
 */
export function extractArtifacts(content: ContentBlock[]): FileArtifact[] {
	const artifacts = new Map<string, FileArtifact>();
	for (const { path, name, change, role } of extractFileChanges(content)) {
		const key = filePathKey(path);
		artifacts.delete(key);
		artifacts.set(key, { path, name, change, role: role ?? artifactRole(path) });
	}
	const cards = new Map<string, FileArtifact>();
	for (const target of replyFileReferences(content)) {
		const key = filePathKey(target.path);
		if (cards.has(key)) continue;
		const known = artifacts.get(key);
		cards.set(key, {
			...(known ?? target),
			role: known?.role ?? artifactRole(target.path),
		});
		artifacts.delete(key);
	}
	return sortArtifacts([...cards.values(), ...[...artifacts.values()].reverse()]);
}

export type FileChanges = ReadonlyMap<string, number>;

/** Compare backend paths lexically, independent of the browser's OS. */
export function filePathKey(path: string): string {
	const windows = /^[a-z]:[\\/]/i.test(path) || path.startsWith('\\\\');
	const value = windows ? path.replace(/\\/g, '/').toLowerCase() : path;
	const prefix = value.startsWith('//') && windows ? '//' : value.startsWith('/') ? '/' : '';
	const rootParts = windows ? (prefix === '//' ? 2 : 1) : 0;
	const parts: string[] = [];
	for (const part of value.split('/')) {
		if (!part || part === '.') continue;
		if (part === '..') {
			if (parts.length > rootParts) parts.pop();
		} else parts.push(part);
	}
	return `${prefix}${parts.join('/')}`;
}

export function fileChangeVersion(changes: FileChanges, path: string, descendants = false): number {
	const key = filePathKey(path);
	const prefix = key.endsWith('/') ? key : `${key}/`;
	let version = changes.get(key) ?? 0;
	if (descendants) {
		for (const [target, changed] of changes) {
			if (target.startsWith(prefix)) version = Math.max(version, changed);
		}
	}
	return version;
}

export type OfficeKind = 'docx' | 'xlsx' | 'pptx';
export type PreviewKind =
	| OfficeKind
	| 'markdown'
	| 'html'
	| 'csv'
	| 'text'
	| 'image'
	| 'pdf'
	| 'binary';

export function isOfficeKind(kind: string): kind is OfficeKind {
	return kind === 'docx' || kind === 'xlsx' || kind === 'pptx';
}

export function previewKind(path: string): PreviewKind {
	const name = path.split(/[/\\]/).pop()?.toLowerCase() ?? '';
	const extension = name.split('.').pop() ?? '';
	if (isOfficeKind(extension)) return extension;
	if (['md', 'markdown', 'mdx'].includes(extension)) return 'markdown';
	if (['html', 'htm'].includes(extension)) return 'html';
	if (extension === 'csv') return 'csv';
	if (extension === 'pdf') return 'pdf';
	if (['png', 'jpg', 'jpeg', 'gif', 'webp', 'bmp', 'svg', 'ico', 'avif'].includes(extension)) {
		return 'image';
	}
	if (
		[
			'txt',
			'log',
			'json',
			'jsonl',
			'yaml',
			'yml',
			'toml',
			'xml',
			'ini',
			'cfg',
			'conf',
			'py',
			'js',
			'jsx',
			'ts',
			'tsx',
			'css',
			'less',
			'scss',
			'java',
			'go',
			'rs',
			'c',
			'h',
			'cpp',
			'hpp',
			'cs',
			'rb',
			'php',
			'sh',
			'bash',
			'zsh',
			'ps1',
			'bat',
			'cmd',
			'sql',
			'r',
			'swift',
			'kt',
			'lua',
			'vue',
			'svelte',
			'tex',
			'env',
			'gitignore',
			'dockerignore',
		].includes(extension) ||
		['dockerfile', 'makefile', 'license', 'readme'].includes(name)
	)
		return 'text';
	return 'binary';
}

export const TEXT_PREVIEW_LIMIT = 2 * 1024 * 1024;
export const BINARY_PREVIEW_LIMIT = 20 * 1024 * 1024;

export class PreviewTooLargeError extends Error {
	constructor() {
		super('File exceeds the preview limit.');
		this.name = 'PreviewTooLargeError';
	}
}

/** Enforce the limit while reading, including responses without a length. */
export async function readPreviewBlob(response: Response, limit: number): Promise<Blob> {
	if (Number(response.headers.get('Content-Length')) > limit) {
		await response.body?.cancel();
		throw new PreviewTooLargeError();
	}
	if (!response.body) return new Blob();
	const reader = response.body.getReader();
	const chunks: Uint8Array<ArrayBuffer>[] = [];
	let size = 0;
	try {
		while (true) {
			const { done, value } = await reader.read();
			if (done) break;
			size += value.byteLength;
			if (size > limit) throw new PreviewTooLargeError();
			chunks.push(new Uint8Array(value));
		}
		return new Blob(chunks);
	} catch (error) {
		await reader.cancel().catch(() => {});
		throw error;
	} finally {
		reader.releaseLock();
	}
}
