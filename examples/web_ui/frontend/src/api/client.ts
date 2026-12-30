import i18n from 'i18next';
import { toast } from 'sonner';

export const gatewayMode = import.meta.env.VITE_AGENTSCOPE_GATEWAY === 'true';
// A profile change reloads the page. In-flight work keeps its original identity.
const pageUrl = gatewayMode ? location.origin : (localStorage.getItem('server_url') ?? '');
const pageUser = gatewayMode ? 'gateway' : (localStorage.getItem('username') ?? '');
export const getBaseUrl = () => pageUrl;
export const getUserId = () => pageUser;

let tabId: Promise<string> | undefined;

// A popup or duplicate tab may inherit a copy of the opener's sessionStorage.
// Reuse a saved ID after navigation only when no live document owns it.
function claimTab(freshId?: string): Promise<string> {
	if (!navigator.locks) return Promise.resolve(crypto.randomUUID());
	const key = JSON.stringify(['oauth-tab', pageUrl, pageUser]);
	const id = freshId ?? sessionStorage.getItem(key) ?? crypto.randomUUID();
	return new Promise((resolve, reject) => {
		function hold(lock: Lock | null) {
			if (!lock) return resolve(claimTab(crypto.randomUUID()));
			sessionStorage.setItem(key, id);
			resolve(id);
			return new Promise<void>((release) => {
				function onHide() {
					tabId = undefined;
					release();
				}
				window.addEventListener('pagehide', onHide, { once: true });
			});
		}
		void navigator.locks.request(`oauth-tab:${id}`, { ifAvailable: true }, hold).catch(reject);
	});
}

export function csrfToken() {
	return gatewayMode
		? document.cookie
				.split('; ')
				.find((c) => c.startsWith('__Host-agentscope-csrf='))
				?.split('=')[1]
		: undefined;
}

/** Fixed destination and identity for work that outlives the current view. */
export interface ApiScope {
	readonly baseUrl: string;
	readonly userId: string;
}

/**
 * Structured error thrown for non-2xx HTTP responses.
 * `message` contains the human-readable detail extracted from the backend.
 */
export class ApiError extends Error {
	readonly status: number;
	readonly detail: string;
	readonly code?: string;

	constructor(status: number, detail: string, code?: string) {
		super(detail);
		this.name = 'ApiError';
		this.status = status;
		this.detail = detail;
		this.code = code;
	}
}

interface RequestOptions {
	method?: string;
	body?: unknown;
	params?: Record<string, string>;
	/** When true, suppresses the automatic error toast. Useful when the caller shows its own inline error UI. */
	silent?: boolean;
	signal?: AbortSignal;
	/** Overrides the stored server URL. Lets the setup page probe an address before persisting it. */
	baseUrl?: string;
	/** Overrides the stored username, for the same reason as `baseUrl`. */
	userId?: string;
	/** Gives up after this many ms and reports {@link TIMEOUT_STATUS}. Off by default — a streaming chat is meant to stay open. */
	timeoutMs?: number;
}

export type ApiRequestOptions = Pick<
	RequestOptions,
	'baseUrl' | 'userId' | 'silent' | 'signal' | 'timeoutMs'
>;

/** Reported when `timeoutMs` elapses. Real 408s come from a server, so either way the request did not complete in time. */
export const TIMEOUT_STATUS = 408;

function buildHeaders(hasJsonBody: boolean, userId?: string): Record<string, string> {
	const headers: Record<string, string> = { 'X-User-ID': userId ?? getUserId() };
	const csrf = csrfToken();
	if (csrf) headers['X-AgentScope-CSRF'] = csrf;
	if (hasJsonBody) headers['Content-Type'] = 'application/json';
	return headers;
}

/** Parse the response body and extract the `detail` field if the backend returned JSON. */
async function extractErrorDetail(res: Response): Promise<{ detail: string; code?: string }> {
	// Keep the status even if the connection drops after the headers.
	const text = await res.text().catch((error) => {
		if (error instanceof DOMException && error.name === 'AbortError') throw error;
		return res.statusText || `HTTP ${res.status}`;
	});
	try {
		const json = JSON.parse(text) as { detail?: unknown };
		if (typeof json.detail === 'string') return { detail: json.detail };
		if (json.detail && typeof json.detail === 'object') {
			const detail = json.detail as { message?: unknown; code?: unknown };
			if (typeof detail.message === 'string')
				return {
					detail: detail.message,
					code: typeof detail.code === 'string' ? detail.code : undefined,
				};
		}
		if (json.detail !== undefined) return { detail: JSON.stringify(json.detail) };
	} catch {
		// not JSON – fall through
	}
	return { detail: text || res.statusText };
}

async function streamRequest(path: string, options: RequestOptions = {}): Promise<Response> {
	const {
		method = 'GET',
		body,
		params,
		signal,
		silent = false,
		baseUrl,
		userId,
		timeoutMs,
	} = options;
	const url = new URL(path, gatewayMode ? location.origin : (baseUrl ?? getBaseUrl()));
	if (gatewayMode && url.origin !== location.origin) throw new Error('Invalid API origin');
	if (params) {
		Object.entries(params).forEach(([k, v]) => url.searchParams.set(k, v));
	}

	// AbortSignal.timeout aborts with a TimeoutError, which is what lets the
	// catch below tell "too slow" apart from the caller's own cancellation.
	const deadline = timeoutMs ? AbortSignal.timeout(timeoutMs) : undefined;
	const combined =
		deadline && signal ? AbortSignal.any([signal, deadline]) : (deadline ?? signal);

	let res: Response;
	try {
		const isFormData = body instanceof FormData;
		const headers = buildHeaders(body !== undefined && !isFormData, userId);
		const oauth = path.startsWith('/credential/openai-oauth/');
		if (oauth && !gatewayMode && /\/(login|complete|status|cancel)$/.test(path)) {
			tabId ??= claimTab().catch((error: unknown) => {
				tabId = undefined;
				throw error;
			});
			headers['X-AgentScope-OAuth-Tab'] = await tabId;
		}
		res = await fetch(url.toString(), {
			method,
			headers,
			body: isFormData ? body : body !== undefined ? JSON.stringify(body) : undefined,
			redirect: oauth ? 'error' : 'follow',
			signal: combined,
		});
	} catch (e) {
		// An abort is the caller's own doing — pass it through untouched.
		if (e instanceof DOMException && e.name === 'AbortError') throw e;
		// A server that accepts the connection then stalls would otherwise
		// leave the caller waiting forever.
		const timedOut = e instanceof DOMException && e.name === 'TimeoutError';
		// Otherwise fetch only rejects when the request never reached the
		// server: wrong address, DNS failure, refused connection, blocked
		// preflight. Status 0 distinguishes that from any HTTP-level failure.
		const error = timedOut
			? new ApiError(TIMEOUT_STATUS, 'The server took too long to respond.')
			: new ApiError(
					0,
					'Cannot reach the server. Check the server address and your network.',
				);
		if (!silent) toast.error(error.detail);
		throw error;
	}

	if (!res.ok) {
		const { detail, code } = await extractErrorDetail(res);
		const message =
			code === 'unsupported_media'
				? i18n.t('messageBubble.error.unsupported_media', { defaultValue: detail })
				: detail;
		const error = new ApiError(res.status, message, code);
		if (!silent) toast.error(message);
		throw error;
	}

	return res;
}

async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
	const res = await streamRequest(path, options);
	if (res.status === 204) return undefined as T;
	return res.json() as Promise<T>;
}

export const client = {
	get: <T>(path: string, params?: Record<string, string>, options?: ApiRequestOptions) =>
		request<T>(path, { method: 'GET', params, ...options }),
	post: <T>(
		path: string,
		body?: unknown,
		params?: Record<string, string>,
		options?: ApiRequestOptions,
	) => request<T>(path, { method: 'POST', body, params, ...options }),
	patch: <T>(
		path: string,
		body?: unknown,
		params?: Record<string, string>,
		options?: { silent?: boolean },
	) => request<T>(path, { method: 'PATCH', body, params, silent: options?.silent }),
	delete: <T = void>(
		path: string,
		params?: Record<string, string>,
		options?: ApiRequestOptions,
	) => request<T>(path, { method: 'DELETE', params, ...options }),
	stream: (path: string, options?: RequestOptions) => streamRequest(path, options),
};
