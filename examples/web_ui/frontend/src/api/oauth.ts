import { type QueryClient, useQuery } from '@tanstack/react-query';

import { ApiError, client, getUserId, getBaseUrl, gatewayMode } from './client';

export const oauthProviders = {
	openai_oauth_credential: {
		label: 'ChatGPT',
		authorize: 'https://auth.openai.com/api/accounts/authorize',
		manage: 'https://chatgpt.com/settings/usage',
		manageLabel: 'oauth.manage',
		usage: 'oauth.usage',
	},
	openrouter_oauth_credential: {
		label: 'OpenRouter',
		authorize: 'https://openrouter.ai/auth',
		manage: 'https://openrouter.ai/settings/keys',
		manageLabel: 'oauth.keys',
		usage: 'oauth.routerUsage',
	},
	huggingface_oauth_credential: {
		label: 'Hugging Face',
		authorize: 'https://huggingface.co/oauth/authorize',
		manage: 'https://huggingface.co/settings/billing',
		manageLabel: 'oauth.manage',
		usage: 'oauth.hfUsage',
	},
} as const;
export type OAuthType = keyof typeof oauthProviders;
export const isOAuth = (type: unknown): type is OAuthType =>
	typeof type === 'string' && Object.hasOwn(oauthProviders, type);
const root = '/credential/openai-oauth';
type Mode = 'manual_callback' | 'local_browser' | 'disabled';
export interface Attempt {
	attempt_id: string;
	expires_at: number;
	phase: 'waiting' | 'committing' | 'succeeded' | 'failed' | 'cancelled' | 'expired';
	error_code: string | null;
}
interface OAuthStatus {
	new_profile_required?: boolean;
	connection: 'disconnected' | 'connected' | 'consent_required' | 'unavailable';
	account_hint: string | null;
	attempt: Attempt | null;
}
const scope = () => [getBaseUrl(), getUserId()];
const silent = { silent: true };

export const oauthApi = {
	start: (payload: { name: string; provider: OAuthType } | { credential_id: string }) =>
		client.post<Attempt & { authorization_url?: string; credential_id: string }>(
			root + '/login',
			payload,
			undefined,
			silent,
		),
	submit: (id: string, attempt_id: string, callback_url: string) =>
		client.post<Attempt>(
			root + '/' + id + '/complete',
			{ attempt_id, callback_url },
			undefined,
			silent,
		),
	cancel: (id: string, attempt_id: string) =>
		client.post<Attempt>(root + '/' + id + '/cancel', { attempt_id }, undefined, silent),
	logout: (id: string) =>
		client.post<{ revocation_confirmed: boolean }>(
			root + '/' + id + '/logout',
			undefined,
			undefined,
			silent,
		),
	remove: (id: string) =>
		client.delete<{ deleted: boolean; revocation_confirmed: boolean }>(
			root + '/' + id,
			undefined,
			silent,
		),
};

export function useOAuthMode() {
	const query = useQuery({
		queryKey: ['oauth-mode', ...scope()],
		queryFn: ({ signal }) =>
			client.get<{ mode: Mode }>(root + '/capabilities', undefined, { signal, silent: true }),
		retry: false,
	});
	const mode = query.data?.mode ?? 'disabled';
	return mode === 'manual_callback' && !gatewayMode ? 'disabled' : mode;
}

export function useOAuthProviders() {
	const mode = useOAuthMode();
	const query = useQuery({
		queryKey: ['oauth-providers', ...scope()],
		queryFn: ({ signal }) =>
			client.get<{ providers: string[] }>(root + '/providers', undefined, {
				signal,
				silent: true,
			}),
		enabled: mode !== 'disabled',
		retry: false,
	});
	return mode === 'disabled' ? [] : (query.data?.providers.filter(isOAuth) ?? []);
}

export function invalidateOAuthStatus(cache: QueryClient, id: string) {
	void cache.invalidateQueries({ queryKey: ['oauth-status', ...scope(), id] });
}

export function invalidateOAuthStatusOnError(
	cache: QueryClient,
	id: string | undefined,
	error: unknown,
) {
	if (id && error instanceof ApiError && error.code === 'login_required') {
		invalidateOAuthStatus(cache, id);
	}
}

export function resetOAuthModels(cache: QueryClient, id: string) {
	return cache.resetQueries({ queryKey: ['oauth-models', ...scope(), id] });
}

export function connectionState(status: OAuthStatus) {
	const phase = status.attempt?.phase;
	if (phase === 'waiting' || phase === 'committing') return 'authorizing';
	if (phase === 'cancelled' && status.connection === 'disconnected') return 'cancelled';
	return status.connection;
}

export function useOAuthStatus(id?: string, passive = false) {
	return useQuery({
		queryKey: ['oauth-status', ...scope(), id],
		queryFn: ({ signal }) =>
			client.get<OAuthStatus>(root + '/' + id + '/status', undefined, {
				signal,
				silent: true,
			}),
		enabled: !!id,
		retry: false,
		staleTime: passive ? 15000 : 0,
		refetchOnMount: passive ? true : 'always',
		refetchOnWindowFocus: passive ? true : 'always',
		refetchInterval: (query) =>
			['waiting', 'committing'].includes(query.state.data?.attempt?.phase ?? '')
				? 1000
				: false,
	});
}

export function catalogErrorKey(error: unknown) {
	if (error instanceof ApiError) {
		switch (error.code) {
			case 'provider_payment_required':
				return 'oauth.paymentRequired';
			case 'provider_permission_denied':
				return 'oauth.permissionDenied';
			case 'catalog_unavailable':
				return 'oauth.catalogUnavailable';
			case 'provider_rate_limited':
				return 'oauth.rateLimited';
		}
	}
	return 'oauth.catalogError';
}

export function useOAuthModels(id: string, mode: 'auto' | 'disabled' | 'manual') {
	return useQuery({
		queryKey: ['oauth-models', ...scope(), id],
		queryFn: ({ signal, client: cache }) =>
			client
				.get<{
					models: {
						name: string;
						label: string;
						model_class: string;
						supports_tools?: boolean;
					}[];
				}>(
					root + '/' + id + '/models',
					mode === 'manual' ? { refresh: 'true' } : undefined,
					{ signal, silent: true },
				)
				.catch((error: unknown) => {
					invalidateOAuthStatusOnError(cache, id, error);
					throw error;
				}),
		enabled: mode === 'auto',
		retry: false,
		staleTime: 30000,
	});
}
