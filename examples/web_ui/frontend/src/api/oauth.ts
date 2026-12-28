import { type QueryClient, useQuery } from '@tanstack/react-query';

import { ApiError, client, getUserId, getBaseUrl, gatewayMode } from './client';

export const oauthType = 'openai_oauth_credential';
const root = '/credential/openai-oauth';
type Mode = 'manual_callback' | 'local_browser' | 'disabled';
export interface Attempt {
	attempt_id: string;
	expires_at: number;
	phase: 'waiting' | 'committing' | 'succeeded' | 'failed' | 'cancelled' | 'expired';
	error_code: string | null;
}
interface OAuthStatus {
	connection: 'disconnected' | 'connected' | 'consent_required' | 'unavailable';
	account_hint: string | null;
	attempt: Attempt | null;
}
const scope = () => [getBaseUrl(), getUserId()];
const silent = { silent: true };

export const oauthApi = {
	start: (payload: { name: string } | { credential_id: string }) =>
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

export function invalidateOAuthStatusOnError(
	cache: QueryClient,
	id: string | undefined,
	error: unknown,
) {
	if (id && error instanceof ApiError && error.code === 'login_required') {
		void cache.invalidateQueries({ queryKey: ['oauth-status', ...scope(), id] });
	}
}

export function useOAuthStatus(id?: string) {
	return useQuery({
		queryKey: ['oauth-status', ...scope(), id],
		queryFn: ({ signal }) =>
			client.get<OAuthStatus>(root + '/' + id + '/status', undefined, {
				signal,
				silent: true,
			}),
		enabled: !!id,
		retry: false,
		refetchOnMount: 'always',
		refetchOnWindowFocus: 'always',
		refetchInterval: (query) =>
			['waiting', 'committing'].includes(query.state.data?.attempt?.phase ?? '')
				? 1000
				: false,
	});
}

export function useOAuthModels(id: string, enabled: boolean) {
	return useQuery({
		queryKey: ['oauth-models', ...scope(), id],
		queryFn: ({ signal, client: cache }) =>
			client
				.get<{
					models: { name: string; label: string; model_class: string }[];
				}>(root + '/' + id + '/models', undefined, { signal, silent: true })
				.catch((error: unknown) => {
					invalidateOAuthStatusOnError(cache, id, error);
					throw error;
				}),
		enabled,
		retry: false,
		staleTime: 30000,
	});
}
