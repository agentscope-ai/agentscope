import { useQuery } from '@tanstack/react-query';

import { credentialApi, modelApi } from '@/api';
import type { CredentialView, ModelCard } from '@/api';
import { getBaseUrl, getUserId } from '@/api/client';
import { isOAuth } from '@/api/oauth';

export interface CredentialWithModels {
	credential: CredentialView;
	models: ModelCard[];
}

/**
 * Fetches all credentials and their available models, grouped by provider type.
 * Provider type is read from `credential.data.type`.
 * Credentials without a `type` field or whose model fetch fails are silently skipped.
 *
 * One credential list plus one model list per provider — the most expensive
 * fan-out on the page, and every model picker in the app mounts it. Cached
 * under a shared query key that credential mutations invalidate.
 */
async function fetchGroups(): Promise<Record<string, CredentialWithModels[]>> {
	const { credentials } = await credentialApi.list();
	const result: Record<string, CredentialWithModels[]> = {};

	await Promise.all(
		credentials.map(async (credential) => {
			const type = credential.data.type as string | undefined;
			if (!type) return;
			if (!result[type]) result[type] = [];
			if (isOAuth(type)) {
				result[type].push({ credential, models: [] });
				return;
			}
			try {
				const { models } =
					type === 'openai_credential'
						? await modelApi
								.remote(credential.id)
								.catch(() => modelApi.list(type))
						: await modelApi.list(type);
				// Newest releases first; unknown dates last, then model name.
				result[type].push({
					credential,
					models: [...models].sort((a, b) => {
						const byReleaseDate = (b.release_date ?? '').localeCompare(
							a.release_date ?? '',
						);
						return (
							byReleaseDate ||
							b.name.localeCompare(a.name, undefined, { numeric: true })
						);
					}),
				});
			} catch {
				result[type].push({ credential, models: [] });
			}
		}),
	);

	return result;
}

/**
 * Cache key for the grouped model list. Exported so a credential change —
 * which moves what these groups contain — can invalidate it.
 */
export const AVAILABLE_MODELS_KEY = ['available-models'];

export function useAvailableModels() {
	const { data, isPending, error } = useQuery({
		queryKey: [...AVAILABLE_MODELS_KEY, getBaseUrl(), getUserId()],
		queryFn: fetchGroups,
	});

	return {
		groups: data ?? {},
		loading: isPending,
		error: error as Error | null,
	};
}
