import { useCallback, useEffect, useRef, useState } from 'react';

import { knowledgeBaseApi } from '@/api';
import type {
	CreateKnowledgeBaseRequest,
	KnowledgeBaseView,
	SearchKnowledgeBaseRequest,
	UpdateKnowledgeBaseRequest,
} from '@/api';

/**
 * Knowledge base CRUD + search wrapper.
 *
 * Loads the caller's knowledge bases from `/knowledge_bases/` on mount
 * and refetches after every mutation, so the UI stays consistent with
 * the server-side state.
 */
export function useKnowledgeBases() {
	const [knowledgeBases, setKnowledgeBases] = useState<KnowledgeBaseView[]>([]);
	const [loading, setLoading] = useState(false);
	const [creating, setCreating] = useState(false);
	const [error, setError] = useState<Error | null>(null);
	const requestSeq = useRef(0);
	// Keep newer per-KB results when an earlier full list arrives late.
	const refreshes = useRef(new Map<string, { view?: KnowledgeBaseView }>());

	const refetch = useCallback(async () => {
		const seq = ++requestSeq.current;
		refreshes.current.clear();
		setLoading(true);
		setError(null);
		try {
			// The sidebar shows every knowledge base as one flat list,
			// so drain all pages of the paginated endpoint.
			const list = await knowledgeBaseApi.listAll();
			if (seq !== requestSeq.current) return;
			setKnowledgeBases(list.map((kb) => refreshes.current.get(kb.id)?.view ?? kb));
		} catch (e) {
			if (seq !== requestSeq.current) return;
			setError(e as Error);
		} finally {
			if (seq === requestSeq.current) setLoading(false);
		}
	}, []);

	const refreshKnowledgeBase = useCallback(async (id: string) => {
		// Each request replaces the previous one for this ID only.
		const request = { view: refreshes.current.get(id)?.view };
		refreshes.current.set(id, request);
		try {
			const { knowledge_bases } = await knowledgeBaseApi.list({ id });
			const updated = knowledge_bases[0];
			if (refreshes.current.get(id) !== request || updated?.id !== id) return;
			request.view = updated;
			setKnowledgeBases((prev) => prev.map((kb) => (kb.id === id ? updated : kb)));
		} catch {
			// A failed background refresh must not turn a successful deletion into an error.
		}
	}, []);

	useEffect(() => {
		refetch();
	}, [refetch]);

	/** Create a new knowledge base and refresh the list. */
	const create = useCallback(
		async (body: CreateKnowledgeBaseRequest): Promise<string> => {
			setCreating(true);
			setError(null);
			try {
				const { knowledge_base_id } = await knowledgeBaseApi.create(body);
				await refetch();
				return knowledge_base_id;
			} catch (e) {
				setError(e as Error);
				throw e;
			} finally {
				setCreating(false);
			}
		},
		[refetch],
	);

	/** Permanently delete a knowledge base and refresh the list. */
	const remove = useCallback(
		async (knowledgeBaseId: string) => {
			await knowledgeBaseApi.delete(knowledgeBaseId);
			await refetch();
		},
		[refetch],
	);

	/** Update mutable fields on a knowledge base and refresh the list. */
	const update = useCallback(
		async (
			knowledgeBaseId: string,
			body: UpdateKnowledgeBaseRequest,
		): Promise<KnowledgeBaseView> => {
			const view = await knowledgeBaseApi.update(knowledgeBaseId, body);
			await refetch();
			return view;
		},
		[refetch],
	);

	/** Upload a document into a knowledge base. */
	const uploadDocument = useCallback(
		(knowledgeBaseId: string, file: File) =>
			knowledgeBaseApi.uploadDocument(knowledgeBaseId, file),
		[],
	);

	/** Delete a document from a knowledge base. */
	const deleteDocument = useCallback(
		(knowledgeBaseId: string, documentId: string) =>
			knowledgeBaseApi.deleteDocument(knowledgeBaseId, documentId),
		[],
	);

	/** Search a knowledge base by natural-language query. */
	const search = useCallback(
		(knowledgeBaseId: string, body: SearchKnowledgeBaseRequest) =>
			knowledgeBaseApi.search(knowledgeBaseId, body),
		[],
	);

	return {
		knowledgeBases,
		loading,
		creating,
		error,
		refetch,
		refreshKnowledgeBase,
		create,
		remove,
		update,
		uploadDocument,
		deleteDocument,
		search,
	};
}
