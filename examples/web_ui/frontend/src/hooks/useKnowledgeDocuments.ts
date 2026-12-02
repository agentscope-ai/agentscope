import { useCallback, useEffect, useRef, useState } from 'react';

import { knowledgeBaseApi } from '@/api';
import type { KnowledgeDocumentView } from '@/api';
import { useUploadContext } from '@/context/UploadContext';
import { useDocumentStatusPolling } from '@/hooks/useDocumentStatusPolling';

const emptyDocuments: KnowledgeDocumentView[] = [];

function mergeDocuments(list: KnowledgeDocumentView[], updates: KnowledgeDocumentView[]) {
	const rows = new Map(list.map((row) => [row.id, row]));
	for (const row of updates) {
		const previous = rows.get(row.id);
		if (!previous || row.updated_at >= previous.updated_at) rows.set(row.id, row);
	}
	return Array.from(rows.values());
}

/** Use the same server records for rendering and scheduling status requests. */
export function useKnowledgeDocuments(knowledgeBaseId: string | null) {
	const { dismissDocument } = useUploadContext();
	const [documents, setDocuments] = useState<KnowledgeDocumentView[] | null>(null);
	// Async list and status responses both merge into the latest snapshot.
	const latest = useRef(emptyDocuments);
	// An in-flight list or status response can predate a successful DELETE.
	const deletedIds = useRef(new Set<string>());
	const publish = useCallback((rows: KnowledgeDocumentView[]) => {
		latest.current = deletedIds.current.size
			? rows.filter((doc) => !deletedIds.current.has(doc.id))
			: rows;
		setDocuments(latest.current);
	}, []);
	const applyStatuses = useCallback(
		(items: KnowledgeDocumentView[]) => publish(mergeDocuments(latest.current, items)),
		[publish],
	);
	useDocumentStatusPolling({
		knowledgeBaseId,
		documents: documents ?? emptyDocuments,
		onStatuses: applyStatuses,
	});
	// Starts true when there is something to fetch, so the first render
	// already says "loading" instead of "no documents".
	const [loading, setLoading] = useState(knowledgeBaseId !== null);
	const [error, setError] = useState<Error | null>(null);
	const requestSeq = useRef(0);

	const refetch = useCallback(async () => {
		const seq = ++requestSeq.current;
		if (!knowledgeBaseId) {
			publish([]);
			setLoading(false);
			return;
		}
		const knownAtStart = new Set(latest.current.map((doc) => doc.id));
		setLoading(true);
		setError(null);
		try {
			// The panel merges rows with in-flight upload tasks and the
			// status poller into one flat list, so drain all pages of
			// the paginated endpoint.
			const list = await knowledgeBaseApi.listAllDocuments(knowledgeBaseId);
			if (seq !== requestSeq.current) return;
			const listed = new Set(list.map((doc) => doc.id));
			// Drop deleted rows and keep uploads discovered while fetching pages.
			const retained = latest.current.filter(
				(doc) => listed.has(doc.id) || !knownAtStart.has(doc.id),
			);
			publish(mergeDocuments(list, retained));
		} catch (e) {
			if (seq !== requestSeq.current) return;
			setError(e as Error);
		} finally {
			if (seq === requestSeq.current) setLoading(false);
		}
	}, [knowledgeBaseId, publish]);

	useEffect(() => {
		void refetch();
	}, [refetch]);

	const deleteDocument = useCallback(
		async (id: string) => {
			if (!knowledgeBaseId) return;
			await knowledgeBaseApi.deleteDocument(knowledgeBaseId, id);
			deletedIds.current.add(id);
			dismissDocument(knowledgeBaseId, id);
			publish(latest.current);
			await refetch();
		},
		[knowledgeBaseId, dismissDocument, publish, refetch],
	);

	return { documents, loading, error, refetch, applyStatuses, deleteDocument };
}
