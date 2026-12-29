import { useCallback, useEffect, useRef, useState } from 'react';

import { knowledgeBaseApi } from '@/api';
import type { KnowledgeDocumentView } from '@/api';
import { useUploadContext } from '@/context/UploadContext';
import { useDocumentStatusPolling } from '@/hooks/useDocumentStatusPolling';

const emptyDocuments: KnowledgeDocumentView[] = [];

/** Use the same server records for rendering and scheduling status requests. */
export function useKnowledgeDocuments(knowledgeBaseId: string | null) {
	const { dismissDocument } = useUploadContext();
	const [documents, setDocuments] = useState<KnowledgeDocumentView[] | null>(null);
	// Async list and status responses both merge into the latest snapshot.
	const latest = useRef(emptyDocuments);
	// SQL timestamps may tie. Break ties by when each read began, with a
	// successful retry establishing a new baseline for that document.
	const nextOrder = useRef(0);
	const appliedOrder = useRef(new Map<string, number>());
	// An in-flight list or status response can predate a successful DELETE.
	const deletedIds = useRef(new Set<string>());
	const publish = useCallback((rows: KnowledgeDocumentView[]) => {
		latest.current = deletedIds.current.size
			? rows.filter((doc) => !deletedIds.current.has(doc.id))
			: rows;
		setDocuments(latest.current);
	}, []);
	const merge = useCallback((items: KnowledgeDocumentView[], order: number) => {
		const rows = new Map(latest.current.map((row) => [row.id, row]));
		for (const item of items) {
			if (deletedIds.current.has(item.id)) continue;
			const previous = rows.get(item.id);
			if (previous) {
				const previousOrder = appliedOrder.current.get(item.id) ?? 0;
				if (item.updated_at < previous.updated_at) continue;
				if (item.updated_at === previous.updated_at && order < previousOrder) continue;
			}
			rows.set(item.id, item);
			appliedOrder.current.set(item.id, order);
		}
		return rows;
	}, []);
	const applyStatuses = useCallback(
		(items: KnowledgeDocumentView[], order = ++nextOrder.current) => {
			const rows = merge(items, order);
			publish(Array.from(rows.values()));
			return items.filter((item) => rows.get(item.id) === item);
		},
		[merge, publish],
	);
	const beginPoll = useCallback(() => {
		const order = ++nextOrder.current;
		return (items: KnowledgeDocumentView[]) => applyStatuses(items, order);
	}, [applyStatuses]);
	// Starts true when there is something to fetch, so the first render
	// already says "loading" instead of "no documents".
	const [loading, setLoading] = useState(knowledgeBaseId !== null);
	const [error, setError] = useState<Error | null>(null);
	const requestSeq = useRef(0);

	const refetch = useCallback(
		async (missing: string[] = []) => {
			const seq = ++requestSeq.current;
			if (!knowledgeBaseId) {
				publish([]);
				setLoading(false);
				return;
			}
			const knownAtStart = new Set(latest.current.map((doc) => doc.id));
			const order = ++nextOrder.current;
			setLoading(true);
			setError(null);
			try {
				// The panel merges rows with in-flight upload tasks and the
				// status poller into one flat list, so drain all pages of
				// the paginated endpoint.
				const list = await knowledgeBaseApi.listAllDocuments(knowledgeBaseId);
				if (seq !== requestSeq.current) return;
				const listed = new Set(list.map((doc) => doc.id));
				// Confirm omissions before removing uploads from the poll set.
				for (const id of missing) {
					if (listed.has(id) || (appliedOrder.current.get(id) ?? 0) > order) continue;
					deletedIds.current.add(id);
					dismissDocument(knowledgeBaseId, id);
				}
				// Drop deleted rows and keep uploads discovered while fetching pages.
				const rows = merge(list, order);
				const retained = latest.current.filter(
					(doc) => !listed.has(doc.id) && !knownAtStart.has(doc.id),
				);
				publish([...list.map((doc) => rows.get(doc.id) ?? doc), ...retained]);
			} catch (e) {
				if (seq !== requestSeq.current) return;
				setError(e as Error);
			} finally {
				if (seq === requestSeq.current) setLoading(false);
			}
		},
		[knowledgeBaseId, merge, publish, dismissDocument],
	);

	useDocumentStatusPolling({
		knowledgeBaseId,
		documents: documents ?? emptyDocuments,
		beginPoll,
		onMissing: refetch,
	});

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
