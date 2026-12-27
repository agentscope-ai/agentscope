import { useInfiniteQuery } from '@tanstack/react-query';
import { useMemo, useState } from 'react';

import { ApiError, getBaseUrl, getUserId } from '@/api/client';
import { sessionApi, type MessageWindow } from '@/api/session';
import type { Msg } from '@/api/types';

interface Page {
	anchor: string;
	direction: 'around' | 'older' | 'newer';
}

type HistoryWindow = MessageWindow & { liveIds?: string[] };

/** Keep the browsed history window independent of the live subscription. */
export function useSearchHistory(
	agentId: string | null,
	sessionId: string | null,
	target: string | undefined,
	live: Msg[],
	loading: boolean,
	hasEarlierMessages: boolean,
) {
	const scope = JSON.stringify([getBaseUrl(), getUserId(), agentId, sessionId]);
	const [selection, setSelection] = useState({ scope, target, anchor: target });
	const liveMatch = !!target && live.some((msg) => msg.id === target);
	const initialPage: Page = { anchor: selection.anchor ?? '', direction: 'around' };
	const history = useInfiniteQuery({
		queryKey: ['search-history', scope, selection.anchor],
		enabled:
			!!agentId &&
			!!sessionId &&
			!!target &&
			selection.scope === scope &&
			selection.target === target &&
			!loading &&
			!liveMatch,
		initialPageParam: initialPage,
		initialData: () => {
			if (loading || !liveMatch || selection.scope !== scope || selection.anchor !== target)
				return undefined;
			return {
				pages: [
					{
						messages: [],
						liveIds: live.map((msg) => msg.id),
						before: hasEarlierMessages ? live[0].id : null,
						after: null,
					},
				],
				pageParams: [initialPage],
			};
		},
		queryFn: ({ pageParam, signal }): Promise<HistoryWindow> =>
			sessionApi.messageWindow(
				sessionId!,
				agentId!,
				pageParam.anchor,
				pageParam.direction,
				signal,
			),
		getPreviousPageParam: (page): Page | undefined =>
			page.before ? { anchor: page.before, direction: 'older' } : undefined,
		getNextPageParam: (page): Page | undefined =>
			page.after ? { anchor: page.after, direction: 'newer' } : undefined,
		gcTime: 0,
		staleTime: Infinity,
		retry: false,
	});
	const saved = useMemo(() => {
		if (!history.data) return undefined;
		// A live-seeded window has no next page. Its original IDs bound the
		// visible tail while replies stream and optimistic sends settle.
		const ids = history.data.pages.at(-1)?.liveIds;
		const liveIds = ids && new Set(ids);
		const messages: Msg[] = [];
		const positions = new Map<string, number>();
		for (const page of history.data.pages) {
			for (const msg of page.messages) {
				if (liveIds?.has(msg.id)) continue;
				const index = positions.get(msg.id) ?? messages.length;
				positions.set(msg.id, index);
				messages[index] = msg;
			}
		}
		return { messages, positions, liveIds };
	}, [history.data]);
	const windowMessages = useMemo(() => {
		if (!saved) return undefined;
		let updated: Msg[] | undefined;
		for (const msg of live) {
			const index = saved.positions.get(msg.id);
			if (index !== undefined && saved.messages[index] !== msg) {
				(updated ??= saved.messages.slice())[index] = msg;
			} else if (saved.liveIds?.has(msg.id)) {
				(updated ??= saved.messages.slice()).push(msg);
			}
		}
		return updated ?? saved.messages;
	}, [saved, live]);
	if (selection.scope !== scope || selection.target !== target) {
		const inWindow =
			selection.scope === scope && windowMessages?.some((msg) => msg.id === target);
		setSelection({ scope, target, anchor: inWindow ? selection.anchor : target });
	}
	const browsing = !!target && !!windowMessages;
	const notFound = history.error instanceof ApiError && history.error.status === 404;
	const pageError = history.isFetchPreviousPageError || history.isFetchNextPageError;
	const loadOlder = () => {
		if (history.hasPreviousPage && !history.isFetching)
			void history.fetchPreviousPage({ cancelRefetch: false });
	};
	const loadNewer = () => {
		if (history.hasNextPage && !history.isFetching)
			void history.fetchNextPage({ cancelRefetch: false });
	};
	return {
		messages: browsing ? windowMessages : live,
		browsing,
		pending: !!target && history.isLoading,
		error: !!target && history.isError,
		notFoundKey: notFound
			? pageError
				? 'chat.session.pageUnavailable'
				: 'chat.session.messageMissing'
			: null,
		retry: history.isFetchPreviousPageError
			? loadOlder
			: history.isFetchNextPageError
				? loadNewer
				: history.refetch,
		hasOlder:
			browsing && history.hasPreviousPage && !(notFound && history.isFetchPreviousPageError),
		hasNewer: browsing && history.hasNextPage && !(notFound && history.isFetchNextPageError),
		fetching: history.isFetching,
		loadOlder,
		loadNewer,
	};
}
